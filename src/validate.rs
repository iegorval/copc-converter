/// Validate consistency of scanned input files before building the octree.
use crate::Error;
use crate::extra_bytes::{ParsedExtraBytes, diff_schemas, merge_stats_into_canonical};
use crate::octree::{
    CrsKind, ForwardedVlr, ScanResult, get_epsg_from_wkt_crs_bytes, input_to_copc_format,
};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{debug, warn};

/// Validated output: consistent properties across all input files.
#[derive(Debug)]
pub struct ValidatedInputs {
    /// WKT CRS string for the output COPC (if available). Either the
    /// canonical WKT pulled from the first input that had one, or — if
    /// the inputs only carry GeoTIFF CRS info — a WKT synthesized via
    /// the `crs-definitions` registry from the EPSG code.
    pub wkt_crs: Option<Vec<u8>>,
    /// LAS Extra Bytes VLR payload (if present). Single canonical copy
    /// from the first scanned file, with per-field min/max stats merged
    /// across every input so the output COPC honestly advertises the
    /// full range of merged data. `None` when no input declares extras.
    pub extra_bytes_vlr: Option<Vec<u8>>,
    /// Header records the converter does not interpret, to copy to the
    /// output: the first file's, less any that another input lacks or
    /// holds with a different payload. A `CG_TIME_RANGE` record that
    /// every input holds is kept, spanning all their recordings. Shared
    /// with the octree builder, so a large record is in memory once.
    pub forwarded_vlrs: Arc<[ForwardedVlr]>,
    /// Trailing extra-byte width per point record. Zero when no extras
    /// are declared. Validated to be uniform across all inputs.
    pub num_extra_bytes: u16,
    /// COPC output point format (6, 7, or 8).
    pub point_format: u8,
    /// Whether GPS times are adjusted standard GPS time (global encoding
    /// bit 0), carried over from the inputs.
    pub gps_time_standard: bool,
}

/// Returns true if the LAS point format includes GPS time.
fn format_has_gps_time(fmt: u8) -> bool {
    // LAS formats 0 and 2 lack GPS time; all others (1, 3–10) include it.
    !matches!(fmt, 0 | 2)
}

/// Compare two `CrsKind` values, using `canonical_wkt` only as a
/// fallback when the kinds are mixed (one WKT-hash, one GeoTIFF-EPSG).
///
/// Returns `(equal, vertical_dropped)`. `vertical_dropped` is true when
/// horizontal codes match but vertical components differ — the caller
/// decides whether to accept this or treat it as a hard mismatch.
fn crs_kinds_compatible(a: CrsKind, b: CrsKind, canonical_wkt: Option<&[u8]>) -> (bool, bool) {
    match (a, b) {
        (CrsKind::WktHash(ha), CrsKind::WktHash(hb)) => (ha == hb, false),
        (CrsKind::GeoTiffEpsg(ah, av), CrsKind::GeoTiffEpsg(bh, bv)) => {
            if ah == bh && av == bv {
                (true, false)
            } else if ah == bh {
                (true, true)
            } else {
                (false, false)
            }
        }
        (CrsKind::WktHash(_), CrsKind::GeoTiffEpsg(gh, gv))
        | (CrsKind::GeoTiffEpsg(gh, gv), CrsKind::WktHash(_)) => {
            // Cross-format: parse the canonical WKT once to get its
            // trailing EPSG code(s) and compare to the GeoTIFF tuple.
            let Some(wkt) = canonical_wkt else {
                return (false, false);
            };
            let Some((wh, wv)) = get_epsg_from_wkt_crs_bytes(wkt) else {
                return (false, false);
            };
            if wh == gh && wv == gv {
                (true, false)
            } else if wh == gh {
                (true, true)
            } else {
                (false, false)
            }
        }
    }
}

/// Largest WKT the output can hold: a VLR payload's length is a u16.
const MAX_WKT_BYTES: usize = u16::MAX as usize;

/// Normalise a caller-assigned WKT CRS the way LAS 1.4 stores it: without
/// a UTF-8 byte-order mark or surrounding whitespace/NULs, NUL-terminated.
/// Rejected up front, before any point is read: empty or non-UTF-8 content,
/// text that doesn't open with a WKT keyword (`PROJCRS[`, `COMPD_CS[`, …),
/// and WKT too long for a VLR, which would otherwise only fail when the
/// writer starts, at the end of the conversion.
pub(crate) fn normalize_assigned_wkt(bytes: &[u8]) -> anyhow::Result<Vec<u8>> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    let text = std::str::from_utf8(bytes)
        .map_err(|_| anyhow::anyhow!("assigned CRS is not UTF-8 text"))?
        .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
    anyhow::ensure!(!text.is_empty(), "assigned CRS is empty");
    let keyword = text.split(['[', '(']).next().unwrap_or("");
    anyhow::ensure!(
        text.len() > keyword.len()
            && !keyword.is_empty()
            && keyword
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
        "assigned CRS is not WKT (expected e.g. PROJCRS[...]): {:?}",
        text.chars().take(40).collect::<String>()
    );
    let mut wkt = Vec::with_capacity(text.len() + 1);
    wkt.extend_from_slice(text.as_bytes());
    wkt.push(0);
    anyhow::ensure!(
        wkt.len() <= MAX_WKT_BYTES,
        "assigned CRS is {} bytes; a LAS VLR holds at most {MAX_WKT_BYTES}",
        wkt.len()
    );
    Ok(wkt)
}

/// Whether a record is a producer's own copy of the CRS: Phoenix
/// SpatialExplorer writes it in several encodings (`CRS_EPSG`,
/// `CRS_WKT2_2019`, `CRS_PROJ_JSON`, ...) beside the LAS WKT record.
/// With an assigned CRS these would contradict the output's WKT.
fn is_producer_crs_record(user_id: &str) -> bool {
    user_id.starts_with("CRS_")
}

/// One warning for each header record of the inputs that the output
/// does not carry, by user id and record id: a record whose content
/// differs between the inputs, or that only some of them hold, whichever
/// input that is, or a producer's copy of the CRS when one is assigned.
fn dropped_record_warnings(
    results: &[ScanResult],
    forwarded_vlrs: &[ForwardedVlr],
    crs_assigned: bool,
) -> Vec<String> {
    let kept: BTreeSet<(&str, u16)> = forwarded_vlrs
        .iter()
        .map(|v| (v.user_id.as_str(), v.record_id))
        .collect();
    let held: BTreeSet<(&str, u16)> = results
        .iter()
        .flat_map(|r| &r.forwarded_vlr_digests)
        .map(|(user_id, record_id, _)| (user_id.as_str(), *record_id))
        .collect();
    held.difference(&kept)
        .map(|&(user_id, record_id)| {
            let holders = results
                .iter()
                .filter(|r| {
                    r.forwarded_vlr_digests
                        .iter()
                        .any(|(u, id, _)| u == user_id && *id == record_id)
                })
                .count();
            let reason = if crs_assigned && is_producer_crs_record(user_id) {
                "it holds the inputs' CRS, which the assigned CRS replaces".to_owned()
            } else if holders == results.len() {
                "its content differs between the inputs".to_owned()
            } else {
                format!("only {holders} of the {} inputs hold it", results.len())
            };
            format!("Header record {user_id}/{record_id} is not written to the output: {reason}")
        })
        .collect()
}

/// A GPS week, in nanoseconds.
const WEEK_NS: u64 = 7 * 24 * 3600 * 1_000_000_000;

/// The warning for an output whose point times are seconds of the GPS
/// week while its recording time range is longer than a week: two points
/// of different weeks can then carry the same time, so a reader cannot
/// tell the week of a point. The output itself is complete.
///
/// Whether the times are seconds of the week comes from the `TIME_FORMAT`
/// record (Phoenix SpatialExplorer, which does not set the header's GPS
/// time type reliably) and from the header only when there is none.
fn week_time_span_warning(
    time_range: Option<(u64, u64)>,
    forwarded_vlrs: &[ForwardedVlr],
    gps_time_standard: bool,
) -> Option<String> {
    let (start, end) = time_range?;
    let span = end.saturating_sub(start);
    let week_time = forwarded_vlrs
        .iter()
        .find(|v| v.user_id == "TIME_FORMAT" && v.record_id == 9200)
        .map_or(!gps_time_standard, |v| {
            String::from_utf8_lossy(&v.data)
                .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0')
                == "Time of Week (seconds)"
        });
    (week_time && span > WEEK_NS).then(|| {
        format!(
            "The inputs' recordings span {:.1} days and their point times are seconds of \
             the GPS week: over more than 7 days the week of a point cannot be told from \
             the output",
            span as f64 / 86_400e9
        )
    })
}

/// Check that all scanned files agree on CRS and point format,
/// and derive the COPC output point format.
///
/// With `assigned_wkt` the output carries that CRS and the inputs' CRS
/// records are not compared.
pub fn validate(
    input_files: &[PathBuf],
    results: &[ScanResult],
    canonical_wkt: Option<Vec<u8>>,
    canonical_extra_bytes_vlr: Option<Vec<u8>>,
    forwarded_vlrs: Vec<ForwardedVlr>,
    temporal_index: Option<u32>,
    assigned_wkt: Option<&[u8]>,
) -> crate::Result<ValidatedInputs> {
    // An assigned CRS wins. Otherwise, if no input file carried a WKT CRS
    // but at least one carried a GeoTIFF EPSG, synthesize a canonical WKT
    // from the registry. The vertical component (if any) is discarded since
    // `crs-definitions` only covers horizontal codes.
    let canonical_wkt = match (assigned_wkt, canonical_wkt) {
        (Some(assigned), _) => Some(normalize_assigned_wkt(assigned)?),
        (None, Some(w)) => Some(w),
        (None, None) => results
            .iter()
            .find_map(|r| match r.crs {
                Some(CrsKind::GeoTiffEpsg(h, v)) => Some((h, v)),
                _ => None,
            })
            .and_then(|(horizontal, vertical)| {
                if vertical.is_some() {
                    warn!(
                        "Translating GeoTIFF CRS (EPSG:{horizontal}) to WKT for COPC output; \
                         vertical CRS will be dropped"
                    );
                }
                match crs_definitions::from_code(horizontal) {
                    Some(def) => Some(def.wkt.as_bytes().to_vec()),
                    None => {
                        warn!(
                            "GeoTIFF EPSG:{horizontal} not found in crs-definitions registry; \
                             output COPC will have no CRS"
                        );
                        None
                    }
                }
            }),
    };

    // Reference index for CRS errors: first file that has any CRS.
    // Naming this file (rather than file 0) in `CrsMismatch` errors
    // gives clearer attribution when the offending file is later in
    // the input order.
    let crs_file_index = results.iter().position(|r| r.crs.is_some()).unwrap_or(0);
    let reference_crs = results[crs_file_index].crs;

    let first_format = results[0].point_format_id;

    // First pass: CRS + point format consistency.
    for (i, r) in results.iter().enumerate() {
        if assigned_wkt.is_none() && i != crs_file_index {
            let (equal, dropped_vertical) = match (reference_crs, r.crs) {
                (None, None) => (true, false),
                (Some(a), Some(b)) => crs_kinds_compatible(a, b, canonical_wkt.as_deref()),
                _ => (false, false),
            };
            if !equal {
                return Err(Error::CrsMismatch {
                    file_a: input_files[crs_file_index].clone(),
                    file_b: input_files[i].clone(),
                });
            }
            if dropped_vertical {
                warn!(
                    "Vertical CRS component differs between {:?} and {:?}; ignoring it",
                    input_files[crs_file_index], input_files[i]
                );
            }
        }
        if r.point_format_id != first_format {
            return Err(Error::PointFormatMismatch {
                file_a: input_files[0].clone(),
                format_a: first_format,
                file_b: input_files[i].clone(),
                format_b: r.point_format_id,
            });
        }
    }

    // Reference for Extra Bytes diagnostics: first file with extras.
    let reference_extras_idx = results
        .iter()
        .position(|r| r.extra_bytes_parsed.is_some())
        .unwrap_or(0);
    let reference_extras_hash = results[reference_extras_idx].extra_bytes_schema_hash;
    let reference_num_extras = results[reference_extras_idx].num_extra_bytes;
    let reference_parsed = results[reference_extras_idx].extra_bytes_parsed.as_ref();

    // Second pass: Extra Bytes schema consistency.
    for (i, r) in results.iter().enumerate() {
        if i == reference_extras_idx {
            continue;
        }
        if r.extra_bytes_schema_hash == reference_extras_hash
            && r.num_extra_bytes == reference_num_extras
        {
            continue;
        }
        return Err(extras_mismatch_error(
            input_files,
            reference_extras_idx,
            reference_parsed,
            reference_num_extras,
            i,
            &results[i],
        ));
    }

    // GPS time type: week time can't be converted to standard time without
    // the week number, so inputs must agree. Formats without GPS time write
    // zeros, for which the type is moot; keep the standard-time default.
    let gps_time_standard = if format_has_gps_time(first_format) {
        let reference = results[0].gps_time_standard;
        if let Some(i) = results
            .iter()
            .position(|r| r.gps_time_standard != reference)
        {
            return Err(Error::GpsTimeTypeMismatch {
                file_a: input_files[0].clone(),
                file_b: input_files[i].clone(),
            });
        }
        reference
    } else {
        true
    };

    if let Some(temporal_stride) = temporal_index {
        if temporal_stride == 0 {
            return Err(Error::InvalidTemporalStride {
                stride: temporal_stride,
            });
        }

        if !format_has_gps_time(first_format) {
            return Err(Error::NoGpsTime {
                format: first_format,
            });
        }
    }

    // Stat-merge: take the canonical VLR bytes (first file's payload)
    // and patch the per-field min/max stats with the union across all
    // inputs. Producers compute per-file stats from each tile's own
    // points; without this, the output COPC would advertise stats from
    // an arbitrary single tile.
    let extra_bytes_vlr = match (canonical_extra_bytes_vlr, reference_parsed) {
        (Some(mut bytes), Some(_)) => {
            let per_file_parsed: Vec<ParsedExtraBytes> = results
                .iter()
                .filter_map(|r| r.extra_bytes_parsed.clone())
                .collect();
            if let Err(e) = merge_stats_into_canonical(&mut bytes, &per_file_parsed) {
                warn!("Could not merge Extra Bytes stats, using reference file's stats as-is: {e}");
            }
            Some(bytes)
        }
        (vlr, _) => vlr,
    };

    // A record only some inputs hold, or hold with another payload, would
    // not describe the merged output. The recording time range is the
    // exception: when every input holds one, the output's spans them all.
    let merged_time_range = results
        .iter()
        .map(|r| r.recording_time_range)
        .collect::<Option<Vec<_>>>()
        .and_then(|ranges| {
            let start = ranges.iter().map(|r| r.0).min()?;
            let end = ranges.iter().map(|r| r.1).max()?;
            Some((start, end))
        });
    let candidates = forwarded_vlrs.len();
    let forwarded_vlrs: Vec<ForwardedVlr> = forwarded_vlrs
        .into_iter()
        .filter_map(|mut vlr| {
            if assigned_wkt.is_some() && is_producer_crs_record(&vlr.user_id) {
                return None;
            }
            if let (Some(own), Some(merged)) = (vlr.time_range(), merged_time_range) {
                if own != merged {
                    vlr.set_time_range(merged);
                }
                return Some(vlr);
            }
            let digest = vlr.digest();
            results
                .iter()
                .all(|r| r.forwarded_vlr_digests.contains(&digest))
                .then_some(vlr)
        })
        .collect();
    debug!(
        "Forwarding {} of the first input's {candidates} uninterpreted header records",
        forwarded_vlrs.len()
    );
    for message in dropped_record_warnings(results, &forwarded_vlrs, assigned_wkt.is_some()) {
        warn!("{message}");
    }
    if let Some(message) =
        week_time_span_warning(merged_time_range, &forwarded_vlrs, gps_time_standard)
    {
        warn!("{message}");
    }

    let point_format = input_to_copc_format(first_format);
    debug!(
        "Input point format: {first_format}, output COPC point format: {point_format}, \
         extra bytes per point: {reference_num_extras}"
    );

    Ok(ValidatedInputs {
        wkt_crs: canonical_wkt,
        extra_bytes_vlr,
        forwarded_vlrs: forwarded_vlrs.into(),
        num_extra_bytes: reference_num_extras,
        point_format,
        gps_time_standard,
    })
}

/// Build an `Error::ExtraBytesMismatch` with a multi-line `detail`
/// string covering every structural difference between the reference
/// file and the offending file.
fn extras_mismatch_error(
    input_files: &[PathBuf],
    reference_idx: usize,
    reference_parsed: Option<&ParsedExtraBytes>,
    reference_num_extras: u16,
    other_idx: usize,
    other: &ScanResult,
) -> Error {
    let mut detail_lines: Vec<String> = Vec::new();

    if other.num_extra_bytes != reference_num_extras {
        detail_lines.push(format!(
            "  - point trailing-byte width differs: reference declares {} bytes, other declares {}",
            reference_num_extras, other.num_extra_bytes
        ));
    }

    match (reference_parsed, other.extra_bytes_parsed.as_ref()) {
        (Some(reference), Some(other_parsed)) => {
            for diff in diff_schemas(reference, other_parsed) {
                detail_lines.push(format!("  - {diff}"));
            }
        }
        (Some(_), None) => {
            detail_lines
                .push("  - reference declares an Extra Bytes VLR, other declares none".to_owned());
        }
        (None, Some(_)) => {
            detail_lines
                .push("  - other declares an Extra Bytes VLR, reference declares none".to_owned());
        }
        (None, None) => {}
    }

    let detail = if detail_lines.is_empty() {
        "  - (no structural differences detected; schema hashes diverged for an unknown reason)"
            .to_owned()
    } else {
        detail_lines.join("\n")
    };

    Error::ExtraBytesMismatch {
        file_a: input_files[reference_idx].clone(),
        file_b: input_files[other_idx].clone(),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extra_bytes::ParsedExtraBytes;
    use crate::octree::{Bounds, ForwardedVlr, ScanResult, bytes_hash};

    const WGS84_WKT: &[u8] = br#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]"#;
    const EPSG3006_WKT: &[u8] = br#"PROJCRS["SWEREF99 TM",BASEGEOGCRS["SWEREF99",DATUM["SWEREF99",ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4619]],CONVERSION["SWEREF99 TM",METHOD["Transverse Mercator",ID["EPSG",9807]],PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8801]],PARAMETER["Longitude of natural origin",15,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8802]],PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1],ID["EPSG",8805]],PARAMETER["False easting",500000,LENGTHUNIT["metre",1],ID["EPSG",8806]],PARAMETER["False northing",0,LENGTHUNIT["metre",1],ID["EPSG",8807]]],CS[Cartesian,2],AXIS["northing (N)",north,ORDER[1],LENGTHUNIT["metre",1]],AXIS["easting (E)",east,ORDER[2],LENGTHUNIT["metre",1]],USAGE[SCOPE["Topographic mapping (medium and small scale)."],AREA["Sweden - onshore and offshore."],BBOX[54.96,10.03,69.07,24.17]],ID["EPSG",3006]]"#;

    const RD_NEW_WKT: &[u8] = br#"PROJCS["Amersfoort / RD New",GEOGCS["Amersfoort",DATUM["Amersfoort",SPHEROID["Bessel 1841",6377397.155,299.1528128,AUTHORITY["EPSG","7004"]],AUTHORITY["EPSG","6289"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4289"]],PROJECTION["Oblique_Stereographic"],PARAMETER["latitude_of_origin",52.1561605555556],PARAMETER["central_meridian",5.38763888888889],PARAMETER["scale_factor",0.9999079],PARAMETER["false_easting",155000],PARAMETER["false_northing",463000],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","28992"]]"#;

    /// Build a minimal one-field Extra Bytes VLR payload with the given
    /// data type and per-axis min/max. Mirrors the helper in
    /// `extra_bytes::tests`, kept here so the validate tests can
    /// construct synthetic ScanResults without touching real LAS files.
    fn build_one_field_vlr(
        data_type: u8,
        name: &str,
        min0: f64,
        max0: f64,
    ) -> (Vec<u8>, ParsedExtraBytes) {
        let mut buf = vec![0u8; 192];
        buf[2] = data_type;
        buf[3] = 0b0000_0110; // min_bit + max_bit
        let nm = name.as_bytes();
        buf[4..4 + nm.len()].copy_from_slice(nm);
        buf[64..72].copy_from_slice(&min0.to_le_bytes()); // min
        buf[88..96].copy_from_slice(&max0.to_le_bytes()); // max
        let parsed = ParsedExtraBytes::parse(&buf).unwrap();
        (buf, parsed)
    }

    fn make_result(crs: Option<CrsKind>, fmt: u8) -> ScanResult {
        ScanResult {
            bounds: Bounds::empty(),
            point_count: 100,
            scale_x: 0.001,
            scale_y: 0.001,
            scale_z: 0.001,
            offset_x: 0.0,
            offset_y: 0.0,
            offset_z: 0.0,
            crs,
            extra_bytes_parsed: None,
            extra_bytes_schema_hash: None,
            num_extra_bytes: 0,
            point_format_id: fmt,
            gps_time_standard: true,
            max_laz_chunk_points: 0,
            forwarded_vlr_digests: Vec::new(),
            recording_time_range: None,
        }
    }

    fn make_result_with_extras(
        crs: Option<CrsKind>,
        parsed: ParsedExtraBytes,
        num_extra: u16,
        fmt: u8,
    ) -> ScanResult {
        let schema_hash = crate::extra_bytes::schema_hash(&parsed);
        ScanResult {
            bounds: Bounds::empty(),
            point_count: 100,
            scale_x: 0.001,
            scale_y: 0.001,
            scale_z: 0.001,
            offset_x: 0.0,
            offset_y: 0.0,
            offset_z: 0.0,
            crs,
            extra_bytes_parsed: Some(parsed),
            extra_bytes_schema_hash: Some(schema_hash),
            num_extra_bytes: num_extra,
            point_format_id: fmt,
            gps_time_standard: true,
            max_laz_chunk_points: 0,
            forwarded_vlr_digests: Vec::new(),
            recording_time_range: None,
        }
    }

    #[test]
    fn validate_single_file() {
        let files = vec![PathBuf::from("a.laz")];
        let results = vec![make_result(None, 3)];
        let v = validate(&files, &results, None, None, Vec::new(), None, None).unwrap();
        assert_eq!(v.point_format, 7);
        assert!(v.wkt_crs.is_none());
        assert!(v.extra_bytes_vlr.is_none());
        assert_eq!(v.num_extra_bytes, 0);
    }

    #[test]
    fn validate_matching_files() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let h = bytes_hash(WGS84_WKT);
        let results = vec![
            make_result(Some(CrsKind::WktHash(h)), 8),
            make_result(Some(CrsKind::WktHash(h)), 8),
        ];
        let v = validate(
            &files,
            &results,
            Some(WGS84_WKT.to_vec()),
            None,
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(v.point_format, 8);
        assert_eq!(v.wkt_crs.as_deref(), Some(WGS84_WKT));
    }

    #[test]
    fn validate_crs_wkt_and_geotiff() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![
            make_result(Some(CrsKind::WktHash(bytes_hash(EPSG3006_WKT))), 7),
            make_result(Some(CrsKind::GeoTiffEpsg(3006, None)), 7),
        ];
        let v = validate(
            &files,
            &results,
            Some(EPSG3006_WKT.to_vec()),
            None,
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(v.wkt_crs.as_deref(), Some(EPSG3006_WKT));
    }

    #[test]
    fn validate_crs_geotiff_and_wkt() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![
            make_result(Some(CrsKind::GeoTiffEpsg(3006, None)), 7),
            make_result(Some(CrsKind::WktHash(bytes_hash(EPSG3006_WKT))), 7),
        ];
        // canonical_wkt comes from the WKT file (file 1), even though the
        // GeoTIFF file is listed first.
        let v = validate(
            &files,
            &results,
            Some(EPSG3006_WKT.to_vec()),
            None,
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(v.wkt_crs.as_deref(), Some(EPSG3006_WKT));
    }

    #[test]
    fn validate_crs_geotiff_only_translates_via_registry() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![
            make_result(Some(CrsKind::GeoTiffEpsg(3006, None)), 7),
            make_result(Some(CrsKind::GeoTiffEpsg(3006, None)), 7),
        ];
        let v = validate(&files, &results, None, None, Vec::new(), None, None).unwrap();
        // The registry returns *some* WKT for EPSG:3006; we don't pin
        // the exact bytes (depends on crs-definitions version).
        assert!(v.wkt_crs.is_some());
        let wkt = v.wkt_crs.unwrap();
        assert!(wkt.windows(4).any(|w| w == b"3006"));
    }

    #[test]
    fn validate_crs_mismatch() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![
            make_result(Some(CrsKind::WktHash(bytes_hash(WGS84_WKT))), 7),
            make_result(Some(CrsKind::WktHash(bytes_hash(EPSG3006_WKT))), 7),
        ];
        let err = validate(
            &files,
            &results,
            Some(WGS84_WKT.to_vec()),
            None,
            Vec::new(),
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::CrsMismatch { .. }));
    }

    /// An assigned CRS is what the output carries, whatever the inputs say:
    /// records that disagree, a file without one, a GeoTIFF key.
    #[test]
    fn validate_assigned_crs_ignores_the_inputs_records() {
        let files = vec![
            PathBuf::from("a.laz"),
            PathBuf::from("b.laz"),
            PathBuf::from("c.laz"),
            PathBuf::from("d.laz"),
        ];
        let results = vec![
            make_result(Some(CrsKind::WktHash(bytes_hash(WGS84_WKT))), 7),
            make_result(Some(CrsKind::WktHash(bytes_hash(EPSG3006_WKT))), 7),
            make_result(None, 7),
            make_result(Some(CrsKind::GeoTiffEpsg(28992, None)), 7),
        ];
        let v = validate(
            &files,
            &results,
            Some(WGS84_WKT.to_vec()),
            None,
            Vec::new(),
            None,
            Some(EPSG3006_WKT),
        )
        .unwrap();
        assert_eq!(v.wkt_crs, Some([EPSG3006_WKT, b"\0"].concat()));
    }

    /// The assigned CRS replaces the one synthesized from GeoTIFF keys too.
    #[test]
    fn validate_assigned_crs_replaces_geotiff_keys() {
        let files = vec![PathBuf::from("a.laz")];
        let results = vec![make_result(Some(CrsKind::GeoTiffEpsg(3006, None)), 7)];
        let v = validate(
            &files,
            &results,
            None,
            None,
            Vec::new(),
            None,
            Some(WGS84_WKT),
        )
        .unwrap();
        assert_eq!(v.wkt_crs, Some([WGS84_WKT, b"\0"].concat()));
    }

    /// Library callers get the same stored WKT as the CLI: no BOM or
    /// surrounding whitespace/NULs, NUL-terminated.
    #[test]
    fn assigned_wkt_is_normalised() {
        let expected = [WGS84_WKT, b"\0"].concat();
        for input in [
            WGS84_WKT.to_vec(),
            [WGS84_WKT, b"\0"].concat(),
            [b"\xEF\xBB\xBF".as_slice(), WGS84_WKT, b"\r\n"].concat(),
            [b"  \n".as_slice(), WGS84_WKT, b"\n\0\0"].concat(),
        ] {
            assert_eq!(normalize_assigned_wkt(&input).unwrap(), expected);
        }
    }

    /// Bad assigned CRS bytes are refused before any point is read.
    #[test]
    fn assigned_wkt_rejects_what_cannot_be_a_crs() {
        for bad in [
            b"".to_vec(),
            b" \n\0".to_vec(),
            b"EPSG:28992".to_vec(),
            b"{\"type\": \"ProjectedCRS\"}".to_vec(),
            vec![0x4c, 0x41, 0x53, 0x46, 0xff, 0xfe],
            [b"PROJCRS[\"x\",".as_slice(), &vec![b'a'; 70_000], b"]"].concat(),
        ] {
            assert!(
                normalize_assigned_wkt(&bad).is_err(),
                "{:?}",
                &bad[..bad.len().min(20)]
            );
        }
        let files = vec![PathBuf::from("a.laz")];
        let results = vec![make_result(None, 7)];
        assert!(
            validate(
                &files,
                &results,
                None,
                None,
                Vec::new(),
                None,
                Some(b"EPSG:28992")
            )
            .is_err()
        );
    }

    /// Assigning a CRS lifts only the CRS comparison.
    #[test]
    fn validate_assigned_crs_still_compares_point_formats() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![make_result(None, 7), make_result(None, 0)];
        let err = validate(
            &files,
            &results,
            None,
            None,
            Vec::new(),
            None,
            Some(WGS84_WKT),
        )
        .unwrap_err();
        assert!(matches!(err, Error::PointFormatMismatch { .. }));
    }

    /// RD New (EPSG:28992) as WKT beside the same code as GeoTIFF keys: the
    /// trailing-code parse must read all five digits.
    #[test]
    fn validate_crs_wkt_and_geotiff_with_a_five_digit_code() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![
            make_result(Some(CrsKind::WktHash(bytes_hash(RD_NEW_WKT))), 7),
            make_result(Some(CrsKind::GeoTiffEpsg(28992, None)), 7),
        ];
        let v = validate(
            &files,
            &results,
            Some(RD_NEW_WKT.to_vec()),
            None,
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(v.wkt_crs.as_deref(), Some(RD_NEW_WKT));
    }

    #[test]
    fn validate_format_mismatch() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let results = vec![make_result(None, 3), make_result(None, 7)];
        let err = validate(&files, &results, None, None, Vec::new(), None, None).unwrap_err();
        assert!(matches!(err, Error::PointFormatMismatch { .. }));
    }

    #[test]
    fn validate_temporal_index_requires_gps_time() {
        let files = vec![PathBuf::from("a.laz")];
        let results = vec![make_result(None, 0)];
        let err = validate(&files, &results, None, None, Vec::new(), Some(1000), None).unwrap_err();
        assert!(matches!(err, Error::NoGpsTime { .. }));
    }

    #[test]
    fn validate_temporal_index_with_gps_time() {
        let files = vec![PathBuf::from("a.laz")];
        let results = vec![make_result(None, 1)];
        let v = validate(&files, &results, None, None, Vec::new(), Some(1000), None).unwrap();
        assert_eq!(v.point_format, 6);
    }

    fn forwarded(user_id: &str, data: &[u8]) -> ForwardedVlr {
        ForwardedVlr {
            user_id: user_id.to_owned(),
            record_id: 1,
            description: String::new(),
            data: data.to_vec(),
            extended: false,
        }
    }

    /// Of the first file's records, only those every input holds with the
    /// same payload are forwarded; a single input keeps all of its own.
    #[test]
    fn validate_forwards_the_records_every_input_agrees_on() {
        let shared = forwarded("EPOCH", b"2015");
        let differs = forwarded("TIME_RANGE", b"tile a");
        let only_a = forwarded("ONLY_A", b"a");
        let first = vec![shared.clone(), differs.clone(), only_a.clone()];

        let mut a = make_result(None, 6);
        a.forwarded_vlr_digests = first.iter().map(ForwardedVlr::digest).collect();
        let mut b = make_result(None, 6);
        b.forwarded_vlr_digests =
            vec![forwarded("TIME_RANGE", b"tile b").digest(), shared.digest()];

        let files = vec![PathBuf::from("a.laz")];
        let alone = std::slice::from_ref(&a);
        let v = validate(&files, alone, None, None, first.clone(), None, None).unwrap();
        assert_eq!(&v.forwarded_vlrs[..], first);

        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let v = validate(&files, &[a, b], None, None, first, None, None).unwrap();
        assert_eq!(&v.forwarded_vlrs[..], [shared]);
    }

    fn time_range(data: &[u8]) -> ForwardedVlr {
        ForwardedVlr {
            user_id: "CG_TIME_RANGE".to_owned(),
            record_id: 9300,
            description: String::new(),
            data: data.to_vec(),
            extended: false,
        }
    }

    fn result_with_records(records: &[ForwardedVlr]) -> ScanResult {
        let mut result = make_result(None, 6);
        result.forwarded_vlr_digests = records.iter().map(ForwardedVlr::digest).collect();
        result.recording_time_range = records.iter().find_map(ForwardedVlr::time_range);
        result
    }

    /// The recording time range is merged instead of compared: earliest
    /// start to latest end. It is dropped only when an input has none.
    #[test]
    fn validate_merges_the_recording_time_range() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let a = time_range(b"0200-300\0");
        let b = time_range(b"100-250");

        // A single input keeps its bytes, even when they are not canonical.
        let alone = [result_with_records(std::slice::from_ref(&a))];
        let v = validate(&files[..1], &alone, None, None, vec![a.clone()], None, None).unwrap();
        assert_eq!(&v.forwarded_vlrs[..], std::slice::from_ref(&a));

        let both = [
            result_with_records(std::slice::from_ref(&a)),
            result_with_records(std::slice::from_ref(&b)),
        ];
        let v = validate(&files, &both, None, None, vec![a.clone()], None, None).unwrap();
        assert_eq!(&v.forwarded_vlrs[..], [time_range(b"100-300\0")]);

        let one_without = [
            result_with_records(std::slice::from_ref(&a)),
            result_with_records(&[]),
        ];
        let v = validate(
            &files,
            &one_without,
            None,
            None,
            vec![a.clone()],
            None,
            None,
        )
        .unwrap();
        assert!(v.forwarded_vlrs.is_empty());

        // Text that is not a range falls back to the comparison.
        let unreadable = time_range(b"unknown");
        let mixed = [
            result_with_records(std::slice::from_ref(&a)),
            result_with_records(std::slice::from_ref(&unreadable)),
        ];
        let v = validate(&files, &mixed, None, None, vec![a], None, None).unwrap();
        assert!(v.forwarded_vlrs.is_empty());
    }

    /// Every record the output lacks is named once, with the reason, also
    /// when it is the first input that lacks it. Kept records are not.
    #[test]
    fn dropped_records_are_warned_about_by_name() {
        let shared = forwarded("EPOCH", b"2015");
        let a = [
            shared.clone(),
            forwarded("TILE", b"a"),
            forwarded("ONLY_A", b"a"),
        ];
        let b = [
            shared.clone(),
            forwarded("TILE", b"b"),
            forwarded("ONLY_B", b"b"),
        ];
        let results = [result_with_records(&a), result_with_records(&b)];

        assert_eq!(
            dropped_record_warnings(&results, std::slice::from_ref(&shared), false),
            [
                "Header record ONLY_A/1 is not written to the output: only 1 of the 2 inputs hold it",
                "Header record ONLY_B/1 is not written to the output: only 1 of the 2 inputs hold it",
                "Header record TILE/1 is not written to the output: its content differs between the inputs",
            ]
        );
        assert!(dropped_record_warnings(&results[..1], &a, false).is_empty());
    }

    /// An assigned CRS replaces the inputs': a producer's own copies of
    /// it are not forwarded, and the warning says why. Without one they
    /// are forwarded like any other record.
    #[test]
    fn validate_drops_producer_crs_records_when_a_crs_is_assigned() {
        let files = vec![PathBuf::from("a.laz")];
        let epoch = forwarded("EPOCH", b"2015");
        let records = vec![forwarded("CRS_EPSG", b"32631"), epoch.clone()];
        let results = [result_with_records(&records)];

        let v = validate(&files, &results, None, None, records.clone(), None, None).unwrap();
        assert_eq!(&v.forwarded_vlrs[..], records);

        let v = validate(&files, &results, None, None, records, None, Some(WGS84_WKT)).unwrap();
        assert_eq!(&v.forwarded_vlrs[..], [epoch]);
        assert_eq!(
            dropped_record_warnings(&results, &v.forwarded_vlrs, true),
            ["Header record CRS_EPSG/1 is not written to the output: \
              it holds the inputs' CRS, which the assigned CRS replaces"]
        );
    }

    /// Only week-time recordings spanning more than a week are warned about.
    #[test]
    fn week_time_span_warning_needs_week_time_and_more_than_a_week() {
        let time_format = |text: &[u8]| ForwardedVlr {
            user_id: "TIME_FORMAT".to_owned(),
            record_id: 9200,
            ..time_range(text)
        };
        let week_time = [time_format(b"Time of Week (seconds)\0")];
        let standard_time = [time_format(b"GPS Standard Time")];
        let eight_days = Some((1_000, 1_000 + 8 * 86_400 * 1_000_000_000));
        let six_days = Some((1_000, 1_000 + 6 * 86_400 * 1_000_000_000));

        let message = week_time_span_warning(eight_days, &week_time, true).unwrap();
        assert!(message.contains("span 8.0 days"), "{message}");
        assert_eq!(week_time_span_warning(six_days, &week_time, true), None);
        assert_eq!(
            week_time_span_warning(eight_days, &standard_time, false),
            None
        );
        assert_eq!(week_time_span_warning(None, &week_time, false), None);
        // Without the record the header's GPS time type decides.
        assert!(week_time_span_warning(eight_days, &[], false).is_some());
        assert_eq!(week_time_span_warning(eight_days, &[], true), None);
    }

    #[test]
    fn validate_extras_matching_with_identical_stats() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let (canonical, parsed_a) = build_one_field_vlr(10, "zNorm", -1.0, 10.0);
        let (_, parsed_b) = build_one_field_vlr(10, "zNorm", -1.0, 10.0);
        let results = vec![
            make_result_with_extras(None, parsed_a, 8, 3),
            make_result_with_extras(None, parsed_b, 8, 3),
        ];
        let v = validate(
            &files,
            &results,
            None,
            Some(canonical),
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(v.num_extra_bytes, 8);
        let merged = ParsedExtraBytes::parse(v.extra_bytes_vlr.as_ref().unwrap()).unwrap();
        assert_eq!(merged.stats[0].min[0], -1.0);
        assert_eq!(merged.stats[0].max[0], 10.0);
    }

    /// Two files declare the *same logical schema* but have different
    /// per-file stats (different min/max because the data ranges
    /// differ). The schema-hash check must accept the inputs and merge
    /// stats honestly into the output.
    #[test]
    fn validate_extras_same_schema_different_stats_is_accepted() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let (canonical, parsed_a) = build_one_field_vlr(10, "zNorm", -4.5, 10.0);
        let (_, parsed_b) = build_one_field_vlr(10, "zNorm", -2.0, 24.7);
        let results = vec![
            make_result_with_extras(None, parsed_a, 8, 3),
            make_result_with_extras(None, parsed_b, 8, 3),
        ];
        let v = validate(
            &files,
            &results,
            None,
            Some(canonical),
            Vec::new(),
            None,
            None,
        )
        .unwrap();
        let merged = ParsedExtraBytes::parse(v.extra_bytes_vlr.as_ref().unwrap()).unwrap();
        // Output stats must be the union: min from a, max from b.
        assert_eq!(merged.stats[0].min[0], -4.5);
        assert_eq!(merged.stats[0].max[0], 24.7);
    }

    #[test]
    fn validate_extras_data_type_mismatch_lists_field() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let (canonical, parsed_a) = build_one_field_vlr(3, "treeId", 0.0, 0.0); // u16
        let (_, parsed_b) = build_one_field_vlr(5, "treeId", 0.0, 0.0); // u32
        let results = vec![
            make_result_with_extras(None, parsed_a, 2, 3),
            make_result_with_extras(None, parsed_b, 4, 3),
        ];
        let err = validate(
            &files,
            &results,
            None,
            Some(canonical),
            Vec::new(),
            None,
            None,
        )
        .unwrap_err();
        let Error::ExtraBytesMismatch {
            file_a,
            file_b,
            detail,
        } = err
        else {
            panic!("expected ExtraBytesMismatch");
        };
        assert_eq!(file_a, PathBuf::from("a.laz"));
        assert_eq!(file_b, PathBuf::from("b.laz"));
        // Trailing-byte width mismatch (u16 -> 2 bytes, u32 -> 4 bytes)
        // and per-field data_type difference must both be reported.
        assert!(
            detail.contains("trailing-byte width"),
            "expected width line, got:\n{detail}"
        );
        assert!(
            detail.contains("data_type") && detail.contains("treeId"),
            "expected per-field data_type diff for treeId, got:\n{detail}"
        );
        assert!(detail.contains("u16"));
        assert!(detail.contains("u32"));
    }

    #[test]
    fn validate_extras_one_file_lacks_them() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let (canonical, parsed_a) = build_one_field_vlr(10, "zNorm", 0.0, 0.0);
        let results = vec![
            make_result_with_extras(None, parsed_a, 8, 3),
            make_result(None, 3), // no extras
        ];
        let err = validate(
            &files,
            &results,
            None,
            Some(canonical),
            Vec::new(),
            None,
            None,
        )
        .unwrap_err();
        let Error::ExtraBytesMismatch { detail, .. } = err else {
            panic!("expected ExtraBytesMismatch");
        };
        assert!(
            detail.contains("declares an Extra Bytes VLR") && detail.contains("declares none"),
            "expected presence-mismatch line, got:\n{detail}"
        );
    }

    /// All differences must be listed in a single error, not just the
    /// first one — so the user can fix the whole input set in one pass
    /// rather than re-running once per discovered problem.
    #[test]
    fn validate_extras_lists_all_differences() {
        let files = vec![PathBuf::from("a.laz"), PathBuf::from("b.laz")];
        let (canonical, parsed_a) = build_one_field_vlr(3, "treeId", 0.0, 0.0);
        let (mut other_bytes, _) = build_one_field_vlr(5, "treeId", 0.0, 0.0);
        // Force a description mismatch on top of the data_type mismatch.
        let desc = b"different desc";
        other_bytes[160..160 + desc.len()].copy_from_slice(desc);
        let parsed_b = ParsedExtraBytes::parse(&other_bytes).unwrap();
        let results = vec![
            make_result_with_extras(None, parsed_a, 2, 3),
            make_result_with_extras(None, parsed_b, 4, 3),
        ];
        let err = validate(
            &files,
            &results,
            None,
            Some(canonical),
            Vec::new(),
            None,
            None,
        )
        .unwrap_err();
        let Error::ExtraBytesMismatch { detail, .. } = err else {
            panic!("expected ExtraBytesMismatch");
        };
        assert!(
            detail.contains("data_type"),
            "missing data_type diff in: {detail}"
        );
        assert!(
            detail.contains("description"),
            "missing description diff in: {detail}"
        );
    }
}
