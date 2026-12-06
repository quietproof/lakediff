use std::collections::HashMap;

use lakediff_core::{LakeDiffError, Result};
use roaring::RoaringTreemap;
use serde::Deserialize;

/// Magic bytes at the start and trailer of a `PFA1` Puffin container.
pub const PUFFIN_MAGIC: [u8; 4] = *b"PFA1";
/// 4-byte magic prefix inside a `deletion-vector-v1` blob payload.
pub const DV_BLOB_MAGIC: [u8; 4] = [0xD1, 0xD3, 0x39, 0x64];
/// Puffin blob type identifier for Iceberg/DuckLake 64-bit Roaring deletion vectors.
pub const DV_BLOB_TYPE: &str = "deletion-vector-v1";

#[derive(Debug, Deserialize)]
struct PuffinFooter {
    #[serde(default)]
    blobs: Vec<PuffinBlobMeta>,
}

#[derive(Debug, Deserialize)]
struct PuffinBlobMeta {
    #[serde(rename = "type")]
    blob_type: String,
    #[serde(rename = "snapshot-id", default)]
    snapshot_id: Option<i64>,
    offset: u64,
    length: u64,
    #[serde(default)]
    properties: HashMap<String, String>,
}

/// Decode a single Puffin `deletion-vector-v1` blob (`[4B BE len][D1 D3 39 64][Roaring64][4B BE CRC32]`).
///
/// The CRC-32 checksum is computed over `[D1 D3 39 64 + Roaring64]` (excluding the 4-byte length prefix
/// and 4-byte trailing CRC).
pub fn decode_deletion_vector_v1(bytes: &[u8]) -> Result<RoaringTreemap> {
    if bytes.len() < 12 {
        return Err(LakeDiffError::External(format!(
            "deletion-vector-v1 payload too short ({} bytes, minimum 12)",
            bytes.len()
        )));
    }

    let len = usize::try_from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .map_err(|_| {
            LakeDiffError::External("deletion-vector-v1 length exceeds usize".to_owned())
        })?;
    if len < 4 {
        return Err(LakeDiffError::External(format!(
            "deletion-vector-v1 payload length {len} is smaller than 4-byte magic"
        )));
    }

    let expected_total = len
        .checked_add(8)
        .ok_or_else(|| LakeDiffError::External("deletion-vector-v1 length overflow".to_owned()))?;
    if bytes.len() != expected_total {
        return Err(LakeDiffError::External(format!(
            "deletion-vector-v1 length mismatch: expected {expected_total} bytes, got {}",
            bytes.len()
        )));
    }

    let payload = &bytes[4..4 + len];
    if payload[..4] != DV_BLOB_MAGIC {
        return Err(LakeDiffError::External(format!(
            "invalid deletion-vector-v1 magic: {:02x?}",
            &payload[..4]
        )));
    }

    let crc_offset = 4 + len;
    let expected_crc = u32::from_be_bytes([
        bytes[crc_offset],
        bytes[crc_offset + 1],
        bytes[crc_offset + 2],
        bytes[crc_offset + 3],
    ]);
    let actual_crc = crc32fast::hash(payload);
    if actual_crc != expected_crc {
        return Err(LakeDiffError::External(format!(
            "deletion-vector-v1 CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )));
    }

    RoaringTreemap::deserialize_from(&payload[4..]).map_err(|e| {
        LakeDiffError::External(format!("invalid RoaringTreemap in deletion-vector-v1: {e}"))
    })
}

/// Decode a Puffin deletion-vector file (`PFA1` container or bare `deletion-vector-v1` blob).
///
/// - When `bytes` does not start with `b"PFA1"`, decodes it as a bare `deletion-vector-v1` blob.
/// - When `bytes` starts with `b"PFA1"`, validates trailer magic & `flags == 0` (rejecting
///   compressed/flagged footers with [`LakeDiffError::Unsupported`]), parses the JSON footer,
///   filters `deletion-vector-v1` blobs by optional `ref_file` and `max_snapshot`, sorts matching
///   blobs by `(ducklake-snapshot-id, offset)` ascending, and unions their [`RoaringTreemap`]s.
pub fn decode_puffin_dvs(
    bytes: &[u8],
    max_snapshot: Option<i64>,
    ref_file: Option<&str>,
) -> Result<RoaringTreemap> {
    if !bytes.starts_with(&PUFFIN_MAGIC) {
        return decode_deletion_vector_v1(bytes);
    }

    if bytes.len() < 16 {
        return Err(LakeDiffError::External(format!(
            "Puffins PFA1 container too short ({} bytes, minimum 16)",
            bytes.len()
        )));
    }

    let trailer_start = bytes.len() - 12;
    if bytes[bytes.len() - 4..] != PUFFIN_MAGIC {
        return Err(LakeDiffError::External(
            "invalid Puffin container: missing trailing PFA1 magic".to_owned(),
        ));
    }

    let footer_size = usize::try_from(u32::from_le_bytes([
        bytes[trailer_start],
        bytes[trailer_start + 1],
        bytes[trailer_start + 2],
        bytes[trailer_start + 3],
    ]))
    .map_err(|_| LakeDiffError::External("Puffin footer size exceeds usize".to_owned()))?;
    let flags = u32::from_le_bytes([
        bytes[trailer_start + 4],
        bytes[trailer_start + 5],
        bytes[trailer_start + 6],
        bytes[trailer_start + 7],
    ]);

    if flags != 0 {
        return Err(LakeDiffError::Unsupported(format!(
            "unsupported Puffin footer flags {flags:#x} (compressed or flagged footers are not supported)"
        )));
    }

    let footer_start = trailer_start
        .checked_sub(footer_size)
        .filter(|&start| start >= 4)
        .ok_or_else(|| {
            LakeDiffError::External(format!(
                "invalid Puffin footer size {footer_size} for container of {} bytes",
                bytes.len()
            ))
        })?;

    let footer: PuffinFooter = serde_json::from_slice(&bytes[footer_start..trailer_start])
        .map_err(|e| LakeDiffError::External(format!("invalid Puffin JSON footer: {e}")))?;

    let mut matching: Vec<(i64, usize, usize)> = Vec::new();
    for blob in &footer.blobs {
        if blob.blob_type != DV_BLOB_TYPE {
            continue;
        }

        if let Some(target) = ref_file {
            let Some(prop_ref) = blob.properties.get("referenced-data-file") else {
                continue;
            };
            if !matches_ref_file(prop_ref, target) {
                continue;
            }
        }

        let snap_id = if let Some(raw_snap) = blob.properties.get("ducklake-snapshot-id") {
            let parsed = raw_snap.trim().parse::<i64>().map_err(|e| {
                LakeDiffError::External(format!(
                    "invalid ducklake-snapshot-id `{raw_snap}` in Puffin blob: {e}"
                ))
            })?;
            Some(parsed)
        } else {
            blob.snapshot_id.filter(|&id| id >= 0)
        };

        if let Some(max_s) = max_snapshot
            && let Some(s) = snap_id
            && s > max_s
        {
            continue;
        }

        let offset = usize::try_from(blob.offset)
            .map_err(|_| LakeDiffError::External("Puffin blob offset exceeds usize".to_owned()))?;
        let length = usize::try_from(blob.length)
            .map_err(|_| LakeDiffError::External("Puffin blob length exceeds usize".to_owned()))?;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| LakeDiffError::External("Puffin blob range overflow".to_owned()))?;
        if offset < 4 || end > footer_start {
            return Err(LakeDiffError::External(format!(
                "Puffin blob range [{offset}..{end}) out of bounds (payload ends at {footer_start})"
            )));
        }

        matching.push((snap_id.unwrap_or(i64::MIN), offset, end));
    }

    matching.sort_by_key(|&(snap, off, _)| (snap, off));

    let mut out = RoaringTreemap::new();
    for (_, start, end) in matching {
        let dv = decode_deletion_vector_v1(&bytes[start..end])?;
        out |= dv;
    }

    Ok(out)
}

fn normalize_ref_path(path: &str) -> String {
    let stripped = path.trim().strip_prefix("file://").unwrap_or(path.trim());
    let normalized = stripped.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        parts.push(seg);
    }
    parts.join("/")
}

fn matches_ref_file(prop_ref: &str, target: &str) -> bool {
    let a = normalize_ref_path(prop_ref);
    let b = normalize_ref_path(target);
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a == b {
        return true;
    }
    b.ends_with(&format!("/{a}")) || a.ends_with(&format!("/{b}"))
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use super::*;

    fn build_bare_dv(values: &[u64]) -> Vec<u8> {
        let mut tm = RoaringTreemap::new();
        for &v in values {
            tm.insert(v);
        }
        let mut bitmap = Vec::new();
        tm.serialize_into(&mut bitmap).unwrap();

        let mut payload = Vec::with_capacity(4 + bitmap.len());
        payload.extend_from_slice(&DV_BLOB_MAGIC);
        payload.extend_from_slice(&bitmap);

        let len = u32::try_from(payload.len()).unwrap();
        let crc = crc32fast::hash(&payload);

        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&payload);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    fn build_pfa1(blobs_spec: &[(&[u64], &str, Option<i64>)], flags: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&PUFFIN_MAGIC);

        let mut json_blobs = Vec::new();
        for (rows, ref_file, snap) in blobs_spec {
            let blob_bytes = build_bare_dv(rows);
            let offset = buf.len();
            let length = blob_bytes.len();
            buf.extend_from_slice(&blob_bytes);

            let mut props = serde_json::Map::new();
            props.insert(
                "referenced-data-file".to_owned(),
                serde_json::Value::String((*ref_file).to_owned()),
            );
            if let Some(s) = snap {
                props.insert(
                    "ducklake-snapshot-id".to_owned(),
                    serde_json::Value::String(s.to_string()),
                );
            }
            json_blobs.push(serde_json::json!({
                "type": DV_BLOB_TYPE,
                "fields": [],
                "snapshot-id": -1,
                "sequence-number": -1,
                "offset": offset,
                "length": length,
                "properties": props,
            }));
        }

        let footer = serde_json::json!({
            "blobs": json_blobs,
            "properties": { "created-by": "test" }
        });
        let footer_bytes = serde_json::to_vec(&footer).unwrap();
        let footer_len = u32::try_from(footer_bytes.len()).unwrap();

        buf.extend_from_slice(&footer_bytes);
        buf.extend_from_slice(&footer_len.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&PUFFIN_MAGIC);
        buf
    }

    #[test]
    fn decode_empirical_duckdb_bare_dv() {
        // Exact 42-byte bare deletion-vector-v1 emitted by duckdb v2.0.1 for deleted row 5.
        let bare: [u8; 42] = [
            0x00, 0x00, 0x00, 0x22, 0xd1, 0xd3, 0x39, 0x64, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x30, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x05, 0x00, 0x8a, 0xd1, 0x40, 0xf0,
        ];
        let tm = decode_deletion_vector_v1(&bare).unwrap();
        assert_eq!(tm.iter().collect::<Vec<_>>(), vec![5]);

        let tm2 = decode_puffin_dvs(&bare, Some(1), Some("any.parquet")).unwrap();
        assert_eq!(tm2.iter().collect::<Vec<_>>(), vec![5]);
    }

    #[test]
    fn decode_pfa1_filters_by_snapshot_and_ref_file() {
        let pfa = build_pfa1(
            &[
                (&[5], "data/main/t/part-0.parquet", Some(3)),
                (&[5, 10], "data/main/t/part-0.parquet", Some(4)),
                (&[5, 10, 20], "data/main/t/part-0.parquet", Some(5)),
                (&[99], "data/main/t/part-1.parquet", Some(3)),
            ],
            0,
        );

        let s3 =
            decode_puffin_dvs(&pfa, Some(3), Some("/tmp/lake/data/main/t/part-0.parquet")).unwrap();
        assert_eq!(s3.iter().collect::<Vec<_>>(), vec![5]);

        let s4 = decode_puffin_dvs(&pfa, Some(4), Some("data/main/t/part-0.parquet")).unwrap();
        assert_eq!(s4.iter().collect::<Vec<_>>(), vec![5, 10]);

        let s5 = decode_puffin_dvs(&pfa, Some(5), Some("./data/main/t/part-0.parquet")).unwrap();
        assert_eq!(s5.iter().collect::<Vec<_>>(), vec![5, 10, 20]);

        let p1 = decode_puffin_dvs(&pfa, Some(5), Some("data/main/t/part-1.parquet")).unwrap();
        assert_eq!(p1.iter().collect::<Vec<_>>(), vec![99]);

        let missing = decode_puffin_dvs(&pfa, Some(5), Some("data/main/t/other.parquet")).unwrap();
        assert!(missing.is_empty());
    }

    #[test]
    fn reject_corrupt_crc_magic_and_nonzero_flags() {
        let mut bare = build_bare_dv(&[1, 2, 3]);
        let last = bare.len() - 1;
        bare[last] ^= 0xFF;
        assert!(decode_deletion_vector_v1(&bare).is_err());

        let mut bad_magic = build_bare_dv(&[1]);
        bad_magic[4] = 0x00;
        assert!(decode_deletion_vector_v1(&bad_magic).is_err());

        let flagged = build_pfa1(&[(&[1], "f.parquet", Some(1))], 1);
        let err = decode_puffin_dvs(&flagged, None, None).unwrap_err();
        assert!(matches!(err, LakeDiffError::Unsupported(_)));
    }
}
