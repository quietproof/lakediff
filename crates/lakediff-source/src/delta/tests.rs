use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{MapBuilder, StringBuilder, StructBuilder};
use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Fields, Schema};
use lakediff_core::hasher::CompiledHashPlan;
use lakediff_core::{LakeDiffError, MemoryBudget};
use parquet::arrow::ArrowWriter;
use roaring::RoaringTreemap;
use serde_json::json;
use url::Url;

use crate::traits::{HydrationRequest, LakeSource, ScanOptions};
use crate::{DeltaSource, open_source};

fn write_parquet(path: &Path, batch: &RecordBatch) -> u64 {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    std::fs::metadata(path).unwrap().len()
}

fn make_id_val_batch(ids: &[i64], vals: &[&str]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Utf8, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(StringArray::from(vals.to_vec())),
        ],
    )
    .unwrap()
}

fn protocol_json(
    min_reader: i32,
    min_writer: i32,
    reader_features: Option<&[&str]>,
) -> serde_json::Value {
    let mut p = json!({
        "minReaderVersion": min_reader,
        "minWriterVersion": min_writer,
    });
    if let Some(rf) = reader_features {
        p["readerFeatures"] = json!(rf);
        if min_writer >= 7 {
            p["writerFeatures"] = json!(rf);
        }
    }
    json!({ "protocol": p })
}

fn metadata_json(schema_json: &serde_json::Value, config: serde_json::Value) -> serde_json::Value {
    json!({
        "metaData": {
            "id": "11111111-1111-1111-1111-111111111111",
            "format": { "provider": "parquet", "options": {} },
            "schemaString": schema_json.to_string(),
            "partitionColumns": [],
            "configuration": config,
            "createdTime": 1700000000000_i64
        }
    })
}

fn add_json(
    path: &str,
    size: u64,
    num_records: u64,
    dv: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut add = json!({
        "path": path,
        "partitionValues": {},
        "size": size,
        "modificationTime": 1700000000000_i64,
        "dataChange": true,
        "stats": json!({ "numRecords": num_records }).to_string(),
    });
    if let Some(dv_obj) = dv {
        add["deletionVector"] = dv_obj;
    }
    json!({ "add": add })
}

fn write_commit(log_dir: &Path, version: u64, actions: &[serde_json::Value]) {
    std::fs::create_dir_all(log_dir).unwrap();
    let filename = format!("{version:020}.json");
    let lines: Vec<String> = actions.iter().map(serde_json::Value::to_string).collect();
    std::fs::write(log_dir.join(filename), lines.join("\n") + "\n").unwrap();
}

fn write_persisted_dv_file(path: &Path, deleted_rows: &[u64]) -> (i32, i64) {
    let mut tm = RoaringTreemap::new();
    for &r in deleted_rows {
        tm.insert(r);
    }
    let mut bitmap_bytes = Vec::new();
    tm.serialize_into(&mut bitmap_bytes).unwrap();

    let magic: u32 = 1681511377;
    let mut payload = Vec::with_capacity(4 + bitmap_bytes.len());
    payload.extend_from_slice(&magic.to_le_bytes());
    payload.extend_from_slice(&bitmap_bytes);

    let dv_size = i32::try_from(payload.len()).unwrap();
    let crc = crc32fast::hash(&payload);

    let mut file_bytes = Vec::with_capacity(1 + 4 + payload.len() + 4);
    file_bytes.push(0x01);
    file_bytes.extend_from_slice(&u32::try_from(dv_size).unwrap().to_be_bytes());
    file_bytes.extend_from_slice(&payload);
    file_bytes.extend_from_slice(&crc.to_be_bytes());
    std::fs::write(path, file_bytes).unwrap();

    (dv_size, i64::try_from(deleted_rows.len()).unwrap())
}

// 1. 100-file Delta table where 1 file changes between @0 and @1 — file_identities() matches 99/100 files identically.
#[tokio::test]
async fn test_delta_100_files_o_delta_identity_pruning() {
    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");

    let schema_json = json!({
        "type": "struct",
        "fields": [
            { "name": "id", "type": "long", "nullable": false, "metadata": {} },
            { "name": "val", "type": "string", "nullable": false, "metadata": {} }
        ]
    });

    let mut v0_actions = vec![
        protocol_json(1, 2, None),
        metadata_json(&schema_json, json!({})),
    ];

    for i in 0..100 {
        let rel = format!("part-{i:03}.parquet");
        let batch = make_id_val_batch(&[i], &[&format!("v{i}")]);
        let size = write_parquet(&dir.path().join(&rel), &batch);
        v0_actions.push(add_json(&rel, size, 1, None));
    }
    write_commit(&log_dir, 0, &v0_actions);

    let new_rel = "part-042-v2.parquet";
    let new_batch = make_id_val_batch(&[42], &["v42-updated"]);
    let new_size = write_parquet(&dir.path().join(new_rel), &new_batch);
    let v1_actions = vec![
        json!({
            "remove": {
                "path": "part-042.parquet",
                "deletionTimestamp": 1700000001000_i64,
                "dataChange": true
            }
        }),
        add_json(new_rel, new_size, 1, None),
    ];
    write_commit(&log_dir, 1, &v1_actions);

    let src_v0 = open_source(&format!("delta://{}@0", dir.path().display()))
        .await
        .unwrap();
    let src_v1 = open_source(&format!("{}@1", dir.path().display()))
        .await
        .unwrap();

    let ids_v0 = src_v0.file_identity_metadata().await.unwrap();
    let ids_v1 = src_v1.file_identity_metadata().await.unwrap();
    assert_eq!(ids_v0.len(), 100);
    assert_eq!(ids_v1.len(), 100);

    type FileIdentityKey<'a> = (
        &'a Option<u64>,
        &'a Option<(u64, u64)>,
        &'a Option<i128>,
        &'a Option<String>,
    );
    let map_v0: HashMap<&str, FileIdentityKey<'_>> = ids_v0
        .iter()
        .map(|f| {
            (
                f.path.as_str(),
                (
                    &f.file_size_bytes,
                    &f.local_dev_ino,
                    &f.mtime_ns,
                    &f.version,
                ),
            )
        })
        .collect();

    let mut matched = 0usize;
    let mut changed_paths = Vec::new();
    for f in &ids_v1 {
        if let Some(prev) = map_v0.get(f.path.as_str()) {
            if *prev
                == (
                    &f.file_size_bytes,
                    &f.local_dev_ino,
                    &f.mtime_ns,
                    &f.version,
                )
            {
                matched += 1;
            }
        } else {
            changed_paths.push(f.path.clone());
        }
    }
    assert_eq!(matched, 99);
    assert_eq!(changed_paths, vec!["part-042-v2.parquet".to_owned()]);
}

// 2. Deletion vector excludes deleted rows accurately in open_scan, open_hashed_scan, and hydrate_rows.
#[tokio::test]
async fn test_delta_deletion_vector_scan_hash_and_hydrate() {
    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");

    let batch = make_id_val_batch(&[10, 11, 12, 13, 14], &["a", "b", "c", "d", "e"]);
    let size = write_parquet(&dir.path().join("part-0.parquet"), &batch);

    let dv_path = dir.path().join("deletion_vector_0.bin");
    let (dv_size, dv_card) = write_persisted_dv_file(&dv_path, &[1, 3]);
    let dv_url = Url::from_file_path(&dv_path).unwrap().to_string();

    let schema_json = json!({
        "type": "struct",
        "fields": [
            { "name": "id", "type": "long", "nullable": false, "metadata": {} },
            { "name": "val", "type": "string", "nullable": false, "metadata": {} }
        ]
    });

    write_commit(
        &log_dir,
        0,
        &[
            protocol_json(3, 7, Some(&["deletionVectors"])),
            metadata_json(
                &schema_json,
                json!({ "delta.enableDeletionVectors": "true" }),
            ),
            add_json(
                "part-0.parquet",
                size,
                5,
                Some(json!({
                    "storageType": "p",
                    "pathOrInlineDv": dv_url,
                    "offset": 1,
                    "sizeInBytes": dv_size,
                    "cardinality": dv_card
                })),
            ),
        ],
    );

    let src = DeltaSource::open(
        format!("delta://{}", dir.path().display()),
        &crate::SourceUri::LocalPath(dir.path().to_path_buf()),
        None,
    )
    .await
    .unwrap();

    let meta = src.snapshot_meta().await.unwrap();
    assert_eq!(meta.total_rows, 3);

    // open_scan
    let mut rx = src
        .open_scan(ScanOptions::with_budget(Arc::new(MemoryBudget::default())))
        .unwrap();
    let mut scanned_ids = Vec::new();
    while let Some(item) = rx.recv().await {
        let b = item.unwrap();
        let col = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..b.num_rows() {
            scanned_ids.push(col.value(i));
        }
    }
    assert_eq!(scanned_ids, vec![10, 12, 14]);

    // open_hashed_scan
    let plan = Arc::new(CompiledHashPlan::for_snapshot(
        &["id".to_owned()],
        &["val".to_owned()],
    ));
    let mut hrx = src
        .open_hashed_scan(
            ScanOptions::with_budget(Arc::new(MemoryBudget::default())),
            plan,
        )
        .unwrap();
    let mut hashed_offsets = Vec::new();
    while let Some(chunk) = hrx.recv().await {
        for rec in chunk.unwrap().records {
            hashed_offsets.push(rec.loc.row_offset);
        }
    }
    assert_eq!(hashed_offsets, vec![0, 2, 4]);

    // hydrate_rows (requesting deleted offsets 1, 3 and surviving offsets 0, 4)
    let hydrated = src
        .hydrate_rows(
            &[HydrationRequest {
                file_idx: 0,
                row_offsets: vec![4, 1, 3, 0],
            }],
            &["id".to_owned(), "val".to_owned()],
        )
        .await
        .unwrap();
    let mut got_ids = Vec::new();
    let mut got_offsets = Vec::new();
    for hb in hydrated {
        let ids = hb
            .batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for (i, &off) in hb.row_offsets.iter().enumerate().take(hb.batch.num_rows()) {
            got_ids.push(ids.value(i));
            got_offsets.push(off);
        }
    }
    assert_eq!(got_offsets, vec![0, 4]);
    assert_eq!(got_ids, vec![10, 14]);
}

// 3. columnMapping.mode = "name" (col-<uuid>) resolves logical columns cleanly.
#[tokio::test]
async fn test_delta_column_mapping_name_mode() {
    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");

    let phys_id = "col-11111111-1111-1111-1111-111111111111";
    let phys_email = "col-22222222-2222-2222-2222-222222222222";
    let phys_schema = Arc::new(Schema::new(vec![
        Field::new(phys_id, DataType::Int64, false),
        Field::new(phys_email, DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        phys_schema,
        vec![
            Arc::new(Int64Array::from(vec![101, 102])),
            Arc::new(StringArray::from(vec!["a@delta.io", "b@delta.io"])),
        ],
    )
    .unwrap();
    let size = write_parquet(&dir.path().join("part-0.parquet"), &batch);

    let schema_json = json!({
        "type": "struct",
        "fields": [
            {
                "name": "user_id",
                "type": "long",
                "nullable": false,
                "metadata": {
                    "delta.columnMapping.id": 1,
                    "delta.columnMapping.physicalName": phys_id
                }
            },
            {
                "name": "email",
                "type": "string",
                "nullable": false,
                "metadata": {
                    "delta.columnMapping.id": 2,
                    "delta.columnMapping.physicalName": phys_email
                }
            }
        ]
    });

    write_commit(
        &log_dir,
        0,
        &[
            protocol_json(2, 5, None),
            metadata_json(&schema_json, json!({ "delta.columnMapping.mode": "name" })),
            add_json("part-0.parquet", size, 2, None),
        ],
    );

    let src = open_source(dir.path().to_str().unwrap()).await.unwrap();
    let meta = src.snapshot_meta().await.unwrap();
    let names: Vec<&str> = meta.schema_fields.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["user_id", "email"]);

    let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
    opts.projected_columns = Some(vec!["email".to_owned()]);
    let mut rx = src.open_scan(opts).unwrap();
    let batch = rx.recv().await.unwrap().unwrap();
    assert_eq!(batch.num_columns(), 1);
    assert_eq!(batch.schema().field(0).name(), "email");
    let emails = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(emails.value(0), "a@delta.io");
    assert_eq!(emails.value(1), "b@delta.io");
}

// 4. V2 checkpoint + _sidecars/*.parquet resolves all active files accurately.
#[tokio::test]
async fn test_delta_v2_checkpoint_with_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");
    let sidecar_dir = log_dir.join("_sidecars");
    std::fs::create_dir_all(&sidecar_dir).unwrap();

    let s1 = write_parquet(
        &dir.path().join("part-a.parquet"),
        &make_id_val_batch(&[1, 2], &["x", "y"]),
    );
    let s2 = write_parquet(
        &dir.path().join("part-b.parquet"),
        &make_id_val_batch(&[3], &["z"]),
    );

    // Build sidecar Parquet file with `add` struct column.
    let add_fields = Fields::from(vec![
        Field::new("path", DataType::Utf8, true),
        Field::new(
            "partitionValues",
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", DataType::Utf8, true),
                    ])),
                    false,
                )),
                false,
            ),
            true,
        ),
        Field::new("size", DataType::Int64, true),
        Field::new("modificationTime", DataType::Int64, true),
        Field::new("dataChange", DataType::Boolean, true),
    ]);

    let mut sb = StructBuilder::new(
        add_fields.clone(),
        vec![
            Box::new(StringBuilder::new()),
            Box::new(MapBuilder::new(
                None,
                StringBuilder::new(),
                StringBuilder::new(),
            )),
            Box::new(arrow_array::builder::Int64Builder::new()),
            Box::new(arrow_array::builder::Int64Builder::new()),
            Box::new(arrow_array::builder::BooleanBuilder::new()),
        ],
    );
    for (p, sz) in [("part-a.parquet", s1), ("part-b.parquet", s2)] {
        sb.field_builder::<StringBuilder>(0)
            .unwrap()
            .append_value(p);
        sb.field_builder::<MapBuilder<StringBuilder, StringBuilder>>(1)
            .unwrap()
            .append(true)
            .unwrap();
        sb.field_builder::<arrow_array::builder::Int64Builder>(2)
            .unwrap()
            .append_value(i64::try_from(sz).unwrap());
        sb.field_builder::<arrow_array::builder::Int64Builder>(3)
            .unwrap()
            .append_value(1700000000000_i64);
        sb.field_builder::<arrow_array::builder::BooleanBuilder>(4)
            .unwrap()
            .append_value(true);
        sb.append(true);
    }
    let sidecar_schema = Arc::new(Schema::new(vec![Field::new(
        "add",
        DataType::Struct(add_fields),
        true,
    )]));
    let sidecar_batch = RecordBatch::try_new(sidecar_schema, vec![Arc::new(sb.finish())]).unwrap();
    let sidecar_name = "sidecar-0001.parquet";
    let sidecar_size = write_parquet(&sidecar_dir.join(sidecar_name), &sidecar_batch);

    // Write V2 checkpoint Parquet file with checkpointMetadata, protocol, metaData, sidecar.
    let schema_json = json!({
        "type": "struct",
        "fields": [
            { "name": "id", "type": "long", "nullable": false, "metadata": {} },
            { "name": "val", "type": "string", "nullable": false, "metadata": {} }
        ]
    });

    let cm_fields = Fields::from(vec![Field::new("version", DataType::Int64, false)]);
    let mut cm_sb = StructBuilder::new(
        cm_fields.clone(),
        vec![Box::new(arrow_array::builder::Int64Builder::new())],
    );
    cm_sb
        .field_builder::<arrow_array::builder::Int64Builder>(0)
        .unwrap()
        .append_value(0);
    cm_sb.append(true);

    let sc_fields = Fields::from(vec![
        Field::new("path", DataType::Utf8, false),
        Field::new("sizeInBytes", DataType::Int64, false),
        Field::new("modificationTime", DataType::Int64, false),
    ]);
    let mut sc_sb = StructBuilder::new(
        sc_fields.clone(),
        vec![
            Box::new(StringBuilder::new()),
            Box::new(arrow_array::builder::Int64Builder::new()),
            Box::new(arrow_array::builder::Int64Builder::new()),
        ],
    );
    sc_sb
        .field_builder::<StringBuilder>(0)
        .unwrap()
        .append_value(sidecar_name);
    sc_sb
        .field_builder::<arrow_array::builder::Int64Builder>(1)
        .unwrap()
        .append_value(i64::try_from(sidecar_size).unwrap());
    sc_sb
        .field_builder::<arrow_array::builder::Int64Builder>(2)
        .unwrap()
        .append_value(1700000000000_i64);
    sc_sb.append(true);

    let proto_fields = Fields::from(vec![
        Field::new("minReaderVersion", DataType::Int32, false),
        Field::new("minWriterVersion", DataType::Int32, false),
        Field::new(
            "readerFeatures",
            DataType::List(Arc::new(Field::new("element", DataType::Utf8, true))),
            true,
        ),
        Field::new(
            "writerFeatures",
            DataType::List(Arc::new(Field::new("element", DataType::Utf8, true))),
            true,
        ),
    ]);
    let elem_field = Arc::new(Field::new("element", DataType::Utf8, true));
    let mut proto_sb = StructBuilder::new(
        proto_fields.clone(),
        vec![
            Box::new(arrow_array::builder::Int32Builder::new()),
            Box::new(arrow_array::builder::Int32Builder::new()),
            Box::new(
                arrow_array::builder::ListBuilder::new(StringBuilder::new())
                    .with_field(Arc::clone(&elem_field)),
            ),
            Box::new(
                arrow_array::builder::ListBuilder::new(StringBuilder::new())
                    .with_field(Arc::clone(&elem_field)),
            ),
        ],
    );
    proto_sb
        .field_builder::<arrow_array::builder::Int32Builder>(0)
        .unwrap()
        .append_value(3);
    proto_sb
        .field_builder::<arrow_array::builder::Int32Builder>(1)
        .unwrap()
        .append_value(7);
    let rf_lb = proto_sb
        .field_builder::<arrow_array::builder::ListBuilder<StringBuilder>>(2)
        .unwrap();
    rf_lb.values().append_value("v2Checkpoint");
    rf_lb.append(true);
    let wf_lb = proto_sb
        .field_builder::<arrow_array::builder::ListBuilder<StringBuilder>>(3)
        .unwrap();
    wf_lb.values().append_value("v2Checkpoint");
    wf_lb.append(true);
    proto_sb.append(true);

    let fmt_fields = Fields::from(vec![
        Field::new("provider", DataType::Utf8, false),
        Field::new(
            "options",
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", DataType::Utf8, false),
                    ])),
                    false,
                )),
                false,
            ),
            false,
        ),
    ]);
    let meta_fields = Fields::from(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("format", DataType::Struct(fmt_fields.clone()), false),
        Field::new("schemaString", DataType::Utf8, false),
        Field::new(
            "partitionColumns",
            DataType::List(Arc::new(Field::new("element", DataType::Utf8, true))),
            false,
        ),
        Field::new(
            "configuration",
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", DataType::Utf8, true),
                    ])),
                    false,
                )),
                false,
            ),
            true,
        ),
    ]);
    let mut meta_sb = StructBuilder::new(
        meta_fields.clone(),
        vec![
            Box::new(StringBuilder::new()),
            Box::new(StructBuilder::new(
                fmt_fields,
                vec![
                    Box::new(StringBuilder::new()),
                    Box::new(
                        MapBuilder::new(None, StringBuilder::new(), StringBuilder::new())
                            .with_values_field(Field::new("value", DataType::Utf8, false)),
                    ),
                ],
            )),
            Box::new(StringBuilder::new()),
            Box::new(
                arrow_array::builder::ListBuilder::new(StringBuilder::new())
                    .with_field(Arc::clone(&elem_field)),
            ),
            Box::new(MapBuilder::new(
                None,
                StringBuilder::new(),
                StringBuilder::new(),
            )),
        ],
    );
    meta_sb
        .field_builder::<StringBuilder>(0)
        .unwrap()
        .append_value("11111111-1111-1111-1111-111111111111");
    let fmt_sb = meta_sb.field_builder::<StructBuilder>(1).unwrap();
    fmt_sb
        .field_builder::<StringBuilder>(0)
        .unwrap()
        .append_value("parquet");
    fmt_sb
        .field_builder::<MapBuilder<StringBuilder, StringBuilder>>(1)
        .unwrap()
        .append(true)
        .unwrap();
    fmt_sb.append(true);
    meta_sb
        .field_builder::<StringBuilder>(2)
        .unwrap()
        .append_value(schema_json.to_string());
    meta_sb
        .field_builder::<arrow_array::builder::ListBuilder<StringBuilder>>(3)
        .unwrap()
        .append(true);
    meta_sb
        .field_builder::<MapBuilder<StringBuilder, StringBuilder>>(4)
        .unwrap()
        .append(true)
        .unwrap();
    meta_sb.append(true);

    let cp_schema = Arc::new(Schema::new(vec![
        Field::new("checkpointMetadata", DataType::Struct(cm_fields), true),
        Field::new("sidecar", DataType::Struct(sc_fields), true),
        Field::new("protocol", DataType::Struct(proto_fields), true),
        Field::new("metaData", DataType::Struct(meta_fields), true),
    ]));
    let cp_batch = RecordBatch::try_new(
        cp_schema,
        vec![
            Arc::new(cm_sb.finish()),
            Arc::new(sc_sb.finish()),
            Arc::new(proto_sb.finish()),
            Arc::new(meta_sb.finish()),
        ],
    )
    .unwrap();
    let cp_name = "00000000000000000000.checkpoint.aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.parquet";
    let cp_size = write_parquet(&log_dir.join(cp_name), &cp_batch);

    // Also commit 00000000000000000000.json with protocol & metaData, and _last_checkpoint.
    write_commit(
        &log_dir,
        0,
        &[
            protocol_json(3, 7, Some(&["v2Checkpoint"])),
            metadata_json(&schema_json, json!({})),
        ],
    );
    std::fs::write(
        log_dir.join("_last_checkpoint"),
        json!({
            "version": 0,
            "size": 2,
            "sizeInBytes": cp_size,
            "numOfAddFiles": 2,
            "checkpointSchema": { "type": "struct", "fields": [] }
        })
        .to_string(),
    )
    .unwrap();

    let src = open_source(dir.path().to_str().unwrap()).await.unwrap();
    let meta = src.snapshot_meta().await.unwrap();
    assert_eq!(meta.total_files, 2);
    assert_eq!(meta.total_rows, 3);
}

// 5. Unknown readerFeature fails closed.
#[tokio::test]
async fn test_delta_unknown_reader_feature_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");

    let schema_json = json!({
        "type": "struct",
        "fields": [{ "name": "id", "type": "long", "nullable": false, "metadata": {} }]
    });

    write_commit(
        &log_dir,
        0,
        &[
            protocol_json(3, 7, Some(&["unknownFutureReaderFeature2099"])),
            metadata_json(&schema_json, json!({})),
        ],
    );

    let err = DeltaSource::open(
        format!("delta://{}", dir.path().display()),
        &crate::SourceUri::LocalPath(dir.path().to_path_buf()),
        None,
    )
    .await
    .err()
    .unwrap();

    assert!(
        matches!(err, LakeDiffError::Unsupported(_)),
        "expected Unsupported error, got {err:?}"
    );
}

// 6. Corrupt JSON line in _delta_log/00000000000000000001.json fails closed.
#[tokio::test]
async fn test_delta_corrupt_json_log_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");

    let batch = make_id_val_batch(&[1, 2], &["a", "b"]);
    let size = write_parquet(&dir.path().join("part-0.parquet"), &batch);

    let schema_json = json!({
        "type": "struct",
        "fields": [
            { "name": "id", "type": "long", "nullable": false, "metadata": {} },
            { "name": "val", "type": "string", "nullable": false, "metadata": {} }
        ]
    });

    write_commit(
        &log_dir,
        0,
        &[
            protocol_json(1, 2, None),
            metadata_json(&schema_json, json!({})),
            add_json("part-0.parquet", size, 2, None),
        ],
    );
    std::fs::write(
        log_dir.join("00000000000000000001.json"),
        "{not valid json\n",
    )
    .unwrap();

    let res = open_source(dir.path().to_str().unwrap()).await;
    assert!(
        res.is_err(),
        "expected corrupt JSON commit to fail closed, got Ok"
    );
}

// 7. columnMapping.mode = "id" with renamed/swapped columns reads by field_id, not logical name.
#[tokio::test]
async fn test_delta_column_mapping_id_mode_swapped_and_missing() {
    use std::collections::HashMap;

    let dir = tempfile::tempdir().unwrap();
    let log_dir = dir.path().join("_delta_log");

    let f1 = Field::new("alpha", DataType::Int64, false).with_metadata(HashMap::from([(
        "PARQUET:field_id".to_owned(),
        "1".to_owned(),
    )]));
    let f2 = Field::new("beta", DataType::Utf8, false).with_metadata(HashMap::from([(
        "PARQUET:field_id".to_owned(),
        "2".to_owned(),
    )]));
    let phys_schema = Arc::new(Schema::new(vec![f1, f2]));
    let batch = RecordBatch::try_new(
        phys_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 20])),
            Arc::new(StringArray::from(vec!["x", "y"])),
        ],
    )
    .unwrap();
    let size = write_parquet(&dir.path().join("part-0.parquet"), &batch);

    let schema_json = json!({
        "type": "struct",
        "fields": [
            {
                "name": "beta",
                "type": "long",
                "nullable": false,
                "metadata": {
                    "delta.columnMapping.id": 1,
                    "delta.columnMapping.physicalName": "beta"
                }
            },
            {
                "name": "alpha",
                "type": "string",
                "nullable": false,
                "metadata": {
                    "delta.columnMapping.id": 2,
                    "delta.columnMapping.physicalName": "alpha"
                }
            },
            {
                "name": "gamma",
                "type": "long",
                "nullable": true,
                "metadata": {
                    "delta.columnMapping.id": 3,
                    "delta.columnMapping.physicalName": "gamma"
                }
            }
        ]
    });

    write_commit(
        &log_dir,
        0,
        &[
            protocol_json(2, 5, None),
            metadata_json(&schema_json, json!({ "delta.columnMapping.mode": "id" })),
            add_json("part-0.parquet", size, 2, None),
        ],
    );

    let src = open_source(dir.path().to_str().unwrap()).await.unwrap();
    let mut opts = ScanOptions::with_budget(Arc::new(MemoryBudget::default()));
    opts.projected_columns = Some(vec![
        "beta".to_owned(),
        "alpha".to_owned(),
        "gamma".to_owned(),
    ]);
    let mut rx = src.open_scan(opts).unwrap();
    let scanned = rx.recv().await.unwrap().unwrap();

    assert_eq!(scanned.num_rows(), 2);
    let beta_col = scanned
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(beta_col.values(), &[10, 20]);

    let alpha_col = scanned
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(alpha_col.value(0), "x");
    assert_eq!(alpha_col.value(1), "y");

    let gamma_col = scanned
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(gamma_col.null_count(), 2);
}

// 8. Path traversal (../outside.parquet or /abs/outside.parquet) in add.path is rejected.
#[tokio::test]
async fn test_delta_path_traversal_rejected() {
    for bad_path in ["../outside.parquet", "/abs/outside.parquet"] {
        let dir = tempfile::tempdir().unwrap();
        let log_dir = dir.path().join("_delta_log");

        let schema_json = json!({
            "type": "struct",
            "fields": [
                { "name": "id", "type": "long", "nullable": false, "metadata": {} },
                { "name": "val", "type": "string", "nullable": false, "metadata": {} }
            ]
        });

        write_commit(
            &log_dir,
            0,
            &[
                protocol_json(1, 2, None),
                metadata_json(&schema_json, json!({})),
                add_json(bad_path, 128, 2, None),
            ],
        );

        let err = open_source(dir.path().to_str().unwrap())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, LakeDiffError::InvalidContract(_)),
            "expected InvalidContract for `{bad_path}`, got {err:?}"
        );
    }
}
