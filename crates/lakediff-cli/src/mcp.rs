use std::io::{self, BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use lakediff_core::{LakeDiffError, Result};
use lakediff_source::{DuckLakeCatalogUri, SourceUri, resolve_snapshot_shorthand};
use serde_json::{Map, Value, json};

const MAX_LINE_BYTES: usize = 1024 * 1024;
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2026-07-28", "2025-11-25", "2025-06-18"];
const LEGACY_DEFAULT_VERSION: &str = "2025-11-25";

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const MCP_UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;

#[derive(Debug, Clone)]
pub(crate) struct McpServerConfig {
    pub(crate) allow_roots: Vec<PathBuf>,
    pub(crate) allow_remote: bool,
    pub(crate) memory_limit: String,
}

#[derive(Debug)]
struct JsonRpcRequest {
    id: Option<Value>,
    method: String,
    params: Value,
}

pub(crate) fn run_stdio(config: &McpServerConfig) -> Result<u8> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = stdin.lock();
    let writer = stdout.lock();
    serve_io(reader, writer, config)?;
    Ok(0)
}

fn serve_io<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    config: &McpServerConfig,
) -> Result<()> {
    let mut line_buf = Vec::with_capacity(4096);
    loop {
        line_buf.clear();
        let bytes_read = reader
            .by_ref()
            .take((MAX_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut line_buf)
            .map_err(|err| LakeDiffError::External(format!("mcp stdin read error: {err}")))?;

        if bytes_read == 0 {
            break;
        }

        if line_buf.len() > MAX_LINE_BYTES {
            if !line_buf.ends_with(b"\n") {
                drain_until_newline(&mut reader)?;
            }
            let resp = jsonrpc_error(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "request line exceeds 1 MiB limit",
                None,
            );
            write_response(&mut writer, &resp)?;
            continue;
        }

        let trimmed = match std::str::from_utf8(&line_buf) {
            Ok(s) => s.trim(),
            Err(_) => {
                let resp = jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    "invalid UTF-8 in JSON-RPC request",
                    None,
                );
                write_response(&mut writer, &resp)?;
                continue;
            }
        };

        if trimmed.is_empty() {
            continue;
        }

        let raw_val: Value = match serde_json::from_str(trimmed) {
            Ok(val) => val,
            Err(err) => {
                let resp = jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    &format!("invalid JSON: {err}"),
                    None,
                );
                write_response(&mut writer, &resp)?;
                continue;
            }
        };

        let req = match parse_jsonrpc_request(raw_val) {
            Ok(req) => req,
            Err(resp) => {
                write_response(&mut writer, &resp)?;
                continue;
            }
        };

        if let Some(resp) = handle_request(req, config) {
            write_response(&mut writer, &resp)?;
        }
    }
    Ok(())
}

fn drain_until_newline<R: BufRead>(reader: &mut R) -> Result<()> {
    let mut discard = Vec::new();
    loop {
        discard.clear();
        let n = reader
            .by_ref()
            .take(65536)
            .read_until(b'\n', &mut discard)
            .map_err(|err| LakeDiffError::External(format!("mcp stdin drain error: {err}")))?;
        if n == 0 || discard.ends_with(b"\n") {
            break;
        }
    }
    Ok(())
}

fn write_response<W: Write>(writer: &mut W, response: &Value) -> Result<()> {
    let serialized = serde_json::to_string(response)
        .map_err(|err| LakeDiffError::External(format!("mcp serialize error: {err}")))?;
    writer
        .write_all(serialized.as_bytes())
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
        .map_err(|err| LakeDiffError::External(format!("mcp stdout write error: {err}")))
}

fn parse_jsonrpc_request(val: Value) -> std::result::Result<JsonRpcRequest, Value> {
    let Some(obj) = val.as_object() else {
        return Err(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "invalid JSON-RPC request: expected JSON object",
            None,
        ));
    };

    let id = obj.get("id").cloned();
    let err_id = id.clone().unwrap_or(Value::Null);

    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(jsonrpc_error(
            err_id,
            JSONRPC_INVALID_REQUEST,
            "jsonrpc must be \"2.0\"",
            None,
        ));
    }

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Err(jsonrpc_error(
            err_id,
            JSONRPC_INVALID_REQUEST,
            "missing or non-string `method`",
            None,
        ));
    };

    let params = obj.get("params").cloned().unwrap_or(Value::Null);
    Ok(JsonRpcRequest {
        id,
        method: method.to_owned(),
        params,
    })
}

fn handle_request(req: JsonRpcRequest, config: &McpServerConfig) -> Option<Value> {
    let id = req.id.clone();

    if let Some(meta_ver) = req
        .params
        .get("_meta")
        .and_then(|m| m.get("io.modelcontextprotocol/protocolVersion"))
    {
        let valid = meta_ver
            .as_str()
            .is_some_and(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(&v));
        if !valid {
            return id.map(|req_id| {
                jsonrpc_error(
                    req_id,
                    MCP_UNSUPPORTED_PROTOCOL_VERSION,
                    "UnsupportedProtocolVersionError",
                    Some(json!({ "supportedVersions": SUPPORTED_PROTOCOL_VERSIONS })),
                )
            });
        }
    }

    match req.method.as_str() {
        "server/discover" => id.map(|req_id| {
            jsonrpc_result(
                req_id,
                json!({
                    "protocolVersions": SUPPORTED_PROTOCOL_VERSIONS,
                    "serverInfo": server_info(),
                    "capabilities": { "tools": {} }
                }),
            )
        }),
        "initialize" => id.map(|req_id| {
            let requested = req
                .params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
                .unwrap_or(LEGACY_DEFAULT_VERSION);
            jsonrpc_result(
                req_id,
                json!({
                    "protocolVersion": requested,
                    "serverInfo": server_info(),
                    "capabilities": { "tools": {} }
                }),
            )
        }),
        "notifications/initialized" | "ping" => id.map(|req_id| jsonrpc_result(req_id, json!({}))),
        "tools/list" => id.map(|req_id| jsonrpc_result(req_id, json!({ "tools": tool_schemas() }))),
        "tools/call" => {
            let req_id = id?;
            let result = handle_tools_call(&req.params, config);
            Some(match result {
                Ok(val) => jsonrpc_result(req_id, val),
                Err((code, msg)) => jsonrpc_error(req_id, code, &msg, None),
            })
        }
        other => {
            eprintln!("mcp: unknown method `{other}`");
            id.map(|req_id| {
                jsonrpc_error(
                    req_id,
                    JSONRPC_METHOD_NOT_FOUND,
                    &format!("method not found: {other}"),
                    None,
                )
            })
        }
    }
}

fn server_info() -> Value {
    json!({
        "name": "lakediff",
        "version": env!("CARGO_PKG_VERSION"),
    })
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str, data: Option<Value>) -> Value {
    let mut err = json!({
        "code": code,
        "message": message,
    });
    if let Some(d) = data {
        err["data"] = d;
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": err,
    })
}

fn tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "name": "lakediff_inspect",
            "description": "Inspect Parquet/DuckLake metadata, statistics trustworthiness, and index coverage (read-only).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "uri": { "type": "string", "description": "Local path, file:// URI, or remote URI (if --allow-remote)." }
                },
                "required": ["uri"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "lakediff_diff",
            "description": "Compare two datasets (Tier 0 metadata diff or Tier 2 primary-key row diff) in read-only agent-brief mode.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "left_uri": { "type": "string" },
                    "right_uri": { "type": "string" },
                    "key": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Primary key column names for Tier 2 row diff."
                    },
                    "meta_only": { "type": "boolean" },
                    "schema_mode": { "type": "string", "enum": ["evolve", "intersect", "strict"] },
                    "sample": { "type": "integer", "minimum": 0 },
                    "float_tol": { "type": "number" },
                    "rel_tol": { "type": "number" },
                    "keyless": {
                        "type": "boolean",
                        "description": "Run keyless multiset diff without primary keys."
                    },
                    "vector_columns": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Vector columns (e.g. col or col:f32le) for embedding diff metrics."
                    },
                    "min_cosine": { "type": "number" },
                    "norm_tol": { "type": "number" }
                },
                "required": ["left_uri", "right_uri"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "lakediff_check",
            "description": "Validate a dataset against a data contract and/or baseline drift profile (read-only).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "uri": { "type": "string" },
                    "contract": { "type": "string" },
                    "baseline": { "type": "string" },
                    "strict": { "type": "boolean" },
                    "vector_columns": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Vector columns (e.g. col or col:f32le) for embedding and stitching drift."
                    }
                },
                "required": ["uri"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "lakediff_suite",
            "description": "Run a multi-table diff and contract suite from a TOML config file (read-only).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "left_dir": { "type": "string" },
                    "right_dir": { "type": "string" },
                    "config": { "type": "string" },
                    "strict": { "type": "boolean" },
                    "fail_fast": { "type": "boolean" }
                },
                "required": ["left_dir", "right_dir", "config"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "lakediff_init",
            "description": "Draft a starter contract/suite suggestion from a dataset without writing to disk (read-only).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "uri": { "type": "string" }
                },
                "required": ["uri"],
                "additionalProperties": false
            }
        }),
    ]
}

fn handle_tools_call(
    params: &Value,
    config: &McpServerConfig,
) -> std::result::Result<Value, (i64, String)> {
    let tool_name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or((JSONRPC_INVALID_PARAMS, "missing tool `name`".to_owned()))?;
    let args = params.get("arguments").unwrap_or(&Value::Null);

    let cli_args = match build_cli_args(tool_name, args, config) {
        Ok(a) => a,
        Err(ToolArgError::InvalidParams(msg)) => return Err((JSONRPC_INVALID_PARAMS, msg)),
        Err(ToolArgError::SecurityRejected(msg)) => return Ok(tool_error_result(&msg)),
    };

    let exe = match std::env::current_exe() {
        Ok(path) => path,
        Err(err) => {
            return Ok(tool_error_result(&format!(
                "failed to resolve current executable: {err}"
            )));
        }
    };

    let output = match Command::new(exe).args(&cli_args).output() {
        Ok(out) => out,
        Err(err) => {
            return Ok(tool_error_result(&format!(
                "failed to spawn lakediff subprocess: {err}"
            )));
        }
    };

    let code = output.status.code().unwrap_or(2);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    if code == 0 || code == 1 {
        let text = if stdout.trim().is_empty() {
            stderr
        } else {
            stdout
        };
        Ok(json!({
            "content": [{ "type": "text", "text": text }],
            "isError": false
        }))
    } else {
        let detail = if stderr.trim().is_empty() {
            stdout
        } else {
            stderr
        };
        Ok(tool_error_result(&format!(
            "lakediff exited with code {code}: {}",
            detail.trim()
        )))
    }
}

fn tool_error_result(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

#[derive(Debug)]
enum ToolArgError {
    InvalidParams(String),
    SecurityRejected(String),
}

fn build_cli_args(
    tool_name: &str,
    args: &Value,
    config: &McpServerConfig,
) -> std::result::Result<Vec<String>, ToolArgError> {
    let empty_map = Map::new();
    let map = if args.is_null() {
        &empty_map
    } else if let Some(obj) = args.as_object() {
        obj
    } else {
        return Err(ToolArgError::InvalidParams(
            "`arguments` must be a JSON object".to_owned(),
        ));
    };

    fn push_csv_arg(
        out: &mut Vec<String>,
        map: &Map<String, Value>,
        field: &str,
        flag: &str,
    ) -> std::result::Result<(), ToolArgError> {
        if let Some(items) = optional_str_array(map, field)? {
            let joined: Vec<&str> = items
                .into_iter()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !joined.is_empty() {
                out.push(flag.to_owned());
                out.push(joined.join(","));
            }
        }
        Ok(())
    }

    match tool_name {
        "lakediff_inspect" => {
            reject_unknown_keys(map, &["uri"])?;
            let uri = require_trimmed_str(map, "uri")?;
            validate_uri_or_path(uri, config).map_err(ToolArgError::SecurityRejected)?;
            Ok(vec![
                "inspect".to_owned(),
                uri.to_owned(),
                "--format".to_owned(),
                "agent-brief".to_owned(),
            ])
        }
        "lakediff_diff" => {
            reject_unknown_keys(
                map,
                &[
                    "left_uri",
                    "right_uri",
                    "key",
                    "meta_only",
                    "schema_mode",
                    "sample",
                    "float_tol",
                    "rel_tol",
                    "keyless",
                    "vector_columns",
                    "min_cosine",
                    "norm_tol",
                ],
            )?;
            let left = require_trimmed_str(map, "left_uri")?;
            let right = require_trimmed_str(map, "right_uri")?;
            validate_uri_or_path(left, config).map_err(ToolArgError::SecurityRejected)?;
            if right.starts_with('@') {
                let expanded = resolve_snapshot_shorthand(left, right)
                    .map_err(|err| ToolArgError::SecurityRejected(err.to_string()))?;
                validate_uri_or_path(&expanded, config).map_err(ToolArgError::SecurityRejected)?;
            } else {
                validate_uri_or_path(right, config).map_err(ToolArgError::SecurityRejected)?;
            }

            let mut out = vec![
                "diff".to_owned(),
                left.to_owned(),
                right.to_owned(),
                "--format".to_owned(),
                "agent-brief".to_owned(),
                "--memory-limit".to_owned(),
                config.memory_limit.clone(),
            ];
            push_csv_arg(&mut out, map, "key", "--key")?;
            if optional_bool(map, "meta_only")? == Some(true) {
                out.push("--meta-only".to_owned());
            }
            if let Some(mode) = optional_trimmed_str(map, "schema_mode")? {
                if !matches!(mode, "evolve" | "intersect" | "strict") {
                    return Err(ToolArgError::InvalidParams(format!(
                        "invalid `schema_mode` `{mode}`: expected one of evolve, intersect, strict"
                    )));
                }
                out.push("--schema-mode".to_owned());
                out.push(mode.to_owned());
            }
            if let Some(sample) = optional_u64(map, "sample")? {
                out.push("--sample".to_owned());
                out.push(sample.to_string());
            }
            if let Some(ft) = optional_f64(map, "float_tol")? {
                out.push("--float-tol".to_owned());
                out.push(ft.to_string());
            }
            if let Some(rt) = optional_f64(map, "rel_tol")? {
                out.push("--rel-tol".to_owned());
                out.push(rt.to_string());
            }
            if optional_bool(map, "keyless")? == Some(true) {
                out.push("--keyless".to_owned());
            }
            push_csv_arg(&mut out, map, "vector_columns", "--vector-col")?;
            if let Some(mc) = optional_f64(map, "min_cosine")? {
                out.push("--min-cosine".to_owned());
                out.push(mc.to_string());
            }
            if let Some(nt) = optional_f64(map, "norm_tol")? {
                out.push("--norm-tol".to_owned());
                out.push(nt.to_string());
            }
            Ok(out)
        }
        "lakediff_check" => {
            reject_unknown_keys(
                map,
                &["uri", "contract", "baseline", "strict", "vector_columns"],
            )?;
            let uri = require_trimmed_str(map, "uri")?;
            validate_uri_or_path(uri, config).map_err(ToolArgError::SecurityRejected)?;
            let mut out = vec![
                "check".to_owned(),
                uri.to_owned(),
                "--format".to_owned(),
                "agent-brief".to_owned(),
                "--memory-limit".to_owned(),
                config.memory_limit.clone(),
            ];
            if let Some(contract) = optional_trimmed_str(map, "contract")? {
                validate_uri_or_path(contract, config).map_err(ToolArgError::SecurityRejected)?;
                out.push("--contract".to_owned());
                out.push(contract.to_owned());
            }
            if let Some(baseline) = optional_trimmed_str(map, "baseline")? {
                validate_uri_or_path(baseline, config).map_err(ToolArgError::SecurityRejected)?;
                out.push("--baseline".to_owned());
                out.push(baseline.to_owned());
            }
            if optional_bool(map, "strict")? == Some(true) {
                out.push("--strict".to_owned());
            }
            push_csv_arg(&mut out, map, "vector_columns", "--vector-col")?;
            Ok(out)
        }
        "lakediff_suite" => {
            reject_unknown_keys(
                map,
                &["left_dir", "right_dir", "config", "strict", "fail_fast"],
            )?;
            let left = require_trimmed_str(map, "left_dir")?;
            let right = require_trimmed_str(map, "right_dir")?;
            let cfg = require_trimmed_str(map, "config")?;
            validate_uri_or_path(left, config).map_err(ToolArgError::SecurityRejected)?;
            validate_uri_or_path(right, config).map_err(ToolArgError::SecurityRejected)?;
            validate_uri_or_path(cfg, config).map_err(ToolArgError::SecurityRejected)?;
            let suite_cfg = lakediff_engine::SuiteConfig::from_file(Path::new(cfg))
                .map_err(|err| ToolArgError::InvalidParams(err.to_string()))?;
            for (resolved, raw_rel) in suite_cfg.resolved_paths(left, right, Path::new(cfg)) {
                if let Some(rel) = raw_rel
                    && rel.components().any(|c| matches!(c, Component::ParentDir))
                {
                    return Err(ToolArgError::SecurityRejected(format!(
                        "suite config path `{}` rejected: `..` traversal is not allowed",
                        rel.display()
                    )));
                }
                validate_uri_or_path(&resolved, config).map_err(ToolArgError::SecurityRejected)?;
            }

            let mut out = vec![
                "suite".to_owned(),
                left.to_owned(),
                right.to_owned(),
                "--config".to_owned(),
                cfg.to_owned(),
                "--format".to_owned(),
                "agent-brief".to_owned(),
                "--memory-limit".to_owned(),
                config.memory_limit.clone(),
            ];
            if optional_bool(map, "strict")? == Some(true) {
                out.push("--strict".to_owned());
            }
            if optional_bool(map, "fail_fast")? == Some(true) {
                out.push("--fail-fast".to_owned());
            }
            Ok(out)
        }
        "lakediff_init" => {
            reject_unknown_keys(map, &["uri"])?;
            let uri = require_trimmed_str(map, "uri")?;
            validate_uri_or_path(uri, config).map_err(ToolArgError::SecurityRejected)?;
            Ok(vec![
                "init".to_owned(),
                uri.to_owned(),
                "--format".to_owned(),
                "agent-brief".to_owned(),
            ])
        }
        other => Err(ToolArgError::InvalidParams(format!(
            "unknown tool `{other}`"
        ))),
    }
}

fn reject_unknown_keys(
    map: &Map<String, Value>,
    allowed: &[&str],
) -> std::result::Result<(), ToolArgError> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ToolArgError::InvalidParams(format!(
                "unknown argument `{key}`"
            )));
        }
    }
    Ok(())
}

fn require_trimmed_str<'a>(
    map: &'a Map<String, Value>,
    field: &str,
) -> std::result::Result<&'a str, ToolArgError> {
    let Some(val) = map.get(field) else {
        return Err(ToolArgError::InvalidParams(format!(
            "missing required string `{field}`"
        )));
    };
    let s = val.as_str().ok_or_else(|| {
        ToolArgError::InvalidParams(format!("argument `{field}` must be a string"))
    })?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ToolArgError::InvalidParams(format!(
            "missing required string `{field}`"
        )));
    }
    Ok(trimmed)
}

fn optional_trimmed_str<'a>(
    map: &'a Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<&'a str>, ToolArgError> {
    let Some(val) = map.get(field) else {
        return Ok(None);
    };
    let s = val.as_str().ok_or_else(|| {
        ToolArgError::InvalidParams(format!("argument `{field}` must be a string"))
    })?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ToolArgError::InvalidParams(format!(
            "argument `{field}` cannot be empty"
        )));
    }
    Ok(Some(trimmed))
}

fn optional_bool(
    map: &Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<bool>, ToolArgError> {
    let Some(val) = map.get(field) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| ToolArgError::InvalidParams(format!("argument `{field}` must be a boolean")))
}

fn optional_u64(
    map: &Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<u64>, ToolArgError> {
    let Some(val) = map.get(field) else {
        return Ok(None);
    };
    val.as_u64().map(Some).ok_or_else(|| {
        ToolArgError::InvalidParams(format!("argument `{field}` must be a non-negative integer"))
    })
}

fn optional_f64(
    map: &Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<f64>, ToolArgError> {
    let Some(val) = map.get(field) else {
        return Ok(None);
    };
    val.as_f64()
        .filter(|f| f.is_finite())
        .map(Some)
        .ok_or_else(|| {
            ToolArgError::InvalidParams(format!("argument `{field}` must be a finite number"))
        })
}

fn optional_str_array<'a>(
    map: &'a Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<Vec<&'a str>>, ToolArgError> {
    let Some(val) = map.get(field) else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| {
        ToolArgError::InvalidParams(format!("argument `{field}` must be an array of strings"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            ToolArgError::InvalidParams(format!("argument `{field}` elements must be strings"))
        })?;
        out.push(s);
    }
    Ok(Some(out))
}

fn validate_uri_or_path(raw: &str, config: &McpServerConfig) -> std::result::Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("URI or path cannot be empty".to_owned());
    }
    if trimmed.starts_with('-') {
        return Err(format!(
            "URI or path `{trimmed}` rejected: leading `-` is forbidden"
        ));
    }
    if trimmed.starts_with('@') {
        return Err(format!(
            "URI or path `{trimmed}` rejected: `@file-list` indirection is not allowed over MCP (each listed file would bypass --allow-root containment)"
        ));
    }

    let parsed = SourceUri::parse(trimmed)
        .map_err(|err| format!("URI or path `{trimmed}` rejected: {err}"))?;

    match parsed {
        SourceUri::S3 { .. }
        | SourceUri::R2 { .. }
        | SourceUri::Gcs { .. }
        | SourceUri::Azure { .. }
        | SourceUri::Http { .. } => {
            if config.allow_remote {
                Ok(())
            } else {
                Err(format!(
                    "remote URI `{trimmed}` rejected: --allow-remote is not enabled"
                ))
            }
        }
        SourceUri::DuckLake { catalog, .. } => match *catalog {
            DuckLakeCatalogUri::Postgres(_) => {
                if config.allow_remote {
                    Ok(())
                } else {
                    Err(format!(
                        "remote DuckLake URI `{trimmed}` rejected: --allow-remote is not enabled"
                    ))
                }
            }
            DuckLakeCatalogUri::LocalFile(path) | DuckLakeCatalogUri::Sqlite(path) => {
                validate_local_path(&path, trimmed, config)
            }
        },
        SourceUri::LocalPath(path) => validate_local_path(&path, trimmed, config),
    }
}

fn validate_local_path(
    path: &Path,
    display_uri: &str,
    config: &McpServerConfig,
) -> std::result::Result<(), String> {
    if path
        .components()
        .any(|comp| matches!(comp, Component::ParentDir))
    {
        return Err(format!(
            "path `{display_uri}` rejected: `..` traversal is forbidden"
        ));
    }

    let target_path: std::borrow::Cow<'_, Path> = if std::fs::canonicalize(path).is_ok() {
        std::borrow::Cow::Borrowed(path)
    } else if let Some(file_name) = path.file_name().and_then(|n| n.to_str())
        && let Some((base_name, _)) = file_name.rsplit_once('@')
        && !base_name.is_empty()
    {
        let stripped = match path.parent() {
            Some(parent) => parent.join(base_name),
            None => PathBuf::from(base_name),
        };
        std::borrow::Cow::Owned(stripped)
    } else {
        std::borrow::Cow::Borrowed(path)
    };

    let canonical_target = canonicalize_nearest_ancestor(&target_path)
        .map_err(|err| format!("path `{display_uri}` cannot be resolved: {err}"))?;

    for root in &config.allow_roots {
        let Ok(canonical_root) = std::fs::canonicalize(root) else {
            continue;
        };
        if canonical_target.starts_with(&canonical_root) {
            return Ok(());
        }
    }

    Err(format!(
        "path `{display_uri}` rejected: outside configured --allow-root"
    ))
}

fn canonicalize_nearest_ancestor(path: &Path) -> io::Result<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Ok(canon);
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut missing_suffix = Vec::new();
    let mut cursor = abs.as_path();
    loop {
        if let Ok(canon) = std::fs::canonicalize(cursor) {
            let mut out = canon;
            for part in missing_suffix.into_iter().rev() {
                out.push(part);
            }
            return Ok(out);
        }
        let Some(name) = cursor.file_name() else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no existing ancestor for {}", path.display()),
            ));
        };
        missing_suffix.push(name.to_os_string());
        cursor = cursor.parent().unwrap_or_else(|| Path::new("/"));
    }
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use std::io::Cursor;

    use super::*;

    /// Mirrors `lakediff mcp` without `--allow-root`: confined to the current directory.
    fn default_config() -> McpServerConfig {
        McpServerConfig {
            allow_roots: vec![std::env::current_dir().unwrap()],
            allow_remote: false,
            memory_limit: "256MiB".to_owned(),
        }
    }

    #[test]
    fn containment_is_never_off() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.parquet");
        std::fs::write(&file, b"x").unwrap();
        let none = McpServerConfig {
            allow_roots: Vec::new(),
            ..default_config()
        };
        assert!(validate_local_path(&file, &file.display().to_string(), &none).is_err());
        let rooted = McpServerConfig {
            allow_roots: vec![dir.path().to_path_buf()],
            ..default_config()
        };
        validate_local_path(&file, &file.display().to_string(), &rooted).unwrap();
    }

    fn send_one(req_line: &str, config: &McpServerConfig) -> Value {
        let input = Cursor::new(format!("{req_line}\n").into_bytes());
        let mut out = Vec::new();
        serve_io(input, &mut out, config).unwrap();
        let text = String::from_utf8(out).unwrap();
        serde_json::from_str(text.trim()).unwrap()
    }

    #[test]
    fn server_discover_advertises_dual_era_versions_without_2025_03_26() {
        let resp = send_one(
            r#"{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{}}"#,
            &default_config(),
        );
        let versions = resp["result"]["protocolVersions"].as_array().unwrap();
        let strs: Vec<&str> = versions.iter().filter_map(Value::as_str).collect();
        assert_eq!(strs, vec!["2026-07-28", "2025-11-25", "2025-06-18"]);
        assert!(!strs.contains(&"2025-03-26"));
        assert!(resp["result"]["capabilities"]["tools"].is_object());
    }

    #[test]
    fn meta_protocol_version_unsupported_returns_minus_32022() {
        let resp = send_one(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2025-03-26"}}}"#,
            &default_config(),
        );
        assert_eq!(resp["error"]["code"], -32022);
        assert_eq!(resp["error"]["message"], "UnsupportedProtocolVersionError");
        let supported = resp["error"]["data"]["supportedVersions"]
            .as_array()
            .unwrap();
        assert_eq!(supported.len(), 3);
    }

    #[test]
    fn legacy_initialize_negotiates_supported_version() {
        let resp = send_one(
            r#"{"jsonrpc":"2.0","id":3,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
            &default_config(),
        );
        assert_eq!(resp["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(resp["result"]["serverInfo"]["name"], "lakediff");
    }

    #[test]
    fn tools_list_is_strictly_read_only() {
        let resp = send_one(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/list","params":{}}"#,
            &default_config(),
        );
        let tools = resp["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "lakediff_inspect",
                "lakediff_diff",
                "lakediff_check",
                "lakediff_suite",
                "lakediff_init"
            ]
        );
        let serialized = serde_json::to_string(&tools).unwrap();
        assert!(!serialized.contains("write_diff"));
        assert!(!serialized.contains("write_triage_pack"));
        assert!(!serialized.contains("triage_pack"));
        assert!(!serialized.contains("save_profile"));
        assert!(!serialized.contains("snapshot"));
        assert!(!serialized.contains("\"output\""));

        let diff_props = &tools[1]["inputSchema"]["properties"];
        assert!(diff_props.get("keyless").is_some());
        assert!(diff_props.get("vector_columns").is_some());
        assert!(diff_props.get("min_cosine").is_some());
        assert!(diff_props.get("norm_tol").is_some());

        let check_props = &tools[2]["inputSchema"]["properties"];
        assert!(check_props.get("vector_columns").is_some());
    }

    #[test]
    fn build_cli_args_supports_v05_read_only_flags() {
        let cfg = default_config();
        let diff_args = build_cli_args(
            "lakediff_diff",
            &json!({
                "left_uri": "a.parquet",
                "right_uri": "b.parquet",
                "keyless": true,
                "vector_columns": ["emb:f32le", "vec2"],
                "min_cosine": 0.9,
                "norm_tol": 0.05
            }),
            &cfg,
        )
        .unwrap();
        assert!(diff_args.contains(&"--keyless".to_owned()));
        assert!(
            diff_args
                .windows(2)
                .any(|w| w == ["--vector-col", "emb:f32le,vec2"])
        );
        assert!(diff_args.windows(2).any(|w| w == ["--min-cosine", "0.9"]));
        assert!(diff_args.windows(2).any(|w| w == ["--norm-tol", "0.05"]));
        assert!(!diff_args.iter().any(|a| a.contains("triage")));

        let check_args = build_cli_args(
            "lakediff_check",
            &json!({
                "uri": "a.parquet",
                "vector_columns": ["emb:f16le"]
            }),
            &cfg,
        )
        .unwrap();
        assert!(
            check_args
                .windows(2)
                .any(|w| w == ["--vector-col", "emb:f16le"])
        );
    }

    #[test]
    fn allow_root_and_traversal_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let inside = dir.path().join("data.parquet");
        std::fs::write(&inside, b"test").unwrap();

        let outside_dir = tempfile::tempdir().unwrap();
        let outside = outside_dir.path().join("secret.parquet");
        std::fs::write(&outside, b"secret").unwrap();

        let cfg = McpServerConfig {
            allow_roots: vec![dir.path().to_path_buf()],
            allow_remote: false,
            memory_limit: "256MiB".to_owned(),
        };

        assert!(validate_uri_or_path(inside.to_str().unwrap(), &cfg).is_ok());
        assert!(validate_uri_or_path(outside.to_str().unwrap(), &cfg).is_err());
        assert!(validate_uri_or_path("../escape.parquet", &cfg).is_err());
    }

    #[test]
    fn remote_uri_rejected_unless_allow_remote() {
        let mut cfg = default_config();
        assert!(validate_uri_or_path("s3://bucket/table.parquet", &cfg).is_err());
        assert!(validate_uri_or_path("https://example.com/a.parquet", &cfg).is_err());
        assert!(validate_uri_or_path("r2://bucket/a.parquet", &cfg).is_err());

        cfg.allow_remote = true;
        assert!(validate_uri_or_path("s3://bucket/table.parquet", &cfg).is_ok());
    }

    #[test]
    fn oversized_line_over_1_mib_is_rejected() {
        let big = "a".repeat(MAX_LINE_BYTES + 128);
        let input_str = format!(
            "{big}\n{{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\",\"params\":{{}}}}\n"
        );
        let input = Cursor::new(input_str.into_bytes());
        let mut out = Vec::new();
        serve_io(input, &mut out, &default_config()).unwrap();

        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let err_resp: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(err_resp["error"]["code"], JSONRPC_INVALID_REQUEST);
        let ping_resp: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(ping_resp["id"], 9);
        assert_eq!(ping_resp["result"], json!({}));
    }

    #[test]
    fn h4_leading_whitespace_remote_uri_rejected_and_trimmed_in_cli_args() {
        let mut cfg = default_config();
        assert!(validate_uri_or_path(" s3://b/k", &cfg).is_err());
        assert!(validate_uri_or_path(" https://169.254.169.254/latest/meta-data/", &cfg).is_err());

        cfg.allow_remote = true;
        let args =
            build_cli_args("lakediff_inspect", &json!({ "uri": "  s3://b/k  " }), &cfg).unwrap();
        assert_eq!(args[1], "s3://b/k");
    }

    #[test]
    fn l2_ducklake_sqlite_and_postgres_uri_validation() {
        let allowed_dir = tempfile::tempdir().unwrap();
        let outside_dir = tempfile::tempdir().unwrap();

        let inside_cat = format!(
            "ducklake:sqlite:{}/cat.sqlite@2#orders",
            allowed_dir.path().display()
        );
        let outside_cat = format!(
            "ducklake:sqlite:{}/cat.sqlite@2#orders",
            outside_dir.path().display()
        );
        let traversal_cat = format!(
            "ducklake:sqlite:{}/../outside/cat.sqlite@2#orders",
            allowed_dir.path().display()
        );

        let mut cfg = McpServerConfig {
            allow_roots: vec![allowed_dir.path().to_path_buf()],
            allow_remote: false,
            memory_limit: "256MiB".to_owned(),
        };

        assert!(validate_uri_or_path(&inside_cat, &cfg).is_ok());
        assert!(validate_uri_or_path(&outside_cat, &cfg).is_err());
        assert!(validate_uri_or_path(&traversal_cat, &cfg).is_err());
        assert!(validate_uri_or_path("ducklake:postgres://user:pw@db.example/prod", &cfg).is_err());

        cfg.allow_remote = true;
        assert!(validate_uri_or_path("ducklake:postgres://user:pw@db.example/prod", &cfg).is_ok());
    }

    #[test]
    fn l3_flag_injection_through_positionals_rejected() {
        let cfg = default_config();
        assert!(validate_uri_or_path("--against=x.snap", &cfg).is_err());
        assert!(validate_uri_or_path("  --against=x.snap", &cfg).is_err());
        assert!(
            build_cli_args(
                "lakediff_diff",
                &json!({ "left_uri": "--against=x.snap", "right_uri": "b.parquet" }),
                &cfg
            )
            .is_err()
        );
    }

    #[test]
    fn l4_mistyped_and_unknown_arguments_return_invalid_params() {
        let cfg = default_config();

        let resp_bad_key = send_one(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"lakediff_diff","arguments":{"left_uri":"a.parquet","right_uri":"b.parquet","key":"id"}}}"#,
            &cfg,
        );
        assert_eq!(resp_bad_key["error"]["code"], JSONRPC_INVALID_PARAMS);

        let resp_unknown = send_one(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"lakediff_inspect","arguments":{"uri":"a.parquet","extra":123}}}"#,
            &cfg,
        );
        assert_eq!(resp_unknown["error"]["code"], JSONRPC_INVALID_PARAMS);

        let resp_bad_bool = send_one(
            r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"lakediff_diff","arguments":{"left_uri":"a.parquet","right_uri":"b.parquet","keyless":"true"}}}"#,
            &cfg,
        );
        assert_eq!(resp_bad_bool["error"]["code"], JSONRPC_INVALID_PARAMS);

        let resp_non_obj = send_one(
            r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"lakediff_inspect","arguments":["a.parquet"]}}"#,
            &cfg,
        );
        assert_eq!(resp_non_obj["error"]["code"], JSONRPC_INVALID_PARAMS);
    }

    #[test]
    fn l5_invalid_jsonrpc_shapes_return_minus_32600_not_32700() {
        let cfg = default_config();

        let resp_array = send_one("[]", &cfg);
        assert_eq!(resp_array["error"]["code"], JSONRPC_INVALID_REQUEST);

        let resp_missing_method = send_one(r#"{"jsonrpc":"2.0","id":14}"#, &cfg);
        assert_eq!(
            resp_missing_method["error"]["code"],
            JSONRPC_INVALID_REQUEST
        );
        assert_eq!(resp_missing_method["id"], 14);

        let resp_parse_err = send_one("{not valid json", &cfg);
        assert_eq!(resp_parse_err["error"]["code"], JSONRPC_PARSE_ERROR);
    }

    #[test]
    fn suite_rejects_parent_dir_and_outside_allow_root_paths() {
        let dir = tempfile::tempdir().unwrap();
        let allowed = dir.path().join("allowed");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(allowed.join("left")).unwrap();
        std::fs::create_dir_all(allowed.join("right")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let cfg = McpServerConfig {
            allow_roots: vec![allowed.clone()],
            allow_remote: false,
            memory_limit: "128MiB".to_owned(),
        };

        let suite_path = allowed.join("suite_escape.toml");
        std::fs::write(
            &suite_path,
            "[[tables]]\nname = \"t\"\npath = \"../../outside/secret.parquet\"\nkey = [\"id\"]\n",
        )
        .unwrap();
        let req_escape = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "lakediff_suite",
                "arguments": {
                    "left_dir": allowed.join("left").to_string_lossy(),
                    "right_dir": allowed.join("right").to_string_lossy(),
                    "config": suite_path.to_string_lossy(),
                }
            }
        });
        let resp = send_one(&req_escape.to_string(), &cfg);
        assert_eq!(resp["result"]["isError"], true);
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("rejected"), "expected rejection, got: {text}");

        let contract_suite = allowed.join("suite_contract_escape.toml");
        std::fs::write(
            &contract_suite,
            "[[tables]]\nname = \"t\"\npath = \"ok.parquet\"\nkey = [\"id\"]\ncontract = \"../outside/c.toml\"\n",
        )
        .unwrap();
        let req_contract = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "lakediff_suite",
                "arguments": {
                    "left_dir": allowed.join("left").to_string_lossy(),
                    "right_dir": allowed.join("right").to_string_lossy(),
                    "config": contract_suite.to_string_lossy(),
                }
            }
        });
        let resp_c = send_one(&req_contract.to_string(), &cfg);
        assert_eq!(resp_c["result"]["isError"], true);
    }

    #[test]
    fn suite_asymmetric_left_right_paths_allowed_and_escape_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let allowed = dir.path().join("allowed");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(allowed.join("left")).unwrap();
        std::fs::create_dir_all(allowed.join("right")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let cfg = McpServerConfig {
            allow_roots: vec![allowed.clone()],
            allow_remote: false,
            memory_limit: "128MiB".to_owned(),
        };

        let ok_suite = allowed.join("suite_asym_ok.toml");
        std::fs::write(
            &ok_suite,
            "[[tables]]\nname = \"t\"\nleft_path = \"v1.parquet\"\nright_path = \"v2.parquet\"\nkey = [\"id\"]\n",
        )
        .unwrap();
        let args = serde_json::json!({
            "left_dir": allowed.join("left").to_string_lossy(),
            "right_dir": allowed.join("right").to_string_lossy(),
            "config": ok_suite.to_string_lossy(),
        });
        assert!(build_cli_args("lakediff_suite", &args, &cfg).is_ok());

        for (idx, body) in [
            "[[tables]]\nname = \"t\"\nleft_path = \"../../outside/a.parquet\"\nright_path = \"v2.parquet\"\nkey = [\"id\"]\n",
            "[[tables]]\nname = \"t\"\nleft_path = \"v1.parquet\"\nright_path = \"../../outside/b.parquet\"\nkey = [\"id\"]\n",
        ]
        .iter()
        .enumerate()
        {
            let suite_path = allowed.join(format!("suite_asym_escape_{idx}.toml"));
            std::fs::write(&suite_path, body).unwrap();
            let req = serde_json::json!({
                "jsonrpc": "2.0",
                "id": 30 + idx,
                "method": "tools/call",
                "params": {
                    "name": "lakediff_suite",
                    "arguments": {
                        "left_dir": allowed.join("left").to_string_lossy(),
                        "right_dir": allowed.join("right").to_string_lossy(),
                        "config": suite_path.to_string_lossy(),
                    }
                }
            });
            let resp = send_one(&req.to_string(), &cfg);
            assert_eq!(resp["result"]["isError"], true);
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("rejected"), "expected rejection, got: {text}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn at_version_symlink_escape_rejected_in_diff_and_suite() {
        let dir = tempfile::tempdir().unwrap();
        let allowed = dir.path().join("allowed");
        let outside = dir.path().join("outside");
        let outside_tbl = outside.join("tbl");
        std::fs::create_dir_all(allowed.join("left")).unwrap();
        std::fs::create_dir_all(allowed.join("right")).unwrap();
        std::fs::create_dir_all(&outside_tbl).unwrap();

        let evil_diff = allowed.join("evil");
        std::os::unix::fs::symlink(&outside_tbl, &evil_diff).unwrap();
        let evil_suite = allowed.join("left").join("evil");
        std::os::unix::fs::symlink(&outside_tbl, &evil_suite).unwrap();

        // Literal file containing `@` inside allowed root should still resolve and be allowed.
        let literal_at = allowed.join("literal@0.parquet");
        std::fs::write(&literal_at, b"PAR1").unwrap();

        let cfg = McpServerConfig {
            allow_roots: vec![allowed.clone()],
            allow_remote: false,
            memory_limit: "128MiB".to_owned(),
        };

        assert!(validate_uri_or_path(&literal_at.to_string_lossy(), &cfg).is_ok());

        let diff_req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 40,
            "method": "tools/call",
            "params": {
                "name": "lakediff_diff",
                "arguments": {
                    "left_uri": format!("{}@0", evil_diff.to_string_lossy()),
                    "right_uri": allowed.join("right").to_string_lossy(),
                }
            }
        });
        let diff_resp = send_one(&diff_req.to_string(), &cfg);
        assert_eq!(diff_resp["result"]["isError"], true);
        let diff_text = diff_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            diff_text.contains("rejected"),
            "expected diff symlink@0 rejection, got: {diff_text}"
        );

        let suite_path = allowed.join("suite_symlink_at.toml");
        std::fs::write(
            &suite_path,
            "[[tables]]\nname = \"t\"\nleft_path = \"evil@0\"\nright_path = \"v2.parquet\"\nkey = [\"id\"]\n",
        )
        .unwrap();
        let suite_req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 41,
            "method": "tools/call",
            "params": {
                "name": "lakediff_suite",
                "arguments": {
                    "left_dir": allowed.join("left").to_string_lossy(),
                    "right_dir": allowed.join("right").to_string_lossy(),
                    "config": suite_path.to_string_lossy(),
                }
            }
        });
        let suite_resp = send_one(&suite_req.to_string(), &cfg);
        assert_eq!(suite_resp["result"]["isError"], true);
        let suite_text = suite_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            suite_text.contains("rejected"),
            "expected suite symlink@0 rejection, got: {suite_text}"
        );
    }
}
