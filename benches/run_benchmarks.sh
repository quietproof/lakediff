#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
FIXTURES_DIR="${FIXTURES_DIR:-${TMP_BASE}/lakediff_benches}"
RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}"
SCCACHE_DIR="${SCCACHE_DIR:-/Volumes/Developer Drive/_caches/sccache}"
BIN="${REPO_ROOT}/target/release/lakediff"
RSS_LIMIT_BYTES=$((128 * 1024 * 1024))
RUNS="${BENCH_RUNS:-3}"

mkdir -p "$FIXTURES_DIR"
SCRATCH_DIR="$(mktemp -d "${FIXTURES_DIR}/bench_scratch.XXXXXX")"

cleanup() {
	rm -rf "$SCRATCH_DIR"
}
trap cleanup EXIT

bytes_to_mib() {
	awk -v b="$1" 'BEGIN { printf "%.2f", b / (1024 * 1024) }'
}

# Cross-platform child Peak RSS measurement in bytes (macOS `/usr/bin/time -l`,
# Linux GNU `/usr/bin/time -v`, or Python `resource.getrusage` fallback).
measure_cmd_rss() {
	local _out_var="$1"
	local _stderr_log="$2"
	shift 2

	local _rc=0
	local _measured_rss=""
	if [[ "$(uname -s)" == "Darwin" && -x /usr/bin/time ]]; then
		/usr/bin/time -l "$@" 2>"$_stderr_log" || _rc=$?
		_measured_rss="$(awk '/maximum resident set size/ { print $1 }' "$_stderr_log")"
	elif [[ -x /usr/bin/time ]] && /usr/bin/time -v true >/dev/null 2>&1; then
		/usr/bin/time -v "$@" 2>"$_stderr_log" || _rc=$?
		local _rss_kb
		_rss_kb="$(awk -F: '/Maximum resident set size/ { gsub(/^[ \t]+/, "", $2); print $2 }' "$_stderr_log")"
		if [[ -n "$_rss_kb" && "$_rss_kb" =~ ^[0-9]+$ ]]; then
			_measured_rss=$((_rss_kb * 1024))
		fi
	else
		local _rss_tmp="${_stderr_log}.rss"
		python3 -c '
import resource, subprocess, sys
err_path, rss_path = sys.argv[1], sys.argv[2]
with open(err_path, "wb") as errf:
    p = subprocess.run(sys.argv[3:], stderr=errf)
ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
rss = ru if sys.platform == "darwin" else ru * 1024
with open(rss_path, "w", encoding="utf-8") as rf:
    rf.write(str(rss))
raise SystemExit(p.returncode)
' "$_stderr_log" "$_rss_tmp" "$@" || _rc=$?
		_measured_rss="$(cat "$_rss_tmp" 2>/dev/null || echo 0)"
		rm -f "$_rss_tmp"
	fi

	printf -v "$_out_var" '%s' "${_measured_rss:-0}"
	return "$_rc"
}

extract_hyperfine_ms() {
	local hf_json="$1"
	python3 -c '
import json, sys
res = json.load(open(sys.argv[1], encoding="utf-8"))["results"][0]
wc = res.get("summary", {}).get("time_wall_clock") or res
med = wc["median"] * 1000.0
lo = wc["min"] * 1000.0
hi = wc["max"] * 1000.0
print(f"{med:.2f} ms (range {lo:.2f}..{hi:.2f} ms)")
' "$hf_json"
}

extract_hyperfine_s() {
	local hf_json="$1"
	python3 -c '
import json, sys
res = json.load(open(sys.argv[1], encoding="utf-8"))["results"][0]
wc = res.get("summary", {}).get("time_wall_clock") or res
med = wc["median"]
lo = wc["min"]
hi = wc["max"]
print(f"{med:.3f} s ({lo:.3f}..{hi:.3f} s)")
' "$hf_json"
}

# Usage: measure_lakediff_rss SCALE LEFT RIGHT MANIFEST EXPECTED_SPILL [LABEL [EXTRA_ARGS...]]
measure_lakediff_rss() {
	local scale="$1"
	local left_dir="$2"
	local right_dir="$3"
	local manifest="$4"
	local expected_spill="$5"
	local label="${6:-diff}"
	shift 6 2>/dev/null || shift $#

	local time_log="${SCRATCH_DIR}/time_${scale}_${label}.log"
	local json_out="${SCRATCH_DIR}/report_${scale}_${label}.json"
	local rc=0
	local rss_bytes=0

	measure_cmd_rss rss_bytes "$time_log" \
		"$BIN" diff "$left_dir" "$right_dir" \
		--key id --memory-limit 128MiB --format json "$@" \
		>"$json_out" || rc=$?

	if [[ "$rc" -ne 0 && "$rc" -ne 1 ]]; then
		echo "ERROR: lakediff exited with code $rc at scale $scale" >&2
		cat "$time_log" >&2
		exit 1
	fi

	if [[ -z "$rss_bytes" || ! "$rss_bytes" =~ ^[0-9]+$ || "$rss_bytes" -eq 0 ]]; then
		echo "ERROR: failed to measure Peak RSS for scale $scale" >&2
		cat "$time_log" >&2
		exit 1
	fi

	local rss_mib
	rss_mib="$(bytes_to_mib "$rss_bytes")"

	if ((rss_bytes >= RSS_LIMIT_BYTES)); then
		echo "FAIL: scale ${scale} Peak RSS ${rss_bytes} B (${rss_mib} MiB) >= ${RSS_LIMIT_BYTES} B (128.00 MiB)" >&2
		exit 1
	fi

	python3 -c '
import json, sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
manifest = json.load(open(sys.argv[2], encoding="utf-8"))
expected_spill = sys.argv[3] == "true"
scale = sys.argv[4]

if report.get("spill_triggered") is not expected_spill:
    actual_spill = report.get("spill_triggered")
    raise SystemExit(
        f"ERROR: scale {scale} spill_triggered={actual_spill} "
        f"(expected {expected_spill})"
    )

for r_key, m_key in [
    ("added", "expected_added"),
    ("removed", "expected_removed"),
    ("modified", "expected_modified"),
]:
    if report.get(r_key) != manifest.get(m_key):
        raise SystemExit(
            f"ERROR: scale {scale} {r_key}={report.get(r_key)} != manifest {m_key}={manifest.get(m_key)}"
        )

# Exports must contain exactly one row per changed key (no silent drop or duplication).
changed = sum(manifest[k] for k in ("expected_added", "expected_removed", "expected_modified"))
for r_key in ("dirty_key_count", "exported_diff_rows"):
    got = report.get(r_key)
    if got not in (None, 0) and got != changed:
        raise SystemExit(f"ERROR: scale {scale} {r_key}={got} != changed rows {changed}")
' "$json_out" "$manifest" "$expected_spill" "$scale"

	local l2_flag
	l2_flag="$(python3 -c 'import json, sys; print(str(bool(json.load(open(sys.argv[1], encoding="utf-8"))["l2_spill_triggered"])).lower())' "$json_out")"
	local wall_s
	wall_s="$(awk '/ real / { print $1; exit } /Elapsed \(wall clock\)/ { n = split($NF, t, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + t[i]; print s; exit }' "$time_log")"
	printf '%s|%s|%s|%s\n' "$rss_bytes" "$rss_mib" "$l2_flag" "${wall_s:-?}"
}

write_duckdb_sql() {
	local sql_path="$1"
	local left_glob="$2"
	local right_glob="$3"
	local duck_tmp="$4"
	local mode="$5"

	{
		if [[ "$mode" == "matched" ]]; then
			echo "SET memory_limit='128MB';"
			echo "SET threads=4;"
		fi
		echo "SET temp_directory='${duck_tmp}';"
		cat <<SQL
SELECT
    COUNT(*) FILTER (WHERE l.id IS NULL) AS added,
    COUNT(*) FILTER (WHERE r.id IS NULL) AS removed,
    COUNT(*) FILTER (
        WHERE l.id IS NOT NULL AND r.id IS NOT NULL AND (
            l.tenant_id IS DISTINCT FROM r.tenant_id OR
            l.event_seq IS DISTINCT FROM r.event_seq OR
            l.flag_code IS DISTINCT FROM r.flag_code OR
            l.score IS DISTINCT FROM r.score OR
            l.ratio IS DISTINCT FROM r.ratio OR
            l.amount IS DISTINCT FROM r.amount OR
            l.is_active IS DISTINCT FROM r.is_active OR
            l.created_at IS DISTINCT FROM r.created_at OR
            l.updated_at IS DISTINCT FROM r.updated_at OR
            l.region IS DISTINCT FROM r.region OR
            l.status IS DISTINCT FROM r.status OR
            l.category IS DISTINCT FROM r.category OR
            l.currency IS DISTINCT FROM r.currency OR
            l.payload_tag IS DISTINCT FROM r.payload_tag
        )
    ) AS modified
FROM read_parquet('${left_glob}') AS l
FULL OUTER JOIN read_parquet('${right_glob}') AS r
    ON l.id = r.id;
SQL
	} >"$sql_path"
}

verify_duckdb_counts() {
	local csv_out="$1"
	local manifest="$2"
	local label="$3"

	python3 -c '
import json, sys

raw = open(sys.argv[1], encoding="utf-8").read().strip()
parts = [int(x.strip()) for x in raw.split(",")]
if len(parts) != 3:
    raise SystemExit(f"ERROR: unexpected DuckDB output ({sys.argv[3]}): {raw!r}")
added, removed, modified = parts
manifest = json.load(open(sys.argv[2], encoding="utf-8"))
expected = (manifest["expected_added"], manifest["expected_removed"], manifest["expected_modified"])
if (added, removed, modified) != expected:
    raise SystemExit(
        f"ERROR: DuckDB ({sys.argv[3]}) counts {(added, removed, modified)} != manifest {expected}"
    )
' "$csv_out" "$manifest" "$label"
}

write_pyarrow_script() {
	local py_path="$1"
	cat <<'PY' >"$py_path"
import pathlib
import sys
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

left_dir = pathlib.Path(sys.argv[1])
right_dir = pathlib.Path(sys.argv[2])

left_tbl = pq.read_table(sorted(left_dir.glob("*.parquet")))
right_tbl = pq.read_table(sorted(right_dir.glob("*.parquet")))

joined = left_tbl.join(
    right_tbl,
    keys="id",
    join_type="full outer",
    left_suffix="_l",
    right_suffix="_r",
)

# In PyArrow full outer join, 'id' is coalesced; detect side membership via non-nullable columns.
l_absent = pc.is_null(joined["tenant_id_l"])
r_absent = pc.is_null(joined["tenant_id_r"])
both_present = pc.and_(pc.invert(l_absent), pc.invert(r_absent))

non_key_cols = [name for name in left_tbl.column_names if name != "id"]
diff_mask = pa.array([False] * joined.num_rows, type=pa.bool_())
for col in non_key_cols:
    col_neq = pc.invert(
        pc.call_function(
            "equal",
            [joined[f"{col}_l"], joined[f"{col}_r"]],
        )
    )
    l_null = pc.is_null(joined[f"{col}_l"])
    r_null = pc.is_null(joined[f"{col}_r"])
    one_null = pc.xor(l_null, r_null)
    both_non_null = pc.and_(pc.invert(l_null), pc.invert(r_null))
    col_distinct = pc.or_(one_null, pc.and_(both_non_null, pc.fill_null(col_neq, False)))
    diff_mask = pc.or_(diff_mask, col_distinct)

added = pc.sum(l_absent).as_py() or 0
removed = pc.sum(r_absent).as_py() or 0
modified = pc.sum(pc.and_(both_present, diff_mask)).as_py() or 0
print(f"{added},{removed},{modified}")
PY
}

echo "==> [1/4] Building release binary (sequential sccache build)"
CARGO_BUILD_ARGS=(--release --bin lakediff)
if [[ "${CARGO_NET_OFFLINE:-false}" == "true" ]]; then
	CARGO_BUILD_ARGS+=(--offline)
fi
RUSTC_WRAPPER="$RUSTC_WRAPPER" SCCACHE_DIR="$SCCACHE_DIR" \
	cargo build "${CARGO_BUILD_ARGS[@]}"

if [[ ! -x "$BIN" ]]; then
	echo "ERROR: release binary not found at $BIN" >&2
	exit 1
fi

BIN_BYTES="$(stat -f %z "$BIN" 2>/dev/null || stat -c %s "$BIN")"
BIN_MIB="$(bytes_to_mib "$BIN_BYTES")"
echo "Release binary: ${BIN}"
echo "Binary size: ${BIN_BYTES} bytes (${BIN_MIB} MiB)"

echo ""
echo "==> Cold-start latency (hyperfine)"
HF_VER_JSON="${SCRATCH_DIR}/hf_version.json"
HF_HELP_JSON="${SCRATCH_DIR}/hf_help.json"
hyperfine --warmup 2 --runs 10 --style basic --export-json "$HF_VER_JSON" "\"${BIN}\" --version"
hyperfine --warmup 2 --runs 10 --style basic --export-json "$HF_HELP_JSON" "\"${BIN}\" --help"
echo "Cold-start (--version): $(extract_hyperfine_ms "$HF_VER_JSON")"
echo "Cold-start (--help):    $(extract_hyperfine_ms "$HF_HELP_JSON")"

echo ""
echo "==> [2/4] Ensuring benchmark fixtures in ${FIXTURES_DIR}"
uv run --no-project "$SCRIPT_DIR/generate_fixtures.py" \
	--out-dir "$FIXTURES_DIR" \
	--scales 1m 2.2m 2.45m 2.6m 10m

echo ""
echo "==> [3/4] Threshold-boundary Peak RSS gate (< 128 MiB = ${RSS_LIMIT_BYTES} bytes)"
printf '%-8s %-14s %-12s %-10s %-10s %-8s\n' \
	"Scale" "Peak RSS (B)" "Peak RSS" "Spill" "L2 Spill" "Status"
printf '%-8s %-14s %-12s %-10s %-10s %-8s\n' \
	"-----" "------------" "--------" "-----" "--------" "------"

ALL_SCALES=(1m 2.2m 2.45m 2.6m 10m)
for scale in "${ALL_SCALES[@]}"; do
	scale_dir="${FIXTURES_DIR}/${scale}"
	left_dir="${scale_dir}/left"
	right_dir="${scale_dir}/right"
	manifest="${scale_dir}/manifest.json"
	expected_spill="false"
	if [[ "$scale" == "2.6m" || "$scale" == "10m" ]]; then
		expected_spill="true"
	fi

	result="$(measure_lakediff_rss "$scale" "$left_dir" "$right_dir" "$manifest" "$expected_spill")"
	IFS='|' read -r rss_bytes rss_mib l2_flag _ <<<"$result"
	printf '%-8s %-14s %-12s %-10s %-10s %-8s\n' \
		"$scale" "$rss_bytes" "${rss_mib} MiB" "$expected_spill" "$l2_flag" "PASS"
done

echo ""
echo "==> [3b/4] Export gate: same Peak RSS limit, exact row counts, time vs the plain diff"
printf '%-8s %-12s %-12s %-10s %-10s %-8s\n' "Scale" "Mode" "Peak RSS" "Wall (s)" "x diff" "Status"
# 2.45m is the largest in-memory (no spill) diff: exports there run on top of the full diff state.
for scale in 2.45m 2.6m 10m; do
	scale_dir="${FIXTURES_DIR}/${scale}"
	spill="true"
	[[ "$scale" == "2.45m" ]] && spill="false"
	base="$(measure_lakediff_rss "$scale" "${scale_dir}/left" "${scale_dir}/right" "${scale_dir}/manifest.json" "$spill" diff)"
	IFS='|' read -r _ base_mib _ base_wall <<<"$base"
	printf '%-8s %-12s %-12s %-10s %-10s %-8s\n' "$scale" "diff" "${base_mib} MiB" "$base_wall" "1.0" "PASS"
	for mode in dirty-keys write-diff; do
		out="${SCRATCH_DIR}/export_${scale}_${mode}.parquet"
		rm -f "$out"
		flag="--write-dirty-keys"
		[[ "$mode" == "write-diff" ]] && flag="--write-diff"
		res="$(measure_lakediff_rss "$scale" "${scale_dir}/left" "${scale_dir}/right" "${scale_dir}/manifest.json" "$spill" "$mode" "$flag" "$out")"
		IFS='|' read -r _ mib _ wall <<<"$res"
		ratio="$(awk -v a="$wall" -v b="$base_wall" 'BEGIN { printf "%.1f", a / b }')"
		# Dirty keys hydrate narrow rows: a ratio far above ~3x means hydration regressed to
		# per-chunk full re-decodes (v0.7.1 was 37x at 10m).
		if [[ "$mode" == "dirty-keys" ]] && awk -v r="$ratio" 'BEGIN { exit !(r > 6) }'; then
			echo "FAIL: scale ${scale} dirty-key export took ${ratio}x the plain diff (limit 6x)" >&2
			exit 1
		fi
		printf '%-8s %-12s %-12s %-10s %-10s %-8s\n' "$scale" "$mode" "${mib} MiB" "$wall" "$ratio" "PASS"
	done
done

echo ""
echo "==> [4/4] Competitor benchmarks (1M x 15 and 10M x 15)"

PYARROW_CMD=""
if python3 -c 'import pyarrow' >/dev/null 2>&1; then
	PYARROW_CMD="python3"
elif uv run --offline --no-project --with pyarrow python -c 'import pyarrow' >/dev/null 2>&1; then
	PYARROW_CMD="uv run --offline --no-project --with pyarrow python"
fi
PYARROW_SCRIPT="${SCRATCH_DIR}/pyarrow_diff.py"
if [[ -n "$PYARROW_CMD" ]]; then
	write_pyarrow_script "$PYARROW_SCRIPT"
fi

SUMMARY_ROWS=()
for scale in 1m 10m; do
	echo ""
	echo "--- Scale: ${scale} ---"
	scale_dir="${FIXTURES_DIR}/${scale}"
	left_dir="${scale_dir}/left"
	right_dir="${scale_dir}/right"
	manifest="${scale_dir}/manifest.json"
	left_glob="${left_dir}/*.parquet"
	right_glob="${right_dir}/*.parquet"

	# 1. lakediff (--memory-limit 128MiB)
	hf_ld="${SCRATCH_DIR}/hf_lakediff_${scale}.json"
	hyperfine --ignore-failure=1 --warmup 1 --runs "$RUNS" --style basic --export-json "$hf_ld" \
		"\"${BIN}\" diff \"${left_dir}\" \"${right_dir}\" --key id --memory-limit 128MiB --format json"
	ld_time="$(extract_hyperfine_s "$hf_ld")"
	ld_time_log="${SCRATCH_DIR}/time_bench_ld_${scale}.log"
	ld_rss_b=0
	ld_rss_min_b=0
	for _run in $(seq 1 "$RUNS"); do
		ld_rc=0
		run_rss_b=0
		measure_cmd_rss run_rss_b "$ld_time_log" \
			"$BIN" diff "$left_dir" "$right_dir" --key id --memory-limit 128MiB --format json >/dev/null || ld_rc=$?
		if [[ "$ld_rc" -ne 0 && "$ld_rc" -ne 1 ]]; then
			echo "ERROR: lakediff exited with $ld_rc during ${scale} benchmark" >&2
			exit 1
		fi
		if ((run_rss_b >= RSS_LIMIT_BYTES)); then
			run_rss_mib="$(bytes_to_mib "$run_rss_b")"
			echo "FAIL: lakediff ${scale} run ${_run}/${RUNS} Peak RSS ${run_rss_b} B (${run_rss_mib} MiB) >= ${RSS_LIMIT_BYTES} B" >&2
			exit 1
		fi
		if ((ld_rss_min_b == 0 || run_rss_b < ld_rss_min_b)); then
			ld_rss_min_b="$run_rss_b"
		fi
		if ((run_rss_b > ld_rss_b)); then
			ld_rss_b="$run_rss_b"
		fi
	done
	ld_rss_mib="$(bytes_to_mib "$ld_rss_b")"
	ld_rss_min_mib="$(bytes_to_mib "$ld_rss_min_b")"
	SUMMARY_ROWS+=("${scale}|lakediff (128MiB)|${ld_time}|${ld_rss_mib} MiB (${ld_rss_min_mib}..${ld_rss_mib})|PASS")

	# 2. DuckDB v2.0.1 (matched 128MB / 4 threads)
	duck_tmp_matched="${SCRATCH_DIR}/duck_tmp_matched_${scale}"
	mkdir -p "$duck_tmp_matched"
	sql_matched="${SCRATCH_DIR}/duck_matched_${scale}.sql"
	write_duckdb_sql "$sql_matched" "$left_glob" "$right_glob" "$duck_tmp_matched" "matched"
	duck_matched_csv="${SCRATCH_DIR}/duck_matched_${scale}.csv"
	duck_matched_tlog="${SCRATCH_DIR}/duck_matched_${scale}.time"
	duck_matched_rc=0
	duck_matched_rss_b=0
	measure_cmd_rss duck_matched_rss_b "$duck_matched_tlog" \
		duckdb :memory: -csv -noheader -f "$sql_matched" >"$duck_matched_csv" || duck_matched_rc=$?
	duck_matched_rss_mib="$(bytes_to_mib "${duck_matched_rss_b:-0}")"
	if [[ "$duck_matched_rc" -eq 0 ]]; then
		verify_duckdb_counts "$duck_matched_csv" "$manifest" "matched-${scale}"
		hf_duck_matched="${SCRATCH_DIR}/hf_duck_matched_${scale}.json"
		hyperfine --warmup 1 --runs "$RUNS" --style basic --export-json "$hf_duck_matched" \
			"duckdb :memory: -csv -noheader -f \"${sql_matched}\""
		duck_matched_time="$(extract_hyperfine_s "$hf_duck_matched")"
		SUMMARY_ROWS+=("${scale}|duckdb (128MB, 4T)|${duck_matched_time}|${duck_matched_rss_mib} MiB (${duck_matched_rss_b} B)|PASS")
	else
		echo "DuckDB (128MB, 4T) failed at ${scale} (exit ${duck_matched_rc}):"
		sed -n '1,6p' "$duck_matched_tlog"
		SUMMARY_ROWS+=("${scale}|duckdb (128MB, 4T)|OOM/FAIL (exit ${duck_matched_rc})|${duck_matched_rss_mib} MiB (${duck_matched_rss_b:-0} B)|FAIL")
	fi

	# 3. DuckDB v2.0.1 (default settings)
	duck_tmp_default="${SCRATCH_DIR}/duck_tmp_default_${scale}"
	mkdir -p "$duck_tmp_default"
	sql_default="${SCRATCH_DIR}/duck_default_${scale}.sql"
	write_duckdb_sql "$sql_default" "$left_glob" "$right_glob" "$duck_tmp_default" "default"
	duck_default_csv="${SCRATCH_DIR}/duck_default_${scale}.csv"
	duck_default_tlog="${SCRATCH_DIR}/duck_default_${scale}.time"
	duck_default_rc=0
	duck_default_rss_b=0
	measure_cmd_rss duck_default_rss_b "$duck_default_tlog" \
		duckdb :memory: -csv -noheader -f "$sql_default" >"$duck_default_csv" || duck_default_rc=$?
	duck_default_rss_mib="$(bytes_to_mib "${duck_default_rss_b:-0}")"
	if [[ "$duck_default_rc" -eq 0 ]]; then
		verify_duckdb_counts "$duck_default_csv" "$manifest" "default-${scale}"
		hf_duck_default="${SCRATCH_DIR}/hf_duck_default_${scale}.json"
		hyperfine --warmup 1 --runs "$RUNS" --style basic --export-json "$hf_duck_default" \
			"duckdb :memory: -csv -noheader -f \"${sql_default}\""
		duck_default_time="$(extract_hyperfine_s "$hf_duck_default")"
		SUMMARY_ROWS+=("${scale}|duckdb (default)|${duck_default_time}|${duck_default_rss_mib} MiB (${duck_default_rss_b:-0} B)|PASS")
	else
		echo "DuckDB (default) failed at ${scale} (exit ${duck_default_rc}):"
		sed -n '1,6p' "$duck_default_tlog"
		SUMMARY_ROWS+=("${scale}|duckdb (default)|OOM/FAIL (exit ${duck_default_rc})|${duck_default_rss_mib} MiB (${duck_default_rss_b:-0} B)|FAIL")
	fi

	# 4. Optional KonMam/venn
	if command -v venn >/dev/null 2>&1; then
		venn_tlog="${SCRATCH_DIR}/venn_${scale}.time"
		venn_rc=0
		venn_rss_b=0
		measure_cmd_rss venn_rss_b "$venn_tlog" \
			venn diff "$left_dir" "$right_dir" --key id >/dev/null || venn_rc=$?
		venn_rss_mib="$(bytes_to_mib "${venn_rss_b:-0}")"
		if [[ "$venn_rc" -eq 0 || "$venn_rc" -eq 1 ]]; then
			hf_venn="${SCRATCH_DIR}/hf_venn_${scale}.json"
			hf_venn_rc=0
			if [[ "$venn_rc" -eq 1 ]]; then
				hyperfine --ignore-failure=1 --warmup 1 --runs "$RUNS" --style basic --export-json "$hf_venn" \
					"venn diff \"${left_dir}\" \"${right_dir}\" --key id" || hf_venn_rc=$?
			else
				hyperfine --warmup 1 --runs "$RUNS" --style basic --export-json "$hf_venn" \
					"venn diff \"${left_dir}\" \"${right_dir}\" --key id" || hf_venn_rc=$?
			fi
			if [[ "$hf_venn_rc" -eq 0 ]]; then
				venn_time="$(extract_hyperfine_s "$hf_venn")"
				SUMMARY_ROWS+=("${scale}|venn|${venn_time}|${venn_rss_mib} MiB (${venn_rss_b:-0} B)|PASS")
			else
				echo "venn hyperfine failed at ${scale} (exit ${hf_venn_rc}):"
				SUMMARY_ROWS+=("${scale}|venn|FAIL (hyperfine exit ${hf_venn_rc})|${venn_rss_mib} MiB (${venn_rss_b:-0} B)|FAIL")
			fi
		else
			echo "venn failed at ${scale} (exit ${venn_rc}):"
			sed -n '1,6p' "$venn_tlog"
			SUMMARY_ROWS+=("${scale}|venn|FAIL (exit ${venn_rc})|${venn_rss_mib} MiB (${venn_rss_b:-0} B)|FAIL")
		fi
	else
		echo "SKIP: KonMam/venn ('venn') not found on PATH (${scale})"
		SUMMARY_ROWS+=("${scale}|venn|SKIP (not installed)|-|SKIP")
	fi

	# 5. Optional PyArrow
	if [[ -n "$PYARROW_CMD" ]]; then
		pa_out="${SCRATCH_DIR}/pa_${scale}.csv"
		pa_tlog="${SCRATCH_DIR}/pa_${scale}.time"
		pa_rss_b=0
		# shellcheck disable=SC2086
		measure_cmd_rss pa_rss_b "$pa_tlog" \
			$PYARROW_CMD "$PYARROW_SCRIPT" "$left_dir" "$right_dir" >"$pa_out"
		verify_duckdb_counts "$pa_out" "$manifest" "pyarrow-${scale}"
		pa_rss_mib="$(bytes_to_mib "$pa_rss_b")"
		hf_pa="${SCRATCH_DIR}/hf_pa_${scale}.json"
		hyperfine --warmup 1 --runs "$RUNS" --style basic --export-json "$hf_pa" \
			"${PYARROW_CMD} \"${PYARROW_SCRIPT}\" \"${left_dir}\" \"${right_dir}\""
		pa_time="$(extract_hyperfine_s "$hf_pa")"
		SUMMARY_ROWS+=("${scale}|pyarrow|${pa_time}|${pa_rss_mib} MiB (${pa_rss_b} B)|PASS")
	else
		echo "SKIP: PyArrow not available (${scale})"
		SUMMARY_ROWS+=("${scale}|pyarrow|SKIP (not installed)|-|SKIP")
	fi
done

echo ""
echo "==> Summary"
echo "Binary size: ${BIN_BYTES} bytes (${BIN_MIB} MiB)"
echo "Cold-start (--version): $(extract_hyperfine_ms "$HF_VER_JSON")"
echo "Cold-start (--help):    $(extract_hyperfine_ms "$HF_HELP_JSON")"
echo ""
printf '%-8s %-20s %-26s %-28s %-8s\n' "Scale" "Engine" "Wall Time" "Peak RSS" "Status"
printf '%-8s %-20s %-26s %-28s %-8s\n' "-----" "------" "---------" "--------" "------"
for row in "${SUMMARY_ROWS[@]}"; do
	IFS='|' read -r s eng wt rss st <<<"$row"
	printf '%-8s %-20s %-26s %-28s %-8s\n' "$s" "$eng" "$wt" "$rss" "$st"
done
