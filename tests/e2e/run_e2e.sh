#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

TIER="all"
DRY_RUN=0
FILTER=""

usage() {
	cat <<'EOF'
Usage: tests/e2e/run_e2e.sh [OPTIONS]

Opaque-box E2E test runner for lakediff (Milestone 2).

Options:
  --tier <1|2|3|4|5|all>   Test tier to run (default: all)
  --dry-run, --self-test Run linters, type checks, fixture builders, and DuckDB
                         SQL oracles without requiring or invoking lakediff
  --filter <substring>   Only run tests whose ID or description contains substring
  -h, --help             Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	--tier)
		if [[ $# -lt 2 ]]; then
			echo "error: --tier requires an argument (1|2|3|4|5|all)" >&2
			exit 2
		fi
		TIER="$2"
		shift 2
		;;
	--dry-run | --self-test)
		DRY_RUN=1
		shift
		;;
	--filter)
		if [[ $# -lt 2 ]]; then
			echo "error: --filter requires a substring argument" >&2
			exit 2
		fi
		FILTER="$2"
		shift 2
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		echo "error: unknown option: $1" >&2
		usage >&2
		exit 2
		;;
	esac
done

case "$TIER" in
1 | 2 | 3 | 4 | 5 | all) ;;
*)
	echo "error: invalid --tier '$TIER' (expected 1, 2, 3, 4, or all)" >&2
	exit 2
	;;
esac

resolve_lakediff_bin() {
	if [[ -n "${LAKEDIFF_BIN:-}" ]]; then
		if [[ ! -f "$LAKEDIFF_BIN" || ! -x "$LAKEDIFF_BIN" ]]; then
			echo "error: LAKEDIFF_BIN is set to '$LAKEDIFF_BIN', which does not exist or is not executable" >&2
			return 2
		fi
		printf '%s\n' "$LAKEDIFF_BIN"
		return 0
	fi

	local release_bin="${REPO_ROOT}/target/release/lakediff"
	local debug_bin="${REPO_ROOT}/target/debug/lakediff"

	if [[ -x "$release_bin" ]]; then
		printf '%s\n' "$release_bin"
		return 0
	fi
	if [[ -x "$debug_bin" ]]; then
		printf '%s\n' "$debug_bin"
		return 0
	fi
	return 1
}

if [[ "$DRY_RUN" -eq 1 ]]; then
	if [[ -n "${LAKEDIFF_BIN:-}" ]] && [[ ! -f "$LAKEDIFF_BIN" || ! -x "$LAKEDIFF_BIN" ]]; then
		echo "error: LAKEDIFF_BIN is set to '$LAKEDIFF_BIN', which does not exist or is not executable" >&2
		exit 2
	fi

	echo "==> [dry-run] shellcheck"
	shellcheck "$SCRIPT_DIR/run_e2e.sh"

	echo "==> [dry-run] shfmt -d"
	shfmt -d "$SCRIPT_DIR/run_e2e.sh"

	echo "==> [dry-run] uvx ruff check"
	uvx ruff check "$SCRIPT_DIR"

	echo "==> [dry-run] uvx ruff format --check"
	uvx ruff format --check "$SCRIPT_DIR"

	echo "==> [dry-run] ty check"
	site_pkg="$(uv run --no-project --with pyarrow --with duckdb python -c 'import duckdb, pathlib; print(pathlib.Path(duckdb.__file__).resolve().parents[1])')"
	uv run --no-project --with pyarrow --with duckdb --with ty ty check --extra-search-path "$site_pkg" --extra-search-path "$SCRIPT_DIR" "$SCRIPT_DIR"

	echo "==> [dry-run] harness self-test"
	uv run --no-project --with pyarrow --with duckdb python "$SCRIPT_DIR/e2e_harness.py" --self-test

	echo "==> [dry-run] suite fixture & oracle verification (tier=${TIER})"
	cmd=(uv run --no-project --with pyarrow --with duckdb python "$SCRIPT_DIR/e2e_harness.py" --tier "$TIER" --dry-run)
	if [[ -n "$FILTER" ]]; then
		cmd+=(--filter "$FILTER")
	fi
	"${cmd[@]}"
	exit 0
fi

RESOLVED_BIN=""
if ! RESOLVED_BIN="$(resolve_lakediff_bin)"; then
	if [[ -n "${LAKEDIFF_BIN:-}" ]]; then
		exit 2
	fi
	echo "error: could not locate executable lakediff binary." >&2
	echo "checked: \$LAKEDIFF_BIN, ${REPO_ROOT}/target/release/lakediff, ${REPO_ROOT}/target/debug/lakediff" >&2
	exit 2
fi

export LAKEDIFF_BIN="$RESOLVED_BIN"
echo "==> Using lakediff binary: $LAKEDIFF_BIN"

cmd=(uv run --no-project --with pyarrow --with duckdb python "$SCRIPT_DIR/e2e_harness.py" --tier "$TIER")
if [[ -n "$FILTER" ]]; then
	cmd+=(--filter "$FILTER")
fi
"${cmd[@]}"
