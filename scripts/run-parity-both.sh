#!/usr/bin/env bash
# Run BOTH BetterBench parity fixtures and native basalt-bench sequentially,
# then render the side-by-side comparison. Never starts two engines at once.
#
# Required:
#   ENDPOINT       BetterBench OpenAI-compatible endpoint (already running)
#   MODEL          model alias for the BetterBench endpoint
#   NATIVE_BIN     path to basalt-bench binary
#   NATIVE_MODEL   path to .basalt model pack
# Optional:
#   NATIVE_ENGINE  path to basalt engine binary (basalt-bench default if unset)
#   NATIVE_ARGS    extra engine flags for basalt-bench (space-separated, optional)
#   GPU            GPU index for native basalt-bench (default 0)
#   PROVIDER       provider label recorded in BetterBench report (default local)
#   SERVER_META    server-meta.json path for BetterBench gate/report
#   OUT_DIR        output directory (default ./basalt-parity-out)
#   CONFIRM_NATIVE_GPU_FREE=1
#                  required before step 2 starts native basalt-bench: stop the
#                  isolated BetterBench endpoint / verify target GPU is free
#   DRY_RUN=1      print commands without running them
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '2,20p' "$0"
  exit 0
fi

: "${ENDPOINT:?set ENDPOINT (BetterBench endpoint, e.g. http://127.0.0.1:8080/v1)}"
: "${MODEL:?set MODEL (BetterBench model alias)}"
: "${NATIVE_BIN:?set NATIVE_BIN (path to basalt-bench)}"
: "${NATIVE_MODEL:?set NATIVE_MODEL (path to .basalt pack)}"
NATIVE_ENGINE="${NATIVE_ENGINE:-}"
NATIVE_ARGS="${NATIVE_ARGS:-}"
GPU="${GPU:-0}"
PROVIDER="${PROVIDER:-local}"
SERVER_META="${SERVER_META:-}"
OUT_DIR="${OUT_DIR:-./basalt-parity-out}"
DRY_RUN="${DRY_RUN:-0}"
BETTERBENCH="${BETTERBENCH:-$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/betterbench}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ -x "$BETTERBENCH" ]] || BETTERBENCH="betterbench"

mkdir -p "$OUT_DIR"

run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

BB_RESULTS="$OUT_DIR/betterbench-results.json"
BB_MD="$OUT_DIR/betterbench-report.md"
BB_HTML="$OUT_DIR/betterbench-report.html"
NATIVE_JSON="$OUT_DIR/basalt-bench-native.json"
CMP_MD="$OUT_DIR/comparison.md"
CMP_JSON="$OUT_DIR/comparison.json"

bb_args=(
  run --no-update-check
  --endpoint "$ENDPOINT" --model "$MODEL"
  --provider "$PROVIDER"
  --corpus "$REPO_ROOT/config/basalt-bench-corpus"
  --config "$REPO_ROOT/config/bb-basalt-bench-parity.json"
  --out "$BB_RESULTS"
)
if [[ -n "$SERVER_META" ]]; then
  bb_args+=(--server-meta "$SERVER_META")
fi

# 1) BetterBench parity fixtures + 16384 prefill against the existing endpoint.
run "$BETTERBENCH" "${bb_args[@]}"
run "$BETTERBENCH" report --no-update-check --report-detail full \
  --out "$BB_MD" "$BB_RESULTS"
run "$BETTERBENCH" report --no-update-check --report-detail full --html \
  --out "$BB_HTML" "$BB_RESULTS"

# 2) Native basalt-bench after BetterBench finished (fresh own engine).
# The target GPU must be free now: the isolated BetterBench endpoint has to be
# stopped by the operator; this script never stops engines automatically.
if [[ "$DRY_RUN" != "1" && "${CONFIRM_NATIVE_GPU_FREE:-0}" != "1" ]]; then
  echo "run-parity-both.sh: refusing to start native basalt-bench; stop the isolated BetterBench endpoint and ensure the target GPU is free, then re-run with CONFIRM_NATIVE_GPU_FREE=1 (or DRY_RUN=1 to preview)." >&2
  exit 2
fi
native_cmd=("$NATIVE_BIN" --model "$NATIVE_MODEL")
if [[ -n "$NATIVE_ENGINE" ]]; then
  native_cmd+=(--engine "$NATIVE_ENGINE")
fi
native_cmd+=(--gpu "$GPU")
# shellcheck disable=SC2206
if [[ -n "$NATIVE_ARGS" ]]; then
  native_cmd+=($NATIVE_ARGS)
fi
native_cmd+=(-t conv,struct,prose -p 16384 -o json)
if [[ "$DRY_RUN" == "1" ]]; then
  printf '+ '
  printf '%q ' "${native_cmd[@]}"
  printf '> %q\n' "$NATIVE_JSON"
else
  "${native_cmd[@]}" > "$NATIVE_JSON"
fi

# 3) Side-by-side comparison (method differences explicitly labelled).
run "$BETTERBENCH" compare-basalt-bench \
  --betterbench "$BB_RESULTS" --native "$NATIVE_JSON" --out "$CMP_MD"
run "$BETTERBENCH" compare-basalt-bench \
  --betterbench "$BB_RESULTS" --native "$NATIVE_JSON" --json --out "$CMP_JSON"

echo "done: $OUT_DIR"
