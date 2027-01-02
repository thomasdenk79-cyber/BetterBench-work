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
#   PHASE          all (default) | betterbench | native | compare.
#                  Recommended for a local isolated endpoint on the same GPU:
#                  1) PHASE=betterbench ... (endpoint is running)
#                  2) stop the isolated endpoint and verify the GPU is free
#                  3) PHASE=native CONFIRM_NATIVE_GPU_FREE=1 ... (native + compare)
#   CONFIRM_NATIVE_GPU_FREE=1
#                  required before native basalt-bench runs (except DRY_RUN=1):
#                  stop the isolated BetterBench endpoint / verify GPU is free
#   DRY_RUN=1      print commands without running them
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '2,27p' "$0"
  exit 0
fi

PHASE="${PHASE:-all}"
case "$PHASE" in
  all|betterbench|native|compare) ;;
  *) echo "run-parity-both.sh: PHASE must be all|betterbench|native|compare (got '$PHASE')" >&2; exit 2 ;;
esac

need_bb=0; need_native=0; need_compare=0
case "$PHASE" in
  all) need_bb=1; need_native=1; need_compare=1 ;;
  betterbench) need_bb=1 ;;
  native) need_native=1; need_compare=1 ;;
  compare) need_compare=1 ;;
esac

if [[ "$need_bb" == "1" ]]; then
  : "${ENDPOINT:?set ENDPOINT (BetterBench endpoint, e.g. http://127.0.0.1:8080/v1)}"
  : "${MODEL:?set MODEL (BetterBench model alias)}"
fi
if [[ "$need_native" == "1" ]]; then
  : "${NATIVE_BIN:?set NATIVE_BIN (path to basalt-bench)}"
  : "${NATIVE_MODEL:?set NATIVE_MODEL (path to .basalt pack)}"
fi
NATIVE_ENGINE="${NATIVE_ENGINE:-}"
NATIVE_ARGS="${NATIVE_ARGS:-}"
GPU="${GPU:-0}"
PROVIDER="${PROVIDER:-local}"
SERVER_META="${SERVER_META:-}"
OUT_DIR="${OUT_DIR:-./basalt-parity-out}"
DRY_RUN="${DRY_RUN:-0}"
CONFIRM_NATIVE_GPU_FREE="${CONFIRM_NATIVE_GPU_FREE:-0}"
BETTERBENCH="${BETTERBENCH:-$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/betterbench}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ -x "$BETTERBENCH" ]] || BETTERBENCH="betterbench"

if [[ "$need_native" == "1" && "$DRY_RUN" != "1" && "$CONFIRM_NATIVE_GPU_FREE" != "1" ]]; then
  echo "run-parity-both.sh: refusing native basalt-bench; stop the isolated BetterBench endpoint and ensure target GPU $GPU is free, then set CONFIRM_NATIVE_GPU_FREE=1 (use PHASE=betterbench then PHASE=native for a local isolated endpoint)." >&2
  exit 2
fi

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

if [[ "$need_bb" == "1" ]]; then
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
fi

if [[ "$need_native" == "1" ]]; then
  # 2) Native basalt-bench after BetterBench finished and the GPU is free.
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
fi

if [[ "$need_compare" == "1" ]]; then
  if [[ "$DRY_RUN" != "1" ]]; then
    for required in "$BB_RESULTS" "$NATIVE_JSON"; do
      [[ -f "$required" ]] || {
        echo "run-parity-both.sh: missing $required for compare (run PHASE=betterbench and PHASE=native first)" >&2
        exit 2
      }
    done
  fi
  # 3) Side-by-side comparison (method differences explicitly labelled).
  run "$BETTERBENCH" compare-basalt-bench \
    --betterbench "$BB_RESULTS" --native "$NATIVE_JSON" --out "$CMP_MD"
  run "$BETTERBENCH" compare-basalt-bench \
    --betterbench "$BB_RESULTS" --native "$NATIVE_JSON" --json --out "$CMP_JSON"
fi

echo "done: $OUT_DIR (phase=$PHASE)"
