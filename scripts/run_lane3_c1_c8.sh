#!/usr/bin/env bash
# Lane 3 #66 harness: c1..c8 decode/parallel matrix (raw/conv/structured/prose,
# stages 1k/4k/8k) + agent-mix growing-session trajectory (#71, 200k + compact,
# CX=8 engine) with mandatory #72 HW metadata before/after every run.
#
# No endpoint is contacted and no GPU load is generated under --dry-run.
# Trap-restore hook: override restore_state() for an isolated engine window;
# never stop/restart Prod engines on :8080/:8081/:8088 without owner approval.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$ROOT/config/lane3-c1c8.json"
CLI="${BETTERBENCH_CLI:-betterbench}"
OUT="${OUT:-$ROOT/docs/evidence/lane3-20270102}"
ENDPOINT="${ENDPOINT:-}"
MODEL="${MODEL:-}"
SERVER_META="${SERVER_META:-}"
BINARY="${BINARY:-}"
PACK="${PACK:-}"
GPU="${GPU:-0}"
REPS="${REPS:-3}"
DRY_RUN=0
CATEGORIES=(prose conv struct raw)

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}"; }
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --endpoint=*) ENDPOINT="${arg#*=}" ;;
    --model=*) MODEL="${arg#*=}" ;;
    --server-meta=*) SERVER_META="${arg#*=}" ;;
    --binary=*) BINARY="${arg#*=}" ;;
    --pack=*) PACK="${arg#*=}" ;;
    --gpu=*) GPU="${arg#*=}" ;;
    --reps=*) REPS="${arg#*=}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

restore_state() {
  # No-op by default: Prod engines must never be stopped/restarted implicitly.
  :
}
trap restore_state EXIT INT TERM

run_cmd() {
  if ((DRY_RUN)); then
    printf '[DRY-RUN]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

validate() {
  python3 - "$CONFIG" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
assert cfg["contract"] == "lane3-c1c8/1"
assert cfg["engine_required"]["max_running"] == 8
assert cfg["concurrency_levels"] == list(range(1, 9))
assert set(cfg["categories"]) == {"prose", "conv", "struct", "raw"}
assert cfg["stages"] == [1000, 4000, 8000]
print(f"[CONFIG OK] {cfg['contract']}: c1..c8 x {cfg['categories']} x {cfg['stages']}")
PY
}

mkdir -p "$OUT"
validate

hw_args_for() {
  local arr=(--gpu "$GPU" --max-running 8 --kv-pool auto --out "$1")
  ((DRY_RUN)) && arr+=(--dry-run)
  [[ -n "$ENDPOINT" ]] && arr+=(--endpoint "$ENDPOINT")
  [[ -n "$MODEL" ]] && arr+=(--model "$MODEL")
  [[ -n "$BINARY" ]] && arr+=(--binary "$BINARY")
  [[ -n "$PACK" ]] && arr+=(--pack "$PACK")
  [[ -n "$SERVER_META" ]] && arr+=(--server-meta "$SERVER_META")
  printf '%s\0' "${arr[@]}"
}
mapfile -d '' -t hw_args < <(hw_args_for "$OUT/hw-metadata-before.json")
run_cmd python3 "$ROOT/scripts/hw_metadata.py" "${hw_args[@]}"

if ((DRY_RUN)) || [[ -z "$ENDPOINT" || -z "$MODEL" ]]; then
  echo "[INFO] no endpoint/model given or --dry-run: emitting command plan only"
fi

if ! ((DRY_RUN)) && [[ -n "$ENDPOINT" && -n "$MODEL" ]]; then
  # Phase A: agent-mix growing KV sessions up to 200k + compact (#71 trajectory-general)
  if [[ -n "$SERVER_META" ]]; then
    traj_args=(
      "$CLI" smart-run --endpoint "$ENDPOINT/v1" --model "$MODEL"
      --trajectory general --server-meta "$SERVER_META"
      --categories "${CATEGORIES[@]}" --replicates 1
      --peer-group solo --out "$OUT/smart-run-agent-mix.json"
    )
    [[ -n "$BINARY" ]] && traj_args+=(--binary-sha256 "$(sha256sum "$BINARY" | cut -d' ' -f1)")
    [[ -n "$PACK" ]] && traj_args+=(--pack-sha256 "$(sha256sum "$PACK" | cut -d' ' -f1)")
    run_cmd "${traj_args[@]}"
  else
    echo "[WARN] --server-meta missing: skipping growing-session trajectory (requires verified max_running >= CX)"
  fi

  # Phase B: per-category c1..c8 concurrency sweep (individual values per c)
  for cat in "${CATEGORIES[@]}"; do
    ccfg="$OUT/concurrency-$cat.json"
    python3 - "$ccfg" "$cat" <<'PY'
import json, sys
json.dump({"concurrency_levels": list(range(1, 9)), "auto_concurrency_scale": False,
           "categories": [sys.argv[2]]}, open(sys.argv[1], "w"), indent=2)
PY
    run_cmd "$CLI" run --endpoint "$ENDPOINT/v1" --model "$MODEL" \
      --config "$ccfg" --categories "$cat" --concurrency \
      --passes "$REPS" --out "$OUT/run-$cat.json"
  done

  mapfile -d '' -t hw_args < <(hw_args_for "$OUT/hw-metadata-after.json")
  run_cmd python3 "$ROOT/scripts/hw_metadata.py" "${hw_args[@]}"
else
  for cat in "${CATEGORIES[@]}"; do
    run_cmd "$CLI" run --endpoint '${ENDPOINT}/v1' --model '${MODEL}' \
      --config "$OUT/concurrency-$cat.json" --categories "$cat" --concurrency \
      --passes "$REPS" --out "$OUT/run-$cat.json"
  done
  run_cmd "$CLI" smart-run --endpoint '${ENDPOINT}/v1' --model '${MODEL}' \
    --trajectory general --server-meta '${SERVER_META}' \
    --categories "${CATEGORIES[@]}" --out "$OUT/smart-run-agent-mix.json"
fi
