#!/usr/bin/env bash
# V6 guest verification for BetterBench G2 M0 - strictly read-only.
#
# Runs on hp and executes read-only checks via ``ssh vm`` (or locally when
# V6_TARGET=local for offline fixtures).  It never starts/stops a unit and
# never starts a serve.  Only --help, --list-flags, status/files and
# nvidia-smi/ss/meminfo reads are performed.
#
# Modes:
#   V6_MODE=pre     (default) normal state: a compute process owned by the
#                   live prod unit is WARN (W2 must free Ada before the bench).
#   V6_MODE=window  window gate: any compute process on Ada is FAIL.
#
# Exit: 0 if FAIL==0, 1 otherwise.  WARN never becomes PASS silently.
set -u

TARGET="${V6_TARGET-vm}"
LOCAL=0
if [ -z "$TARGET" ] || [ "$TARGET" = "local" ]; then LOCAL=1; fi

GUEST_ROOT="${V6_GUEST_ROOT:-/srv/llm-tools/basalt-qwen4-ada}"
BINARY="${V6_BINARY:-$GUEST_ROOT/bin/basalt}"
FLAGS_TOML="${V6_FLAGS_TOML:-$GUEST_ROOT/data/flags.toml}"
CONFIG_PY="${V6_SERVE_CONFIG:-$GUEST_ROOT/serve/config.py}"
PACK_PATH="${V6_PACK_PATH:-/srv/llm-models/qwen4-ple-ab/Swift-Qwen4-35B-A3B-Basalt/Swift-Qwen4-35B-A3B-NVFP4.basalt}"
EXPECTED_BIN_SHA="${V6_EXPECTED_BINARY_SHA:-d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af}"
GPU_INDEX="${V6_GPU_INDEX:-1}"
GPU_UUID="${V6_GPU_UUID:-GPU-0b9d76fe-7b25-d7af-6165-babbeb1ef35b}"
GPU_CC="${V6_GPU_CC:-8.9}"
PORT="${V6_PORT:-8082}"
MEM_MIN_MIB="${V6_MEM_AVAILABLE_MIN_MIB:-16384}"
MODE="${V6_MODE:-pre}"
PROD_UNIT="${V6_PROD_UNIT:-basalt-qwen4-vm.service}"
PROD_ENV_FILE="${V6_PROD_ENV_FILE:-/run/p16-qwen4-vm/env}"

PASS=0; WARN=0; FAIL=0
pass() { PASS=$((PASS + 1)); printf 'PASS [%s] %s\n' "$1" "$2"; }
warn() { WARN=$((WARN + 1)); printf 'WARN [%s] %s\n' "$1" "$2"; }
fail() { FAIL=$((FAIL + 1)); printf 'FAIL [%s] %s\n' "$1" "$2"; }
info() { printf 'INFO [%s] %s\n' "$1" "$2"; }

run_guest() {
  if [ "$LOCAL" = "1" ]; then
    "$@"
  else
    local cmd="" arg
    for arg in "$@"; do cmd+=" $(printf '%q' "$arg")"; done
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$TARGET" "$cmd"
  fi
}

printf '== V6 guest check (read-only) target=%s mode=%s root=%s ==\n' \
  "$TARGET" "$MODE" "$GUEST_ROOT"
printf 'PROOF_ENGINE_FLAGS=--kv int8 --kv-pool on --max-context 1048576 --max-running 1 --max-queue 2 --expert-cache auto --ple-io ram --spec 8 --pool-workers 8 --prompt-cache 0 --prompt-cache-root 0 --conversation-cache-mib 0 --conversation-cache-disk-mib 0 --vram-reserve-mib 0\n'
printf 'PROOF_ENV=CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=/opt/cuda/lib64:/usr/lib/x86_64-linux-gnu QWEN_GPU_INDEX=%s\n' "$GPU_INDEX"

# (1) Binary identity
sha=""
if run_guest test -x "$BINARY" >/dev/null 2>&1; then
  sha=$(run_guest sha256sum "$BINARY" 2>/dev/null | awk '{print $1}')
  if [ "$sha" = "$EXPECTED_BIN_SHA" ]; then
    pass BINARY_SHA "executable binary SHA matches $EXPECTED_BIN_SHA"
  else
    fail BINARY_SHA "sha mismatch got=${sha:-none} expected=$EXPECTED_BIN_SHA path=$BINARY"
  fi
else
  fail BINARY "missing or not executable: $BINARY"
fi

# (2) --help / --list-flags and required engine flags
help_out=$(run_guest timeout 20 "$BINARY" --help 2>&1 || true)
flags_out=$(run_guest timeout 20 "$BINARY" --list-flags 2>&1 || true)
if [ -n "$help_out" ]; then
  pass HELP_OUTPUT "binary --help returned output (RC readable, no start)"
else
  fail HELP_OUTPUT "binary --help returned no output"
fi
required_flags=(
  --kv --kv-pool --kv-resident --max-context --max-running
  --expert-cache --ple-io --spec --pool-workers --prompt-cache
  --prompt-cache-root --conversation-cache-mib --conversation-cache-disk-mib
  --vram-reserve-mib
)
missing_flags=()
for f in "${required_flags[@]}"; do
  if printf '%s\n' "$flags_out" | grep -Fxq -- "$f" || printf '%s\n' "$help_out" | grep -Fq -- "$f"; then
    :
  else
    missing_flags+=("$f")
  fi
done
if [ "${#missing_flags[@]}" -eq 0 ]; then
  pass FLAGS_PRESENT "--list-flags/--help contain all ${#required_flags[@]} required G2 engine flags"
else
  fail FLAGS_PRESENT "missing flags: ${missing_flags[*]}"
fi

# (3) --kv-pool on semantics in deployed help: grows/shrinks, no held floor
kv_help=$(printf '%s\n' "$help_out" | grep -F -- '--kv-pool' | head -8 || true)
if printf '%s\n' "$help_out" | grep -Fq -- '--kv-pool on|full|N' \
  && printf '%s\n' "$help_out" | grep -Fq -- 'grows as conversations grow and shrinks' \
  && printf '%s\n' "$help_out" | grep -Fq -- 'allocated at start and never trimmed'; then
  pass KVPOOL_ON_SEMANTICS "--kv-pool on|full|N documented; on grows/shrinks (no held floor), full holds never trimmed"
else
  fail KVPOOL_ON_SEMANTICS "on/full semantics not provable from --help; do not start window"
fi
auto_help=$(printf '%s\n' "$help_out" | grep -F -- '--kv-pool auto' | head -3 || true)
str_hits=$(run_guest bash -c 'strings -a "$1" | grep -E "qwen4exp: --kv-pool (auto|on|full)|no floor fits, use --kv-pool on" | head -10' _ "$BINARY" 2>/dev/null || true)
if [ -n "$auto_help" ]; then
  warn KVPOOL_AUTO "auto appears in --help; auto fallback still requires window startlog proof"
elif [ -n "$str_hits" ]; then
  warn KVPOOL_AUTO "auto is a deployed kvauto special (strings/config), not in --help; fallback only with window startlog 'qwen4exp: --kv-pool auto (dry run) - ...'"
else
  pass KVPOOL_AUTO "no auto path advertised; --kv-pool on is the planned primary"
fi

# (4) data/flags.toml entries and cache-off defaults
flags_text=$(run_guest cat "$FLAGS_TOML" 2>/dev/null || true)
if [ -n "$flags_text" ]; then
  missing_toml=()
  for key in kv-pool prompt-cache prompt-cache-root conversation-cache-mib conversation-cache-disk-mib max-queue; do
    if ! printf '%s\n' "$flags_text" | grep -Eq "^${key}\.flag ="; then
      missing_toml+=("$key")
    fi
  done
  if [ "${#missing_toml[@]}" -eq 0 ]; then
    pass FLAGS_TOML "flags.toml declares kv-pool + all four cache switches + max-queue server option"
  else
    fail FLAGS_TOML "flags.toml missing entries: ${missing_toml[*]}"
  fi
  if printf '%s\n' "$flags_text" | grep -Eq '^kv-pool\.flag =.*default = "on"'; then
    pass KVPOOL_DEFAULT "flags.toml kv-pool default = on"
  else
    fail KVPOOL_DEFAULT "flags.toml kv-pool default is not on"
  fi
  if printf '%s\n' "$flags_text" | grep -Eq '^prompt-cache\.flag =.*min = 0' \
    && printf '%s\n' "$flags_text" | grep -Eq '^prompt-cache-root\.flag =.*min = 0' \
    && printf '%s\n' "$flags_text" | grep -Eq '^conversation-cache-mib\.flag =.*default = 0' \
    && printf '%s\n' "$flags_text" | grep -Eq '^conversation-cache-disk-mib\.flag =.*default = 0'; then
    pass CACHE_ZERO_ALLOWED "flags.toml: prompt-cache/root min=0; conversation-cache-mib/disk-mib default=0"
  else
    fail CACHE_ZERO_ALLOWED "flags.toml does not prove 0/off semantics for all cache switches"
  fi
  if printf '%s\n' "$help_out" | grep -Fq -- '0 = read every prompt from the start' \
    && printf '%s\n' "$help_out" | grep -Fq -- '0 = never' \
    && printf '%s\n' "$help_out" | grep -Fq -- 'default 0 = off'; then
    pass CACHE_OFF_HELP "--help documents prompt-cache=0 (no checkpoints), root=0 (never), conversation caches default/0 = off"
  else
    fail CACHE_OFF_HELP "--help does not document all cache-off zero semantics"
  fi
else
  fail FLAGS_TOML "cannot read $FLAGS_TOML"
fi

# (5) serve/config.py kv_pool_setting + forwarding
cfg_text=$(run_guest cat "$CONFIG_PY" 2>/dev/null || true)
if [ -n "$cfg_text" ]; then
  if printf '%s\n' "$cfg_text" | grep -Fq 'def kv_pool_setting' \
    && printf '%s\n' "$cfg_text" | grep -Fq 't in ("on", "full", "auto")' \
    && printf '%s\n' "$cfg_text" | grep -Fq 'if a.kv_pool != "on"' \
    && printf '%s\n' "$cfg_text" | grep -Fq -- '--kv-pool'; then
    pass SERVE_CONFIG_KVPOOL "serve/config.py accepts on/full/auto/count; on uses engine default on, non-on forwarded with --kv-pool"
  else
    fail SERVE_CONFIG_KVPOOL "serve/config.py kv_pool_setting or on-forwarding proof missing"
  fi
else
  fail SERVE_CONFIG_KVPOOL "cannot read $CONFIG_PY"
fi

# File SHAs for the manifest
flags_sha=$(run_guest sha256sum "$FLAGS_TOML" 2>/dev/null | awk '{print $1}')
cfg_sha=$(run_guest sha256sum "$CONFIG_PY" 2>/dev/null | awk '{print $1}')
info MANIFEST_SHA "binary=${sha:-none} flags_toml=${flags_sha:-none} serve_config=${cfg_sha:-none}"

# (6) Unit env proof (read-only)
unit_text=$(run_guest systemctl cat "$PROD_UNIT" 2>/dev/null || true)
env_text=$(run_guest cat "$PROD_ENV_FILE" 2>/dev/null || true)
if printf '%s\n' "$unit_text" | grep -Fq 'CUDA_DEVICE_ORDER=PCI_BUS_ID' \
  && printf '%s\n' "$unit_text" | grep -Fq 'LD_LIBRARY_PATH=/opt/cuda/lib64:/usr/lib/x86_64-linux-gnu' \
  && printf '%s\n' "$env_text" | grep -Fq "QWEN_GPU_INDEX=$GPU_INDEX"; then
  pass ENV_PROOF "prod unit env has CUDA_DEVICE_ORDER=PCI_BUS_ID, LD_LIBRARY_PATH, QWEN_GPU_INDEX=$GPU_INDEX"
else
  warn ENV_PROOF "unit/env proof incomplete (read-only); check SystemD env before window"
fi

# (7) Pack readable
pack_size=$(run_guest stat -c %s "$PACK_PATH" 2>/dev/null || true)
if [ -n "$pack_size" ]; then
  pass PACK_READABLE "pack readable size=$pack_size path=$PACK_PATH"
else
  fail PACK_READABLE "pack not readable: $PACK_PATH"
fi

# (8) Port 8082 free
port_out=$(run_guest ss -ltnH "sport = :$PORT" 2>/dev/null || true)
if [ -z "$port_out" ]; then
  pass PORT_FREE "port $PORT has no listener"
else
  fail PORT_FREE "port $PORT busy: $port_out"
fi

# (9) Ada GPU pin, compute processes, MemAvailable
gpu_csv=$(run_guest nvidia-smi -i "$GPU_INDEX" --query-gpu=index,uuid,compute_cap,memory.total --format=csv,noheader 2>/dev/null | head -1 || true)
gpu_norm=$(printf '%s' "$gpu_csv" | tr -d ' \r')
if printf '%s' "$gpu_norm" | grep -Fq "$GPU_INDEX,$GPU_UUID,$GPU_CC,"; then
  pass ADA_GPU_PIN "nvidia-smi index=$GPU_INDEX uuid=$GPU_UUID cc=$GPU_CC ($gpu_norm)"
else
  fail ADA_GPU_PIN "unexpected Ada identity: '$gpu_csv' expected index=$GPU_INDEX uuid=$GPU_UUID cc=$GPU_CC"
fi

apps=$(run_guest nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null || true)
ada_pids=$(printf '%s\n' "$apps" | awk -F, -v uuid="$GPU_UUID" '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($2 == uuid) print $1}')
if [ -z "$ada_pids" ]; then
  pass ADA_NO_COMPUTE "Ada UUID has no compute process"
else
  foreign=0; owner_ok=1
  for pid in $ada_pids; do
    cg=$(run_guest cat "/proc/$pid/cgroup" 2>/dev/null || true)
    if ! printf '%s' "$cg" | grep -Fq "$PROD_UNIT"; then
      foreign=1
    fi
  done
  if [ "$foreign" = "1" ]; then
    fail ADA_NO_COMPUTE "foreign compute process on Ada UUID: pids=$ada_pids (not owned by $PROD_UNIT) - window NO_GO"
  elif [ "$MODE" = "window" ]; then
    fail ADA_NO_COMPUTE "Ada UUID still has prod compute process pids=$ada_pids in window mode; W2 must stop $PROD_UNIT first"
  else
    warn ADA_NO_COMPUTE "Ada UUID has prod-owned compute process pids=$ada_pids ($PROD_UNIT active, expected normal state); no foreign process; window W2 must stop prod and re-check zero"
  fi
fi

mem_line=$(run_guest grep '^MemAvailable:' /proc/meminfo 2>/dev/null || true)
mem_kb=$(printf '%s\n' "$mem_line" | awk '{print $2}')
if [ -n "$mem_kb" ]; then
  mem_mib=$((mem_kb / 1024))
  if [ "$mem_mib" -ge "$MEM_MIN_MIB" ]; then
    pass MEM_AVAILABLE "MemAvailable=${mem_mib} MiB >= ${MEM_MIN_MIB} MiB"
  else
    fail MEM_AVAILABLE "MemAvailable=${mem_mib} MiB < ${MEM_MIN_MIB} MiB"
  fi
else
  fail MEM_AVAILABLE "cannot read /proc/meminfo MemAvailable"
fi

# (10) Cold plausibility: read-only preconditions only; runtime cache_n==0 is a window gate.
if [ "${#missing_flags[@]}" -eq 0 ] && [ "$FAIL" -eq 0 ]; then
  pass COLD_PRECONDITIONS "fresh process + --kv-pool on + cache-off flags/env make cold_first cache_n==0 plausible"
  warn COLD_RUNTIME_GATE "cache_n==0 and prompt_n==prompt_tokens cannot be proven read-only; real cold run W0-3 must prove via cold_first.timings (window gate)"
else
  warn COLD_PRECONDITIONS "some preconditions failed; cold plausibility not established"
  warn COLD_RUNTIME_GATE "cache_n==0 and prompt_n==prompt_tokens are only provable in the real window cold run"
fi

printf 'SUMMARY PASS=%d WARN=%d FAIL=%d MODE=%s\n' "$PASS" "$WARN" "$FAIL" "$MODE"
if [ "$FAIL" -gt 0 ]; then
  printf 'VERDICT=NO_GO\n'
  exit 1
fi
printf 'VERDICT=GO_READONLY_WITH_WARNINGS\n'
exit 0
