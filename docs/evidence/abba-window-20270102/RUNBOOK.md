# Matched A/B / ABBA window runbook (prepared 2027-01-02)

**Status: prepared, NOT executed.** No comparable two-slot window has been
granted yet. The power-aligned Ada GPU1 run is already complete
(`docs/evidence/power-window-20270102/`); this is the remaining real-engine
A/B / ABBA evidence item. Do not stop production engines (`8080`/`8081`/`8088`)
or touch Hy4.1/GPU0 outside an explicitly coordinated window with trap restore.

## Identity requirements (hard)

Both arms must be matched so the ABBA comparison is not a proxy:

- same model checkpoint/pack SHA-256 and model alias;
- same corpus, config seed, nonce policy, prompt categories and max token cap;
- same hardware class/GPU arrangement (or an explicitly recorded matched
  hardware note); same engine binary/commit except the declared variant;
- same `max_running`/queue/KV/context flags except the declared A/B toggle
  (record both `server-meta` snapshots and their hashes);
- exact `A1, B1, B2, A2` block order and at least two complete cycles for the
  95% paired-cycle CI/noise verdict; incomplete cycles are rejected, never
  averaged.

## Preferred execution (two isolated comparable endpoints)

Start two isolated bench serves on coordinated ports (for example
`18088` and `18090`) with the exact same launch flags except the declared
variant. Prepare one fresh `guest-server-meta` per arm with
`tools/g2/emit_guest_server_meta.py --serve-start-ts ... --max-running ...`.
Use the same `--model` alias on both endpoints (the CLI takes one model id).

```bash
cd /srv/community-repos/BetterBench-wt-bba
OUT=docs/evidence/abba-window-20270102
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench ab \
  --endpoint-a http://127.0.0.1:18088/v1 \
  --endpoint-b http://127.0.0.1:18090/v1 \
  --model qwen4-ab-bench \
  --config docs/evidence/local-models-20270101/tiny.json \
  --corpus docs/evidence/local-models-20270101/tiny-prose-corpus \
  --categories prose \
  --abba --abba-max-cycles 2 --abba-ci-width-pct 1.0 \
  --max-pairs 2 --seed 42 --greedy \
  --server-meta docs/evidence/abba-window-20270102/server-meta.json \
  --name qwen4-matched-abba \
  --out "$OUT/ab.json"
```

Adjust the corpus/categories only with a matching config and record the exact
files. Keep the corpus tiny for a window (2 prompts) and record every command,
timestamp, binary/pack SHA-256, server-meta, and power CSV if measured.

## Single-GPU fallback (only if the orchestrator explicitly approves it)

`betterbench ab` assumes both endpoints are live during the interleaved blocks.
Do **not** emulate two arms by editing the JSON after the fact. If only one GPU
slot is available, either:

1. defer until a two-slot window exists, or
2. get explicit approval for a sequential controlled protocol with a full
   serve restart per block and record the restart/load time separately; such a
   run must be labeled sequential/restarted and must not claim simultaneous
   A/B identity.

## Acceptance checks

- `mode == "abba"`, `order == ["A1","B1","B2","A2"]`, two complete cycles
  (`cycles_run=2`, `stop_reason=max_cycles_reached`) unless early-stop rule
  honestly fires;
- strict identity/order accepted; no `mode=none` reason;
- paired-cycle CI and drift reported; `significant` interpreted honestly
  (inconclusive if CI crosses zero); no partial-cycle means;
- server-meta `max_running >= target concurrency`, freshness ok, hashes match;
- evidence committed under `docs/evidence/abba-window-20270102/` (README, JSON,
  HTML if rendered, power CSV/hashes if applicable); no `/tmp` for citable
  data, no automatic push;
- production engines restored/verified untouched after the window.
