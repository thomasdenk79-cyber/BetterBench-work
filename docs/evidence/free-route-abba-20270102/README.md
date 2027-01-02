# Live free-route ABBA smoke — 2027-01-02

**Status: live smoke-level evidence only (not a publishable engine comparison).**
Ran `betterbench ab --abba --abba-max-cycles 2` on free routes with the same
origin model `deepseek-v4.1-flash` via two endpoints:

- **A:** LiteLLM gateway `http://192.168.0.123:4000/v1`
- **B:** Siemens direct provider `https://api.siemens.com/llm/v1`

Corpus/config: `docs/evidence/local-models-20270101/tiny.json` +
`tiny-prose-corpus/` (2 prompts, max_tokens 32), prose only, `--max-pairs 2`.
Keys were read from local files via command substitution and are not stored
here. No GPU access, no production change, no `--trajectory` (no server-meta
evidence on these routes).

## Command (keys redacted)

```bash
BETTERBENCH_NO_UPDATE_CHECK=1 .venv/bin/betterbench ab \
  --endpoint-a http://192.168.0.123:4000/v1 \
  --endpoint-b https://api.siemens.com/llm/v1 \
  --model deepseek-v4.1-flash \
  --config docs/evidence/local-models-20270101/tiny.json \
  --corpus docs/evidence/local-models-20270101/tiny-prose-corpus \
  --categories prose --abba --abba-max-cycles 2 --max-pairs 2 \
  --api-key-a <REDACTED> --api-key-b <REDACTED> \
  --name deepseek-gateway-vs-direct-abba \
  --out docs/evidence/free-route-abba-20270102/ab.json
```

## Result (from `ab.json`)

- Order: exact `A1, B1, B2, A2`; 2 full cycles run (`cycles_run=2`,
  `stop_reason=max_cycles_reached`); 8 blocks × 2 runs, all `runs_ok` with
  0 failures.
- Block-median decode t/s: A1 `129.1`, B1 `73.6`, B2 `109.2`, A2 `110.8`
  (cycle 1); A1 `100.6`, B1 `97.3`, B2 `114.4`, A2 `106.5` (cycle 2).
- Summary: `a_med=111.76`, `b_med=98.65`, `pct_diff=-10.77%`.
- Drift: `A2-A1=-4.2%`, `B2-B1=+32.9%`.
- Per-cycle difference CI (95%, n=2): `[-176.2%, +154.7%]`, width `330.9` pp;
  `significant=false` (`significance_eligible=true` for non-adaptive 2-cycle
  plan).

## Interpretation and limits

- This is a **route/transport smoke** comparing the same model through the
  gateway vs direct Siemens provider on a tiny 2-prompt corpus. The two-cycle
  CI is very wide and crosses zero, so the honest verdict is **inconclusive**;
  do not cite a winner from these numbers.
- Free-route backend identity/latency can vary (gateway alias behaviour was
  already documented in `docs/evidence/local-models-20270101/README.md`).
- No server GPU/power/placement/engine telemetry was delivered; `energy` and
  engine-window metrics remain null/not supplied.
- This proves the ABBA runner accepts two live free endpoints, enforces
  A1/B1/B2/A2 order, runs multiple cycles and reports paired-cycle CI/noise
  context honestly. A real engine comparison still requires a matched isolated
  Basalt A/B window with `--server-meta`.
