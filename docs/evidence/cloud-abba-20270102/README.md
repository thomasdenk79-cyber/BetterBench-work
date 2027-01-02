# Cloud-model ABBA run — `deepseek-v4.1-flash`, 2027-01-02

**Status: executed, honest inconclusive result.** Owner instruction: instead
of waiting for a GPU window, use a cloud model. Both sides are the same free
cloud model (`deepseek-v4.1-flash`), only the transport/route differs:

- **A**: LiteLLM gateway `http://192.168.0.123:4000/v1` (`luni-api-key`)
- **B**: Siemens direct `https://api.siemens.com/llm/v1`
  (`siemens-llm-api-key`)
- Keys were read from the local secret files and passed via `--api-key-*`;
  values are not in the artifact (checked: no key/`authorization` strings).

This is a transport-route comparison, **not** a model-quality or
hardware/engine A/B. It exercises the full ABBA path (`A1,B1,B2,A2`, 2 pairs
per block) with the tiny C1 profile
(`docs/evidence/local-models-20270101/tiny.json` + tiny-prose corpus,
`--abba --abba-max-cycles 3 --max-pairs 2`).

## Result (`ab.json`)

- `mode="abba"`, `order=["A1","B1","B2","A2"]`, `planned_cycles=3`,
  `cycles_run=3`, `stop_reason="max_cycles_reached"`; **24 runs, 0 failed**.
- Per-cycle % difference: `[-14.43, +72.02, +3.42]`, mean `+20.34 %`,
  std `45.64 %`.
- 95 % CI: **`[-93.05 %, +133.72 %]`**, width `226.77 %` →
  **`significant=null`, `significance_eligible=false`** (inconclusive).
- Drift: `drift_a_pct=+0.97`, `drift_b_pct=-2.23`.
- Cloud variance is real and visible: single runs ranged from ~4.3 tok/s
  (provider queue/throttle spike) to ~126 tok/s, which widens the paired CI.
  The harness correctly refuses to claim a significant difference.

## Files

- `ab.json` — SHA-256
  `157d3796f453f1f66c23766944300497a0e124b0da722e70ae365dfd14b87203`

## Limits

- Route/transport comparison only; both endpoints are the same cloud model,
  so no local engine/GPU measurement and no energy data.
- Tiny 2-prompt prose corpus, smoke-level, not publishable; cloud rate
  limiting/noise makes the result inconclusive at 3 cycles.
- No matched A/B/ABBA arm on a local real engine yet
  (`docs/evidence/abba-window-20270102/RUNBOOK.md` remains prepared).
