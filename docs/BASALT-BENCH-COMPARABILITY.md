# Basalt-bench-compatible BetterBench fixtures

`config/bb-basalt-bench-parity.json` + `config/basalt-bench-corpus/` measure
the three basalt-bench decode fixtures **conv**, **struct** and **prose** through
the OpenAI chat API as a comparable proxy for
`basalt-bench -t conv,struct,prose`, plus a 16384-token prefill depth matching
`basalt-bench -p 16384`. The parity profile keeps the prompt text
unchanged (`unique_nonce: false`) and executes categories in basalt's order
(`conv`, `struct`, `prose`); basalt-bench still sends fixed pre-tokenized prompts
— see the caveats below:

| Category | Prompt | max_tokens | temperature |
|---|---|---:|---:|
| conv | Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words. | 1200 | 0.6 |
| struct | Return a JSON array describing eight realistic software deployment checks. Each object must contain check, purpose, expected, and failure_action fields. Return valid JSON only. | 8192 | 0.0 |
| prose | Write an essay on the Odyssey. | 1200 | 0.6 |

Per-prompt `temperature` is a corpus field (`Prompt.temperature`) and overrides
the run temperature; `chat_template_kwargs: {"enable_thinking": false}` matches
basalt-bench's chat-templated prompt with thinking off. Long-output raw
throughput is a separate measurement and is intentionally not part of this
profile.

Example:

```bash
python3 -m betterbench.cli run --no-update-check \
  --endpoint http://127.0.0.1:8080/v1 --model '<your-model>' \
  --corpus config/basalt-bench-corpus --config config/bb-basalt-bench-parity.json \
  --no-html --out results-basalt-fixtures.json
```

## Additive compatibility output

Fresh `run` results include a top-level `compat` object without changing schema 3
or any native BetterBench field. `compat.results` contains one row per fixture
with `test`, `tok_s`, `tokens`, `decode_ms` and the contributing `runs` count;
`compat.weighted` contains the corresponding sums and `Σtokens/Σdecode_ms` rate.
`engine`, `engine_version` and `commit` identify the producing BetterBench tree.
Only successful runs with both token evidence and a positive decode wall enter
these sums. The values are derived from the client HTTP stream, not from
basalt's engine-internal clock, and must not be treated as exact millisecond
parity.

## Remaining caveats (still not identical to basalt-bench)

- BetterBench times the client-side HTTP stream (`client_http_stream`, tunnel
  and client parsing included); basalt-bench reports engine-internal decode
  timing (`decode_ms`, `tok_s`) with speculation statistics. Compare decode
  throughput and ordering, not exact milliseconds.
- Grammar handling: in the current basalt tree (verified in
  `src/program/bench_common.hpp`, 2027-01-02) the default fixtures
  `conv`, `struct`, `prose` all have `grammar = nullptr` and run
  unconstrained; `--grammar on` / `-t grammar` is opt-in. Older basalt-bench
  builds constrained `conv` by default before that change. BetterBench sends
  plain chat requests for all three; check the installed `basalt-bench --help`
  or tree before comparing grammar behavior.
- basalt-bench sends pre-tokenized chat-templated token IDs from `conv.ids`,
  `struct.ids`, `prose.ids`; BetterBench sends text rendered by the server's
  chat template. Token counts should be checked against `usage.prompt_tokens`.


## Run both tools for every comparison (owner rule)

For the near future, every conv/struct/prose comparison must record **both**
BetterBench and native `basalt-bench` results side by side. Run them
sequentially against the same model/checkpoint and comparable engine flags —
never concurrently, because `basalt-bench` starts its own engine process.

1. **BetterBench parity run** (existing endpoint, e.g. isolated Basalt server):

```bash
betterbench run --no-update-check \
  --endpoint http://127.0.0.1:8080/v1 --model '<your-model>' \
  --provider basalt-local \
  --corpus config/basalt-bench-corpus \
  --config config/bb-basalt-bench-parity.json \
  --server-meta server-meta.json \
  --no-html --out results-betterbench-parity.json
```

2. **Native basalt-bench run** (same pack and engine binary; fresh engine):

```bash
basalt-bench --model /path/to/model.basalt \
  --engine /path/to/basalt/bin/basalt \
  --gpu 0 -t conv,struct,prose -p 16384 -o json > basalt-bench-native.json
```

`-p 16384` records the native prefill row (`pp16384`); the parity profile runs
a matching 16384-token prefill depth (`prefill_runs: 3`, `prefill_warmup: 2`,
`system_sampling: true`) so the comparison covers prefill and E2E/FT2T too.

Add the same explicit engine flags as the server where applicable (for example
`--kv int8 --kv-pool auto --max-running 8 --expert-cache auto --ple-io ram
--spec 8 --pool-workers 8`) and check the `engine_args` field recorded in the
native JSON. **Stop the isolated BetterBench endpoint before this step** so
both tools never run concurrently on the same GPU; `scripts/run-parity-both.sh`
refuses step 2 until `CONFIRM_NATIVE_GPU_FREE=1` confirms that. A different
model identifier is surfaced as `model_same: false`.

3. **Side-by-side comparison** (both values, method labels, honest caveats):

```bash
betterbench compare-basalt-bench \
  --betterbench results-betterbench-parity.json \
  --native basalt-bench-native.json \
  --out comparison.md
# or --json for machine-readable output
```

`scripts/run-parity-both.sh` wraps these three steps and supports phases
(`PHASE=all|betterbench|native|compare`; dry run with `DRY_RUN=1`). For a local
isolated endpoint on the same GPU, use two invocations so the endpoint is
stopped between the tools:

```bash
COMMON="ENDPOINT=http://127.0.0.1:18088/v1 MODEL=qwen4-ada-bench \
NATIVE_BIN=/srv/community-repos/basalt-hp-latest-20261231/bin/basalt-bench \
NATIVE_MODEL=/srv/llm-models/.../model.basalt \
NATIVE_ENGINE=/srv/community-repos/basalt-hp-latest-20261231/bin/basalt \
GPU=1 OUT_DIR=docs/evidence/parity-20270102"

# 1) BetterBench against the running isolated endpoint
env $COMMON PHASE=betterbench scripts/run-parity-both.sh
# 2) stop the isolated endpoint, verify the GPU is free, then native + compare
env $COMMON PHASE=native CONFIRM_NATIVE_GPU_FREE=1 scripts/run-parity-both.sh
```

Set `CONFIRM_NATIVE_GPU_FREE=1` only after the isolated BetterBench endpoint on
that GPU has been stopped; the script refuses the native phase without it and
never stops engines itself. Use `PHASE=compare` to re-render only the
comparison from existing result files.

The comparison always records `matched_ab_claim: false`: BetterBench is
`client_http_stream` (network/parsing included), basalt-bench is
`engine_internal_native` from a fresh process. Compare throughput and ordering;
do not call the delta a causal or identical-clock result. The command reports
per-fixture decode t/s, weighted decode t/s, token counts, prefill engine/wall
t/s, deltas and missing-value reasons. If the two tools measured different
category sets, it sets `category_sets.same: false` and adds a caveat that the
weighted values are not directly comparable.
