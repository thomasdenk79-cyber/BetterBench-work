# Reproduction ledger · input 13c08f91

Linux, Python 3.12, pytest 9.2 installed in user environment. python -m pytest -q → 261 passed, 1 third-party anyio CallSpec2 deprecation warning, 247.29 s. Diagnostic reruns python -m pytest -vv -o faulthandler_timeout=12 tests/test_auth.py (15 passed) and python -m pytest -vv -o faulthandler_timeout=20 --ignore=tests/test_auth.py (246 passed). Timed stack dumps during long A/B loops did not fail tests. python tools/self_test.py passed, values in REVIEW. git diff --check fee1c80 HEAD clean. No GPU, live inference, OS counter privileges or native Windows validation. No CI definition to execute. Upstream and private engine work reviewed as source and patch evidence only.

Additional P0 defect: cli.main:505–506 always supplies --max-pairs=200 and --mde=1.0 to cmd_ab → _load. A config requesting two pairs can run up to 200. Use absent sentinel and test counted requests, preserve defaults in Config. Also test false vs omitted CLI switches. Legacy runner.concurrency_sweep:102–134 compares approximate seed only and returns zeros on skip. Preserve old files and make new skip metrics null. Its replay_hit_pct list cannot reconstruct ratio of sums. Carry paired numerators and denominators before reducing.

All tracked inputs enumerated at the base. Parsed Python AST and JSON, checked ID uniqueness, filename category, positive cap and nonempty messages across all 32 rows. v1 is speed-only, keep its 29 rows immutable and isolate scored data. Binary images inventoried by header, HTML examples are historical artifacts. Diff counts are patch-line scans, excluding header-like lines. These are structural checks, not per-line human certification. Next see ARCHITECTURE and TASKS.

## Tracked input ledger

Path | Bytes | SHA256 prefix | Structural check
---|---:|---|---
`.gitignore`|114|0545915100c0|text
`AGENTS.md`|1131|93c49fe9281e|text
`CHANGELOG.md`|20237|14629b7fcaed|text
`LICENSE`|4023|10acecb6443c|text
`README.md`|17467|4ad68d66e55f|text
`betterbench/__init__.py`|145|03c5a59004f1|0 functions
`betterbench/cli.py`|29122|5a50ebb19766|16 functions
`betterbench/client.py`|28484|79ac6e4db311|20 functions
`betterbench/config.py`|4800|5c3cc5e2754e|4 functions
`betterbench/corpus.py`|3221|711ec9ec0bae|6 functions
`betterbench/env.py`|3672|9d0873b0d335|4 functions
`betterbench/gallery.py`|38069|8e289f5e9b32|30 functions
`betterbench/html_report.py`|75454|07cd7de8d908|23 functions
`betterbench/metrics.py`|7811|5dcece3cef13|10 functions
`betterbench/multiturn.py`|7675|a6277dd8d4e1|3 functions
`betterbench/prefill.py`|3885|d41d3c7d9c1e|2 functions
`betterbench/report.py`|43190|2ccebd53a1fe|34 functions
`betterbench/runner.py`|21106|0decd047c66e|13 functions
`betterbench/runs.py`|5501|e580e6923fdb|5 functions
`betterbench/schema_check.py`|3494|f4e01908486f|2 functions
`betterbench/session.py`|11548|382b2f9c7c1f|10 functions
`betterbench/update.py`|6304|548ba7844465|9 functions
`config/basalt-bench-corpus/conv.jsonl`|270|b798c6c9edc1|1 unique prompts
`config/basalt-bench-corpus/prose.jsonl`|208|7e345f5d9362|1 unique prompts
`config/basalt-bench-corpus/struct.jsonl`|354|7b27304b828e|1 unique prompts
`config/bb-basalt-bench-fixtures.json`|324|fb119fb5122d|11 root keys
`config/deep_prefill.json`|74|8690a16b3528|1 root keys
`config/default.json`|665|2c7901a5daf8|23 root keys
`config/results.schema.json`|3703|feef4c884744|7 root keys
`corpus/v1/chat.jsonl`|1594|6adc21235fd0|3 unique prompts
`corpus/v1/code.jsonl`|1488|0ba162ffabf0|4 unique prompts
`corpus/v1/file_edit.jsonl`|1479|1705dbceab53|3 unique prompts
`corpus/v1/json.jsonl`|1549|8115eb2db822|4 unique prompts
`corpus/v1/math.jsonl`|1304|c6b6d54c20b4|4 unique prompts
`corpus/v1/prose.jsonl`|1431|df44c33ed8a9|4 unique prompts
`corpus/v1/reasoning.jsonl`|1528|bad636d9f5f4|4 unique prompts
`corpus/v1/summarization.jsonl`|2035|a0755899e913|3 unique prompts
`docs/ASTRA-COMPREHENSIVE-BENCHMARK-REVIEW.md`|16424|6d3035094a64|text
`docs/BASALT-BENCH-COMPARABILITY.md`|2069|39ad17606583|text
`docs/CONTRIBUTING_PROMPTS.md`|1589|76d6ad6cde23|text
`docs/DESIGN.md`|20628|83b2312bd9fc|text
`docs/METHODOLOGY.md`|14383|bc01d790a17a|text
`docs/example-report.html`|76401|9b0dcf80dd5e|text
`docs/img/qwen4-report-concurrency.png`|108911|869c4cce63bd|2528 × 808
`docs/img/qwen4-report-overview-dark.png`|402785|b448bc5889ee|2528 × 1670
`docs/img/qwen4-report-overview.png`|307697|ce8505dbf742|2528 × 1670
`docs/img/qwen4-report-prefill.png`|59767|b7e3bd3f17dc|2528 × 848
`docs/img/qwen4-report-tables.png`|307362|ee579438957c|2528 × 2540
`docs/img/qwen4-report-tooltip.png`|102391|81883abc3441|1274 × 956
`pyproject.toml`|979|c707953946dc|text
`tests/conftest.py`|1594|39296ced4c29|3 functions
`tests/data/report_golden.html`|55461|25a6f6140bcb|text
`tests/test_ab_sign.py`|1870|0f4208b58e89|4 functions
`tests/test_atomic_write.py`|2181|7695d967272a|5 functions
`tests/test_auth.py`|9022|5ca7a8ae9c98|18 functions
`tests/test_cache_visibility.py`|11150|e377fa67f121|16 functions
`tests/test_chunk_gaps.py`|4742|05513b675563|11 functions
`tests/test_concurrency_executor.py`|2755|d069f9851437|9 functions
`tests/test_gallery.py`|9801|f3ea5f3170ef|10 functions
`tests/test_measurement_core.py`|24017|500cff261f7d|45 functions
`tests/test_migration.py`|2567|63edff868132|5 functions
`tests/test_multiturn.py`|15474|873a4c5c0fff|23 functions
`tests/test_pair_band.py`|8210|73f1941c1974|6 functions
`tests/test_phase_selection.py`|3597|438072ab00e6|10 functions
`tests/test_prefill_content.py`|5724|9eaee0875ad9|14 functions
`tests/test_prefill_seed.py`|1346|cb6070b79b2b|4 functions
`tests/test_reasoning_effort.py`|7991|1d7a3e4e619c|11 functions
`tests/test_reasoning_split.py`|3275|39683477cea1|7 functions
`tests/test_report_render.py`|13927|7f0d9b033607|26 functions
`tests/test_resolve_out.py`|495|dfba133f3973|2 functions
`tests/test_run_dir.py`|15484|e85c42fce494|25 functions
`tests/test_sample_gate.py`|1952|2b021eb3f324|5 functions
`tests/test_session_port.py`|12916|496926e7b9ed|15 functions
`tests/test_update_check.py`|7846|0e1a2d6af328|17 functions
`tools/mock_server.py`|12981|3c2717147c87|8 functions
`tools/self_test.py`|4073|4ac1aa785b6e|4 functions

## First-parent work history

Commit | Added/deleted lines | Subject
---|---|---
c932a33cb | 168/7 | Restore adapter and client-accounting changes from the lost bench/agent-realbetrieb worktrees
4499aec95 | 650/21 | P1 measurement core + P2 provenance (review BETTERBENCH-FINAL-REVIEW)
bc2644a57 | 75/16 | P3: keep prefill sweep cold regardless of corpus nonce
7d6ce5d06 | 21/0 | P4: record token sources in prefill and concurrency sweeps
75830fbf9 | 551/96 | P5: legacy prefill labels, aligned cache share and footer weights fix
385c8ed7a | 0/408 | Remove accidental uv.lock artifact
6286e8e9e | 505/15 | P6: prefill warmth labels in markdown and HTML, unknown token-source headline
f92eaa57d | 1/408 | Ignore uv.lock build artifact
17744e1b8 | 92/1 | P7: basalt-bench-compatible conv/struct/prose corpus with per-prompt temperature
309fee476 | 201/60 | P8/P9: proven cache-state labels, fallback token weighting, gallery and HTML parity
6cc3eaf4c | 60/7 | P10: per-prompt temperature in paired A/B, decode population match, run-level unknown counts
f4e99014e | 101/11 | P11: schema-2 measurement for all runs, per-prompt temperature provenance, legacy warning text
820b099b1 | 134/28 | P12: consistent weighted-decode definition, cache/A-B provenance, HTML parity
2a3085452 | 77/21 | P13: unified token definition, gallery temperature mismatch, dirty-tree revision marker
1d9ae4e9a | 26/5 | P14: define decode weighted in reports, surface A/B provenance, generic comparability example
8724a8123 | 5/4 | P15: documentation polish (comparability profile references, mismatch chip order)
2b6b05aed | 51/6 | P16: count every cache turn, A/B provenance for counted pairs only, AB report guards
184b4b332 | 19/4 | P17: flatten mapping token sources in AB report, docstring order and provenance counts
2723cef3d | 45/8 | P18: per-category temperature mismatch, HTML dirty-revision suffix, chip order docstring
c685ac6dd | 209/102 | P19: schema 3 provenance contract, neutral legacy labels, upstream docs and changelog
5e1905d77 | 32/0 | docs: define comprehensive Astra BetterBench audit and telemetry design assignment
a669c9bf2 | 3/0 | docs: direct agents to comprehensive BetterBench architecture review
13c08f914 | 9/0 | docs: clarify declarative profiles and stateful elastic KV pressure benchmarks
