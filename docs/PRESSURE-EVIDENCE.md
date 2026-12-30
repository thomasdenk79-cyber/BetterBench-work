# Additional pressure evidence · 2026-12-30

Follow-up to telemetry 604553a. Paths relative to thomasdenk79-cyber repositories. Sources checked as fixtures only.

* qwen4-edge-inference/ada-qwen4/scripts/kv_pool_followup_run.sh and kv_pool_32k_followup_run.sh vary resident vs K8V4 and pool-workers 8/15 at 128K and 32K. Their result filenames are not proof of KV pool size. Load the archived rows as deployment metadata only. For a KV ablation freeze workers, pack and precision. projects/qwen4-seppia-memory-20261219/receipts/ada-best/proof-sweep-mr4 includes on/off receipts and failures. Require matched MR and actual effective flags before pairing.
* qwen4-edge-inference/basalt-ada/docs/issues/2026-12-11-qwen4-elastic-kv-opencode.md reports an engine/tool exit followed by HTTP 500 and repeated client retries. Reproduce in mock with tool payload, SSE disconnect and subsequent 500. Assert bounded attempts, independent transport and pressure attribution, durable terminal state. No causal claim from temporal proximity.
* qwen38-flash-next-sm120/python/sglang/test/scripted_runtime/context/kv_pool_exhauster.py has ScriptedKvPoolExhauster.exhaust(leave_pages) reserving available_size minus leave_pages × page_size then release. Mirror with fake allocator, test no-op when already below threshold and balance after failure. This internal test helper is not a public control endpoint. Its elastic_ep subtree concerns expert parallelism. qwen38-flashnext-nvfp4-kv/patches/pennyroyal-* includes QSA quantization changes, not evidence for a resizing API.
* Basalt #2107 itself closed for inactivity. #2126 pointing at it is not acceptance or merge proof. No dedicated Elastic Bench implementation identified by name in inspected related trees. Keep user-supplied additional patch references optional. Missing live capabilities block the corresponding experimental arm only.

Next split the design into reviewable tasks. No production service or archived benchmark was modified.
