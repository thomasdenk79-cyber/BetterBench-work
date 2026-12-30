# SMART-RUN contract (BBA)

Short contract for BetterBench smart runs. Source of truth for the BBA items is
`bundles/memory/betterbench-acceleration-audit-opus.md` in the LUNI memory
bundle; design context is `bundles/memory/betterbench-2-smart-run-design.md`.
This document states rules only; it does not invent benchmark numbers.

## Tier profiles

- `full`: complete profile (all required evidence/gates enabled).
- `standard`: default profile for normal runs.
- `fast`: reduced profile for quick checks; it must not weaken mandatory gates.
- `remote_profile`: profile for remote/worker execution constraints.

Profile selection is declarative; it must not start engines or change runtime
state by itself.

## Loop order

1. Plan cells (pure planning, read/emit only; no engine start/stop, no SSH).
2. Run admitted cells per plan and profile.
3. Evaluate gates and persist evidence.
4. Stop or escalate only by explicit gate/policy decision.

## Gates

- **G1**: baseline/identity gate (warm-proof / identity evidence before
  comparison claims).
- **G2b**: CV/stability gate; unstable cells are not accepted as final.
- **B4b lock**: B4b remains blocked/locked unless its explicit evidence contract
  is satisfied. Do not bypass or reinterpret the lock.

Gate outcomes must be reported as facts (`pass`/`fail`/`blocked`/`unknown`), not
as inferred success.

## Tool rule (BBA-10)

Each cell has exactly one `tool`.

- `betterbench` answers HTTP, context, and peer questions.
- `basalt-bench` answers native window-time and upstream-comparison questions.
- Using both tools together is allowed only with `tool_comparison: true`.

For a tool comparison:

- Each tool gets its own load (two tools count as two loads).
- The tool order is alternated per category; the swap must be balanced.
- An odd number of categories, or a missing swap, is rejected.

Otherwise the document must state `tool_comparison_allowed: false`.

The two tools cannot be compared on one warm engine: `basalt-bench` starts its
own engine per measurement, so a second-tool warm-engine advantage does not come
from shared KV state (OS cache may still help). Starting `basalt-bench` is out
of scope for the planner.

## Buffered discipline

Buffered mode is allowed only for buffered-entitled topics (`ple_io_mode`,
`statfs_direct`) or with an explicit, auditable entitlement. A buffered
exception/entitlement requires task/owner proof (task id and required fields);
missing or expired proof is rejected.

For non-buffered topics, buffered cells are rejected, never silently dropped.
Buffered discipline applies only to buffered topics/cells; it must not be used
to justify buffered runs outside those cases.
