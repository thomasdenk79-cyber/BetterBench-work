# Agent instructions

The 2026-12-30 architecture review and implementation planning are complete on bench/p1p2-20261228. Implementation remains subject to owner approval. Do not start broad implementation on the strength of the review alone.

Before changing benchmark measurement, scheduling, telemetry, schema or reports, read [the comprehensive Astra review assignment](docs/ASTRA-COMPREHENSIVE-BENCHMARK-REVIEW.md), [methodology](docs/METHODOLOGY.md), [design](docs/DESIGN.md), and [Basalt comparability](docs/BASALT-BENCH-COMPARABILITY.md).

## Reviewed contracts

1. Read [REVIEW](REVIEW.md), [baseline ledger](docs/AUDIT-LEDGER.md), [upstream review](docs/UPSTREAM-REVIEW.md) and [pressure evidence](docs/PRESSURE-EVIDENCE.md). Reconcile current HEAD and BetterBench #11 before porting work.
2. Follow [measurement v4](docs/MEASUREMENT-V4.md), [architecture](docs/ARCHITECTURE.md), [continuous sessions](docs/SESSIONS.md) and [telemetry](docs/TELEMETRY.md). These extend the existing design and supersede conflicting historical measurement and grammar notes for new work. Preserve legacy interpretation.
3. After approval [TASKS.md](TASKS.md) is the binding implementation order by dependency. [Verification and start prompt](docs/VERIFICATION.md) at 3e68afd includes additional mandatory regression cases and the commit trail. Begin M01 and M02. No task is marked implemented by planning.

Every variant is declarative data for the same runner. Keep native Basalt evidence distinct from API timing. Never infer server residency from client history, aggregate VRAM or nominal context. Preserve existing P1/P2 changes, compatibility, statistical rigor and tests. Inspect actual code before adding features. Never fabricate telemetry or benchmark results. Run relevant tests per task, record commands/results/blockers, and commit independently reviewable changes. Use local/free/cheap agents first and independent review. Premium agents require explicit authorization. No WSL. Do not expose secrets or confidential workload content.
