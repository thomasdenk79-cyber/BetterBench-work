"""Guard docs/SMART-RUN.md against silent section loss during merges.

Hy41 merge review rest risk: the SMART-RUN.md fusion has same-named sections
from two branches (Tier profiles, Buffered discipline, Tool rule).  A textual
merge can drop one side's unique markers without parser/test/conflict
markers firing.  This test reads the file only (no golden change) and asserts
the load-bearing markers from both sides are still present.  Markers come from
bundles/memory/betterbench-bba-nachzug-review-hy41.md (FEEDBACK).
"""
from __future__ import annotations

from pathlib import Path

SMART_RUN_DOC = Path(__file__).resolve().parents[1] / "docs" / "SMART-RUN.md"

# Minimum marker list from Hy41 FEEDBACK (both merged sides).
REQUIRED_MARKERS = (
    # Section headers of the fused same-named sections.
    "## Tier profiles",
    "## Buffered discipline",
    "## Tool rule boundaries (BBA-10)",
    "## Peer boundaries (BBA-11)",
    "## Formulas (calibration)",
    # Iceman side: gates, tiers, lock, buffered discipline.
    "- **G1**",
    "- **G2b**",
    "**B4b lock**",
    "B4b remains blocked/locked",
    "`remote_profile`",
    "- `full`:",
    "- `standard`:",
    "- `fast`:",
    "Buffered is allowed only for buffered-entitled topics",
    "buffered_exception",
    "loader_path_violation",
    # DS side: tool rule, peer aggregate formula, attempt/I3-REST, queue hint.
    "`tool_comparison_allowed: false`",
    "This is not called \"ABBA logic\"",
    "`summary.agg_output_tps`",
    "sum(completion_tokens) / common wall seconds",
    "`attempt_index`",
    "cascade",
    "`queue_slots`",
    "`--max-queue 2`",
)


def test_smart_run_doc_keeps_all_merged_markers():
    text = SMART_RUN_DOC.read_text(encoding="utf-8")
    missing = [marker for marker in REQUIRED_MARKERS if marker not in text]
    assert missing == [], (
        "docs/SMART-RUN.md lost merged markers (possible silent section "
        f"loss): {missing!r}"
    )
