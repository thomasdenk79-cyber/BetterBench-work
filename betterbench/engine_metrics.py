"""Engine-internal metrics parsed from an engine log (Stufe A, (2)).

Expert-VRAM hit rate and PLE-RowCache fill/hit/miss are engine-internal:
an HTTP client cannot observe them.  They are filled only when a user
supplies ``--engine-log`` and the log actually contains the values;
otherwise every field stays None and the report says ``nicht geliefert``.
Nothing is derived from HTTP timings here.
"""
from __future__ import annotations

import re
from pathlib import Path

# Accept the spellings seen in engine summaries/logs.  Values are taken
# verbatim; a rate may be written ``0.83``, ``83%`` or ``83.0``.
_PATTERNS = {
    "expert_vram_hit_rate": [
        r"expert[_\- ]?(?:vram[_\- ]?)?hit[_\- ]?rate\s*[:=]\s*([0-9.]+)\s*%?",
        r"expert[_\- ]?hit[_\- ]?pct\s*[:=]\s*([0-9.]+)\s*%?",
        r"expert_hit_rate\s*[:=]\s*([0-9.]+)",
    ],
    "ple_rowcache_fill": [
        r"ple[_\- ]?rowcache[_\- ]?fill\s*[:=]\s*([0-9.]+)\s*%?",
        r"rowcache[_\- ]?fill\s*[:=]\s*([0-9.]+)\s*%?",
    ],
    "ple_rowcache_hit": [
        r"ple[_\- ]?rowcache[_\- ]?hit\s*[:=]\s*([0-9.]+)",
        r"rowcache[_\- ]?hit\s*[:=]\s*([0-9.]+)",
    ],
    "ple_rowcache_miss": [
        r"ple[_\- ]?rowcache[_\- ]?miss\s*[:=]\s*([0-9.]+)",
        r"rowcache[_\- ]?miss\s*[:=]\s*([0-9.]+)",
    ],
}


def _first(text: str, patterns: list[str]) -> float | None:
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def parse_engine_log(text: str, source: str | None = None) -> dict:
    """Parse engine-log text; missing values stay None (nicht geliefert)."""
    expert = _first(text, _PATTERNS["expert_vram_hit_rate"])
    if expert is not None and expert > 1.0:  # written as a percent
        expert = expert / 100.0
    fill = _first(text, _PATTERNS["ple_rowcache_fill"])
    if fill is not None and fill > 1.0:
        fill = fill / 100.0
    return {
        "expert_vram_hit_rate": expert,
        "expert_vram_hit_rate_definition": (
            "expert lookups served from VRAM / total expert lookups "
            "(as reported by the engine log)"),
        "ple_rowcache": {
            "fill": fill,
            "hit": _first(text, _PATTERNS["ple_rowcache_hit"]),
            "miss": _first(text, _PATTERNS["ple_rowcache_miss"]),
        },
        "source": source,
        "status": "parsed" if any(
            v is not None for v in (expert, fill)) or any(
            v is not None for v in (
                _first(text, _PATTERNS["ple_rowcache_hit"]),
                _first(text, _PATTERNS["ple_rowcache_miss"]))) else "nicht geliefert",
    }


def load_engine_log(path: str | Path) -> dict:
    return parse_engine_log(Path(path).read_text(errors="replace"),
                            source=str(path))
