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


# BBA-9: load/IO-path evidence (parser only, no engine/GPU/SSH).
# Audit strings: "loaded … GiB … s", "using OS page cache", "O_DIRECT",
# effektives "ple-io".  The profiling report (load-profiling-125s.md) quotes
# "loaded 41.7GiB 110.0s" and "using OS page cache (...)" as real examples;
# "O_DIRECT" is named but not quoted as a full log line there -> parser accepts
# the literal string "O_DIRECT" (audit-named recognition string).  No invented
# log format beyond these anchor strings.
_LOADED_RE = re.compile(
    r"loaded\s+([0-9]+(?:\.[0-9]+)?)\s*GiB\s+([0-9]+(?:\.[0-9]+)?)\s*s\b",
    re.IGNORECASE,
)
_PAGE_CACHE_RE = re.compile(r"using OS page cache", re.IGNORECASE)
_ODIRECT_RE = re.compile(r"\bO_DIRECT\b")
# "effektives ple-io" / serve flag.  We capture the mode token after ple-io/ple_io.
# Parser assumption (report shows flag form "--ple-io ram"; audit names
# "effektives ple-io"): accept `ple-io <mode>`, `ple_io=<mode>`, `--ple-io <mode>`.
_PLE_IO_RE = re.compile(
    r"(?:effective\s+)?ple[-_]io(?:\s*[:=]\s*|\s+)([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)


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


def _collect_evidence_lines(text: str) -> dict[str, list[str]]:
    """Return matching raw lines per evidence class (BBA-9)."""
    found: dict[str, list[str]] = {
        "loaded": [],
        "page_cache": [],
        "odirect": [],
        "ple_io": [],
    }
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if _LOADED_RE.search(line):
            found["loaded"].append(line.strip())
        if _PAGE_CACHE_RE.search(line):
            found["page_cache"].append(line.strip())
        if _ODIRECT_RE.search(line):
            found["odirect"].append(line.strip())
        if _PLE_IO_RE.search(line):
            found["ple_io"].append(line.strip())
    return found


def parse_load_evidence(text: str) -> dict:
    """Parse load/IO-path evidence from an engine log section (BBA-9).

    Returns parser output only (no smart_schema change).  Fields are narrow by
    audit: loader_path is the real loader path evidence, serve_ple_io is the
    configured/effective ple-io mode - they are separate values and MUST NOT be
    conflated (serve flag "ple-io direct" is never O_DIRECT proof).

    Ambiguity: engine logs may contain multiple starts (prod+test).  Without a
    time window we cannot attribute a section to "our" start, so multiple load
    completions or conflicting path evidence => loader_path "ambiguous".
    Missing path evidence => "unknown" (never guessed as "direct").
    """
    ev = _collect_evidence_lines(text)
    evidence_lines: list[str] = []
    for key in ("loaded", "page_cache", "odirect", "ple_io"):
        evidence_lines.extend(ev[key])

    # serve/effective ple-io (config flag) - independent from loader path.
    serve_ple_io: str | None = None
    if ev["ple_io"]:
        # take the last explicit ple-io value; keeps parser deterministic.
        m = None
        for line in ev["ple_io"]:
            m = _PLE_IO_RE.search(line)
        if m:
            serve_ple_io = m.group(1).lower()

    loaded_gib: float | None = None
    load_seconds: float | None = None
    if ev["loaded"]:
        last = _LOADED_RE.search(ev["loaded"][-1])
        if last:
            loaded_gib = float(last.group(1))
            load_seconds = float(last.group(2))

    has_buffered = len(ev["page_cache"]) > 0
    has_direct = len(ev["odirect"]) > 0
    load_count = len(ev["loaded"])

    # Ambiguous when multiple starts are present (no time window) or evidence conflicts.
    multiple_starts = load_count > 1
    conflicting = has_buffered and has_direct
    # Also ambiguous if path markers repeat in a way that implies multiple sections:
    # >1 buffered markers or >1 O_DIRECT markers without a time window is treated as
    # multiple-start evidence (conservative; audit: "mehrere Starts ... ambiguous").
    repeated_path_markers = len(ev["page_cache"]) > 1 or len(ev["odirect"]) > 1

    if multiple_starts or conflicting or repeated_path_markers:
        loader_path = "ambiguous"
    elif has_buffered:
        loader_path = "buffered"
    elif has_direct:
        loader_path = "direct"
    else:
        loader_path = "unknown"  # missing line => unknown, never "direct"

    return {
        "loader_path": loader_path,
        "serve_ple_io": serve_ple_io,
        "loaded_gib": loaded_gib,
        "load_seconds": load_seconds,
        "evidence_lines": evidence_lines,
    }


def load_engine_log(path: str | Path) -> dict:
    return parse_engine_log(Path(path).read_text(errors="replace"),
                            source=str(path))
