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


def _slice_text(text: str, *, start_after: str | None = None, stop_before: str | None = None) -> tuple[str, str | None]:
    """Return (section, error) for one engine start (BBA-9 review fix).

    Optional window separators let the caller pass only the own start section.
    Without a window, the full text is parsed (and multi-start evidence stays
    ambiguous by design). If a marker is set but not found, return an explicit
    error so the caller does not silently evaluate the full file.
    """
    out = text
    if start_after:
        idx = out.find(start_after)
        if idx == -1:
            return "", f"start_after marker not found: {start_after!r}"
        out = out[idx + len(start_after):]
    if stop_before:
        idx = out.find(stop_before)
        if idx == -1:
            return "", f"stop_before marker not found: {stop_before!r}"
        out = out[:idx]
    return out, None


def _is_covers_diagnostic(line: str) -> bool:
    """UNCALIBRATED heuristic (no real O_DIRECT raw-log calibration; Kalibriersuche 2026-12-30 Null-Befund):
    known page-cache capacity diagnostic shape (not a loader decision) by 'available covers' substring."""
    return "available covers" in line.lower()


def _collect_evidence_lines(text: str) -> dict[str, list[str]]:
    """Return matching raw lines per evidence class (BBA-9)."""
    raw_lines = [raw.rstrip("\n").strip() for raw in text.splitlines() if raw.strip()]
    found: dict[str, list[str]] = {
        "loaded": [],
        "page_cache": [],          # 'using OS page cache' lines (all forms)
        "page_cache_plain": [],    # without 'available covers' (plain buffered decision)
        "page_cache_covers": [],   # with 'available covers' (diagnostic-shaped)
        "odirect": [],
        "ple_io": [],
    }
    for line in raw_lines:
        if _LOADED_RE.search(line):
            found["loaded"].append(line)
        if _PAGE_CACHE_RE.search(line):
            found["page_cache"].append(line)
            if _is_covers_diagnostic(line):
                found["page_cache_covers"].append(line)
            else:
                found["page_cache_plain"].append(line)
        if _ODIRECT_RE.search(line):
            found["odirect"].append(line)
        if _PLE_IO_RE.search(line):
            found["ple_io"].append(line)
    return found


def parse_load_evidence(
    text: str,
    *,
    start_after: str | None = None,
    stop_before: str | None = None,
) -> dict:
    """Parse load/IO-path evidence from an engine log section (BBA-9).

    Returns parser output only (no smart_schema change).  Fields are narrow by
    audit: loader_path is the real loader path evidence, serve_ple_io is the
    configured/effective ple-io mode - they are separate values and MUST NOT be
    conflated (serve flag "ple-io direct" is never O_DIRECT proof).

    Ambiguity: engine logs may contain multiple starts (prod+test).  Without a
    time window we cannot attribute a section to "our" start, so multiple load
    completions => loader_path "ambiguous".  The caller may pass optional
    start_after/stop_before markers to slice the own start section (BBA-9 review
    fix).  Conflicting loader modes in the same section are ambiguous with reason.

    Missing path evidence => "unknown" (never guessed as "direct").
    """
    section, slice_err = _slice_text(text, start_after=start_after, stop_before=stop_before)
    if slice_err is not None:
        # BBA-9 review fix (A1): marker miss must not silently parse full file.
        return {
            "loader_path": "ambiguous",
            "serve_ple_io": None,
            "loaded_gib": None,
            "load_seconds": None,
            "evidence_lines": [],
            "loader_path_reason": slice_err,
        }
    ev = _collect_evidence_lines(section)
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

    has_direct = len(ev["odirect"]) > 0
    has_plain_buffered = len(ev["page_cache_plain"]) > 0
    has_covers = len(ev["page_cache_covers"]) > 0
    load_count = len(ev["loaded"])

    # BBA-9 review fix (A2): "available covers" is a diagnostic ONLY when it
    # appears with O_DIRECT in the same start section AND there is no plain
    # buffered loader-decision line ("using OS page cache" without covers) in
    # that section. Otherwise treat covers as buffered evidence (conservative).
    covers_is_diagnostic = has_covers and has_direct and not has_plain_buffered
    has_buffered_decision = has_plain_buffered or (has_covers and not covers_is_diagnostic)
    has_cache_diagnostic = has_covers and covers_is_diagnostic

    # Ambiguous when multiple starts are present (no time window) or evidence conflicts.
    multiple_starts = load_count > 1
    # multiple O_DIRECT opens inside one start are one direct mode (multi-shard).
    # Multiple buffered loader-decision markers remain ambiguous without a window.
    conflicting = has_buffered_decision and has_direct
    repeated_buffered_decisions = (len(ev["page_cache_plain"]) > 1) or (
        has_covers and not covers_is_diagnostic and len(ev["page_cache_covers"]) > 1
    )

    loader_path_reason: str | None = None
    if multiple_starts or conflicting or repeated_buffered_decisions:
        loader_path = "ambiguous"
        if multiple_starts:
            loader_path_reason = "multiple loaded completions in section (no unambiguous start window)"
        elif conflicting:
            loader_path_reason = "conflicting loader decisions (buffered decision and O_DIRECT) in same section"
        else:
            loader_path_reason = "multiple buffered loader-decision markers in section (no unambiguous start window)"
    elif has_direct:
        loader_path = "direct"
        if has_cache_diagnostic:
            loader_path_reason = "O_DIRECT opens present; page-cache line is diagnostic (available-covers, UNCALIBRATED heuristic, no real O_DIRECT raw-log; Kalibriersuche 2026-12-30 Null-Befund), not a buffered loader decision"
    elif has_buffered_decision:
        loader_path = "buffered"
    else:
        loader_path = "unknown"  # missing line => unknown, never "direct"
        if has_covers and not has_direct:
            # covers-only without O_DIRECT and not treated as buffered decision? shouldn't happen
            loader_path_reason = "only page-cache diagnostic present (no loader decision, no O_DIRECT)"

    out = {
        "loader_path": loader_path,
        "serve_ple_io": serve_ple_io,
        "loaded_gib": loaded_gib,
        "load_seconds": load_seconds,
        "evidence_lines": evidence_lines,
    }
    if loader_path_reason is not None:
        out["loader_path_reason"] = loader_path_reason
    return out


def load_engine_log(path: str | Path) -> dict:
    return parse_engine_log(Path(path).read_text(errors="replace"),
                            source=str(path))
