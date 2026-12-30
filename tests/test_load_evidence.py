"""BBA-9: parse_load_evidence() - load/IO-path evidence (parser only).

Fixtures derive from bundles/memory/load-profiling-125s.md and the audit-named
recognition strings. The report quotes `loaded 41.7GiB 110.0s` and
`using OS page cache (117.4 GiB available covers 30.3 GiB read + 22.5 GiB host)`
literally; "O_DIRECT" is named by the audit/report as the direct marker but no
full raw log line is quoted in the report, so direct fixtures use the audit-named
"O_DIRECT" token plus the quoted loaded-format (numbers from report table). This
is a parser assumption, documented here (no invented log format beyond audit strings).
"""
from __future__ import annotations

from betterbench.engine_metrics import parse_engine_log, parse_load_evidence


# Quoted in load-profiling-125s.md (TP2 buffered VirtioFS case).
VIRTIOFS_BUFFERED = """\
2026-12-30T14:59:10Z engine: starting load
using OS page cache (117.4 GiB available covers 30.3 GiB read + 22.5 GiB host)
FileExpertSource ... buffered
loaded 41.7GiB 110.0s
"""

# Direct cases: report states "unbuffered/O_DIRECT" and gives loaded seconds/GiB.
# "O_DIRECT" is the audit-named recognition string; loaded line uses the quoted
# serve-log format with report-table numbers (parser assumption, see module docstring).
VIRTIOFS_DIRECT = """\
2026-12-30T15:33:33Z engine: starting load
open(O_DIRECT) FileExpertSource unbuffered
loaded 47.2GiB 41.7s
"""

EXT4_DIRECT = """\
2026-12-30T15:39:49Z engine: starting load
open(O_DIRECT) FileExpertSource unbuffered
loaded 47.2GiB 12.9s
"""


def test_virtiofs_buffered():
    ev = parse_load_evidence(VIRTIOFS_BUFFERED)
    assert ev["loader_path"] == "buffered"
    assert ev["loaded_gib"] == 41.7
    assert ev["load_seconds"] == 110.0
    assert any("using OS page cache" in line for line in ev["evidence_lines"])


def test_virtiofs_direct():
    ev = parse_load_evidence(VIRTIOFS_DIRECT)
    assert ev["loader_path"] == "direct"
    assert ev["loaded_gib"] == 47.2
    assert ev["load_seconds"] == 41.7
    assert any("O_DIRECT" in line for line in ev["evidence_lines"])


def test_ext4_direct():
    ev = parse_load_evidence(EXT4_DIRECT)
    assert ev["loader_path"] == "direct"
    assert ev["loaded_gib"] == 47.2
    assert ev["load_seconds"] == 12.9
    assert any("O_DIRECT" in line for line in ev["evidence_lines"])


def test_missing_line_is_unknown_not_direct():
    # Audit BBA-9: "Fehlt die Logzeile, ist der Pfad `unknown`, nicht `direct`."
    ev = parse_load_evidence("some unrelated log line\nstartup complete\n")
    assert ev["loader_path"] == "unknown"
    assert ev["loaded_gib"] is None
    assert ev["load_seconds"] is None
    assert ev["serve_ple_io"] is None
    assert ev["evidence_lines"] == []


def test_two_starts_ambiguous():
    # Audit BBA-9: "mehrere Starts ohne Zeitfenster ergeben `ambiguous`."
    two_starts = VIRTIOFS_BUFFERED + "\n" + EXT4_DIRECT
    ev = parse_load_evidence(two_starts)
    assert ev["loader_path"] == "ambiguous"


def test_ple_io_ram_and_buffered_loader_are_separate_values():
    # Audit BBA-9: "ple-io ram + buffered Loader als zwei getrennte Werte
    # (serve ple-io vs loader_path getrennt im Ergebnis)".
    # Also Hy41 feedback: serve flag != loader path, direct flag is never O_DIRECT proof.
    text = """\
--kv int8 --max-context 1048576 --ple-io ram --max-running 1
using OS page cache (117.4 GiB available covers 30.3 GiB read + 22.5 GiB host)
loaded 41.7GiB 110.0s
"""
    ev = parse_load_evidence(text)
    assert ev["loader_path"] == "buffered"
    assert ev["serve_ple_io"] == "ram"
    # serve flag ram must NOT be confused with loader path.


def test_ple_io_direct_flag_is_not_loader_path_proof():
    # Hy41-BBA2-FEEDBACK: ple_io direct darf NIE als O_DIRECT-Beweis gelten.
    text = """\
--ple-io direct --kv int8
loaded 47.2GiB 12.9s
"""
    ev = parse_load_evidence(text)
    assert ev["serve_ple_io"] == "direct"
    assert ev["loader_path"] == "unknown"  # no O_DIRECT/page-cache evidence line


def test_conflicting_path_markers_ambiguous():
    # Conflicting evidence without time window -> ambiguous (conservative).
    text = """\
using OS page cache (117.4 GiB available covers 30.3 GiB read + 22.5 GiB host)
open(O_DIRECT) something
loaded 41.7GiB 110.0s
"""
    ev = parse_load_evidence(text)
    assert ev["loader_path"] == "ambiguous"


def test_parse_engine_log_unchanged():
    # BBA-9 constraint: parse_engine_log() remains unchanged.
    text = "expert_hit_rate: 0.83\nple_rowcache_fill: 91%\n"
    out = parse_engine_log(text, source="x.log")
    assert out["expert_vram_hit_rate"] == 0.83
    assert out["ple_rowcache"]["fill"] == 0.91
    assert out["source"] == "x.log"
    assert out["status"] == "parsed"
