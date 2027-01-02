"""Adversarial edge cases from the independent hard review of the
uncommitted diff vs fa0d1f2 (SOTA hard review, 2027-01-01).

Covers: degenerate power-gap markers (zero/negative/NaN/Inf/unparseable),
_merged_intervals union algebra, _saved_power_groups clock-domain guard with
NaN, single-source usefulness in report tables (fixture source, refusal
event), explicit provenance argument fallback, power-attach sidecar naming
with --out, _SignalStop wait semantics, a series that ends on a gap marker,
and _atomic_write_bundle staging-failure guarantees.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

from betterbench import b4_report, cli, fairness, power, power_sidecar
from betterbench.report import render_markdown

ROOT = Path(__file__).resolve().parents[1]


# --- 1. Degenerate gap markers are honest and never crash the parser ------- #

def test_parse_power_csv_degenerate_gap_markers_are_honest_and_json_safe():
    base = ("2026-01-01T00:00:00Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n"
            "2026-01-01T00:00:01Z, 0, GPU-A, 95, 1800, 200.0, 60, 9000\n")
    bad = (base
           + "INVALID_POWER_GAP, 2026-01-01T00:00:02Z, gap_s=0\n"
           + "INVALID_POWER_GAP, 2026-01-01T00:00:02Z, gap_s=-5\n"
           + "INVALID_POWER_GAP, 2026-01-01T00:00:02Z, gap_s=nan\n"
           + "INVALID_POWER_GAP, 2026-01-01T00:00:02Z, gap_s=inf\n"
           + "INVALID_POWER_GAP, 2026-01-01T00:00:02Z, gap_s=abc\n"
           + "INVALID_POWER_GAP, not-a-time, gap_s=3\n")
    series = power.parse_power_csv(bad)
    # Every marker is counted; degenerate gap_s values are nulled, never used.
    assert series["invalid_power_gap_count"] == 6
    markers = series["power_gaps"]
    assert len(markers) == 6
    # The first five markers carry a valid timestamp but invalid gap_s.
    bad_gaps = [g for g in markers if g["t_epoch_s"] is not None]
    assert len(bad_gaps) == 5
    assert all(g["gap_s"] is None for g in bad_gaps)
    # The unparseable-timestamp marker is preserved honestly with t=None and
    # produces no gap interval even if its declared gap_s was positive.
    bad_ts = [g for g in markers if g["t_epoch_s"] is None]
    assert len(bad_ts) == 1 and bad_ts[0]["gap_s"] == pytest.approx(3.0)
    assert power._gap_intervals(series) == []
    json.dumps(series, allow_nan=False)


def test_merged_intervals_drops_degenerate_nonfinite_and_merges_touching():
    assert power._merged_intervals([
        (1.0, 2.0), (2.0, 3.0), (0.5, 1.0),      # touching/overlapping
        (5.0, 5.0),                              # zero length dropped
        (float("nan"), 3.0),                     # non-finite dropped
        (3.0, 2.0),                              # inverted dropped
    ]) == [(0.5, 3.0)]
    assert power._merged_intervals([]) == []
    # Overlap sum over merged intervals never double-counts.
    merged = power._merged_intervals([(1.0, 3.0), (2.0, 5.0), (2.5, 3.5)])
    assert merged == [(1.0, 5.0)]
    assert power._interval_overlap(0.0, 6.0, merged) == pytest.approx(4.0)


# --- 2. Clock-domain guard with NaN/invalid inputs -------------------------- #

def test_saved_power_groups_rejects_nan_origin_and_invalid_fields():
    doc = {
        "power_energy": {"total": {"start": None, "end": None,
                                    "tokens": None, "token_basis": None}},
        "run": {"wall_offset_s": 1000.0,
                "wall_origin_monotonic_s": float("nan"),
                "wall_start": 1.0, "wall_end": 9.0},
    }
    groups = cli._saved_power_groups(doc)
    # A NaN origin declaration is not a domain declaration: no epoch mapping.
    assert groups["total"]["start"] is None
    assert groups["total"]["end"] is None

    # Negative offset and non-numeric wall fields stay null too.
    doc["run"] = {"wall_offset_s": -1.0, "wall_origin_monotonic_s": 50.0,
                  "wall_start": "1.0", "wall_end": None}
    groups = cli._saved_power_groups(doc)
    assert groups["total"]["start"] is None
    assert groups["total"]["end"] is None


# --- 3. One normalized usefulness source in the report tables --------------- #

def _minimal_doc(measurement: dict, events: list) -> dict:
    return {"schema": "smart-run/1", "status": "complete",
            "run": {"model": "m-sota", "endpoint": "http://127.0.0.1:1/v1"},
            "events": events, "measurements": [measurement], "sessions": []}


def _measurement(**over) -> dict:
    m = {"agent_id": "A1", "session_id": "S-A1", "kind": "productive",
         "category": "prose", "stage": "prose", "turn_kind": "productive",
         "turn": 1, "cycle": 1, "block": 1, "block_id": "prose",
         "prompt_tokens": 10, "completion_tokens": 20,
         "status": "ok", "finish_reason": "stop",
         "context_off_target": False, "postflight_headroom_ok": True,
         "quality_verified": True,
         "quality_verified_source": "captured_model_text",
         "excluded_from_aggregates": False}
    m.update(over)
    return m


def test_usefulness_single_source_fixture_source_and_refusal_event():
    # OC-Q-02: a fixture source never verifies on a live document.
    doc = _minimal_doc(_measurement(quality_verified_source="fixture"), [])
    fair = fairness.fairness_summary(doc)
    assert fair["useful_completions_total"] == 0
    md = render_markdown(doc, detail="full")
    assert "- useful_completions=0" in md
    assert "non-live source 'fixture'" in md
    assert "quality_verified true with non-live source" in md

    # A refusal event makes the turn not useful everywhere, tables included.
    doc2 = _minimal_doc(_measurement(), [
        {"seq": 0, "event": "run_started", "t_ns": 0},
        {"seq": 1, "event": "refusal", "agent_id": "A1", "t_ns": 1},
    ])
    fair2 = fairness.fairness_summary(doc2)
    assert fair2["useful_completions_total"] == 0
    md2 = render_markdown(doc2, detail="full")
    assert "- useful_completions=0" in md2
    assert "refusal event for this agent/session" in md2
    assert "| A1 |" in md2


# --- 4. Explicit provenance argument honours the documented fallback -------- #

def test_render_provenance_argument_non_dict_falls_back_to_sibling(tmp_path):
    doc = {"run": {"model": "m-sota"}}
    md_none = render_markdown(doc, detail="full")
    md_list = render_markdown(doc, detail="full", provenance=[1, 2])
    assert md_list == md_none
    # A dict is used verbatim (no disk read, no source_path needed).
    md_prov = render_markdown(doc, detail="full",
                              provenance={"model": "prov-m"})
    assert md_prov != md_none


# --- 5. power-attach sidecar naming with --out ------------------------------ #

def _csv(start: float = 1000.0, seconds: int = 8) -> str:
    lines = []
    for i in range(seconds):
        ts = f"2026-01-01T00:00:{i:02d}Z"
        lines.append(f"{ts}, 0, GPU-A, 95, 1800, 400.0, 60, 9000")
    return "\n".join(lines) + "\n"


def test_power_attach_names_sidecar_after_out_when_src_sidecar_is_name_specific(
        tmp_path):
    src = tmp_path / "report.json"
    src.write_text(json.dumps({
        "schema": "smart-run/1", "status": "complete",
        "run": {"model": "m-sota"}, "events": [], "measurements": [],
        "sessions": [], "power_energy": {}}), encoding="utf-8")
    # Source carries the name-specific sidecar -> the updated out sidecar must
    # keep the same naming convention (not with_suffix on a .json stem).
    src_sidecar = tmp_path / "report.json.provenance.json"
    src_sidecar.write_text(
        json.dumps({"model": "m-sota", "power_log_path": None}),
        encoding="utf-8")
    src_sidecar_before = src_sidecar.read_bytes()
    csv = tmp_path / "power.csv"
    csv.write_text(_csv(), encoding="utf-8")
    out = tmp_path / "attached.json"
    cli.main(["power-attach", str(src), "--power-log", str(csv),
              "--out", str(out), "--no-update-check"])
    sidecar = tmp_path / "attached.json.provenance.json"
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text(encoding="utf-8"))["power_log_path"] \
        == str(csv)
    assert not (tmp_path / "attached.provenance.json").exists()
    # The source report and its sidecar must stay byte-identical (out != src);
    # only the new out sidecar receives power_log_path.
    assert src_sidecar.read_bytes() == src_sidecar_before
    assert json.loads(src_sidecar.read_text(encoding="utf-8"))["power_log_path"] is None


def test_power_attach_without_provenance_writes_no_sidecar(tmp_path):
    src = tmp_path / "report.json"
    src.write_text(json.dumps({
        "schema": "smart-run/1", "status": "complete",
        "run": {"model": "m-sota"}, "events": [], "measurements": [],
        "sessions": [], "power_energy": {}}), encoding="utf-8")
    csv = tmp_path / "power.csv"
    csv.write_text(_csv(), encoding="utf-8")
    cli.main(["power-attach", str(src), "--power-log", str(csv),
              "--no-update-check"])
    assert not (tmp_path / "report.provenance.json").exists()
    assert not (tmp_path / "report.json.provenance.json").exists()


# --- 6. _SignalStop wait semantics ------------------------------------------ #

def test_signal_stop_wait_semantics():
    stop = power_sidecar._SignalStop()
    assert stop.wait(0.0) is False          # already expired
    t0 = time.monotonic()
    assert stop.wait(0.05) is False
    assert time.monotonic() - t0 >= 0.04    # actually waited, not busy-spun
    stop.set()
    assert stop.is_set()
    assert stop.wait(0.0) is True           # set wins over expired timeout
    assert stop.wait(None) is True          # set wins over infinite wait


def test_signal_stop_set_from_another_thread_unblocks_wait():
    import threading
    stop = power_sidecar._SignalStop()
    out = []
    t = threading.Thread(target=lambda: out.append(stop.wait(5.0)))
    t.start()
    time.sleep(0.02)
    t0 = time.monotonic()
    stop.set()
    t.join(timeout=1.0)
    assert out == [True]
    assert time.monotonic() - t0 < 1.0      # unblocked promptly, no lock wait


# --- 7. A series that ends on a gap marker parses cleanly ------------------- #

def test_sidecar_series_ending_with_gap_marker_parses_cleanly(tmp_path):
    # Stub always times out after the first sample: the CSV must end on an
    # honest gap marker and parse without errors.
    counter = tmp_path / "count"
    stub = tmp_path / "nvidia-smi-adv"
    stub.write_text(
        "#!" + sys.executable + "\n"
        "import os, time\n"
        "from pathlib import Path\n"
        "c = Path(os.environ['FAKE_COUNT'])\n"
        "n = int(c.read_text()) if c.exists() else 0\n"
        "c.write_text(str(n + 1))\n"
        "if n >= 1:\n"
        "    time.sleep(10)\n"
        "print('0, GPU-A, 95, 1800, 400.0, 60, 9000')\n",
        encoding="utf-8")
    stub.chmod(0o755)
    out = tmp_path / "tail-gap.csv"
    import os
    env = {**os.environ, "FAKE_COUNT": str(counter)}
    saved = os.environ.get("FAKE_COUNT")
    os.environ["FAKE_COUNT"] = str(counter)
    try:
        summary = power_sidecar.run_sidecar(
            uuids=["GPU-A"], out=out, interval=0.05, duration=0.06,
            nvidia_smi=str(stub), query_timeout=6.0, max_retries=2)
    finally:
        if saved is None:
            os.environ.pop("FAKE_COUNT", None)
        else:
            os.environ["FAKE_COUNT"] = saved
    assert summary["failed_queries"] >= 1
    text = out.read_text(encoding="utf-8")
    assert "INVALID_POWER_GAP" in text
    series = power.parse_power_csv(text)
    assert series["available"] is True
    json.dumps(series, allow_nan=False)
    # Every gap interval is finite and ordered; no NaN leaks into energy.
    for gs, ge in power._gap_intervals(series):
        assert ge > gs


# --- 8. _atomic_write_bundle staging guarantees ------------------------------ #

def test_atomic_write_bundle_staging_failure_leaves_inputs_and_no_temps(
        tmp_path):
    doc_path = tmp_path / "doc.json"
    md_path = tmp_path / "doc.md"
    doc_path.write_text("OLD-DOC", encoding="utf-8")
    md_path.write_text("OLD-MD", encoding="utf-8")
    # Second artifact's directory is read-only -> staging fails mid-bundle.
    ro = tmp_path / "ro"
    ro.mkdir()
    blocked = ro / "blocked.md"
    os.chmod(ro, 0o555)
    try:
        with pytest.raises(OSError):
            cli._atomic_write_bundle([(doc_path, "NEW-DOC"),
                                      (blocked, "NEW-MD")])
    finally:
        os.chmod(ro, 0o755)
    assert doc_path.read_text(encoding="utf-8") == "OLD-DOC"
    assert md_path.read_text(encoding="utf-8") == "OLD-MD"
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(ro.glob("*.tmp"))


# --- 9. P1-7 loop-forever GIF control: real button + static-first + motion --- #

def _gif_results():
    from betterbench import power
    rows = []
    for i in range(8):
        ts = f"2026-01-01T00:00:{i:02d}Z"
        rows.append(f"{ts}, 0, GPU-A, 95, 1800, 400.0, 60, 9000")
    series = power.parse_power_csv("\n".join(rows) + "\n")
    return {
        "schema": 4, "schema_version": 4, "corpus_version": "1.0",
        "env": {"model": "m", "endpoint": "http://127.0.0.1:1/v1",
                "timestamp": "2026-12-31T13:00:00Z", "revision": "b8f8682",
                "corpus_hash": "a" * 64},
        "config": {"unique_nonce": True, "warmup": 2, "greedy": True},
        "single_stream": {"prose": [{
            "ok": True, "category": "prose", "ttft_ms": 40.0,
            "decode_tps": 85.0, "pp_tps": 200.0, "decode_wall_ms": 1000.0,
            "completion_tokens": 85, "n_chunks": 85,
            "update_gaps_ms": [10.0] * 84, "finish_reason": "length"}]},
        "prefill": [], "status": "complete",
        "power_series": series,
        "power_energy": {"available": True, "stages": {}},
    }


def test_gif_pause_button_rendered(tmp_path):
    from betterbench import b4_report
    from betterbench.html_report import render_html

    # Static first frame is the HTML src (works with JS disabled); animated
    # bytes live only in data-bb-gif-animated for opt-in swap.
    html = b4_report._gif_figure_html(
        "g1", "Anim", "Alt", (b"ANIM-GIF", b"STATIC-GIF", 1.0), "note")
    img = re.search(r'<img[^>]*\bid="g1"[^>]*>', html)
    assert img, html
    tag = img.group(0)
    src = re.search(r'\bsrc="([^"]+)"', tag).group(1)
    static = re.search(r'data-bb-gif-static="([^"]+)"', tag).group(1)
    animated = re.search(r'data-bb-gif-animated="([^"]+)"', tag).group(1)
    assert src == static
    assert src != animated
    assert base64.b64decode(src.split(",", 1)[1]) == b"STATIC-GIF"
    assert base64.b64decode(animated.split(",", 1)[1]) == b"ANIM-GIF"

    # Visible control initially offers Play, aria-pressed=false and an
    # accessible label; the target is at least 24x24 px.
    btn = re.search(
        r'<button[^>]*\bdata-bb-gif-toggle="g1"[^>]*>([^<]*)</button>', html)
    assert btn, html
    btn_tag, label = btn.group(0), btn.group(1).strip()
    assert label == "Play"
    assert 'aria-pressed="false"' in btn_tag
    assert re.search(r'aria-label="[^"]*(?:[Pp]lay|animation)[^"]*"', btn_tag)
    sizes = dict((k, int(v)) for k, v in
                 re.findall(r'min-(width|height)\s*:\s*(\d+)px', btn_tag))
    if sizes:
        assert sizes.get("width", 0) >= 24
        assert sizes.get("height", 0) >= 24
    else:
        css = render_html(_gif_results())
        assert re.search(r'\.gif-motion-control\s*\{[^}]*min-width:\s*(?:2[4-9]|[3-9]\d)px',
                         css)
        assert re.search(r'\.gif-motion-control\s*\{[^}]*min-height:\s*(?:2[4-9]|[3-9]\d)px',
                         css)

    # A real rendered report with a loop-forever watt GIF contains the button
    # paired with the image (not just a CSS/JS class name).
    page = render_html(_gif_results())
    assert page.count('class="b4-gif"') >= 1
    assert page.count('class="gif-motion-control"') >= page.count('class="b4-gif"')
    assert 'data-bb-gif-toggle="' in page
    assert '>Play</button>' in page
    assert 'aria-pressed="false"' in page
    assert re.search(r'@media\s*\(prefers-reduced-motion:\s*reduce\)', page)
    assert ".b4-motion-note" in page and "display:block" in page
    assert 'data-bb-gif-static' in page
    # Reduced-motion media query and the JS motion guard both exist; no
    # unconditional swap to the animated frame on initial load.
    assert "reducedMotion" in page
    assert not re.search(r'\bimg\.src\s*=\s*img\.dataset\.bbGifAnimated\s*;', page)


def test_power_csv_rejects_negative_and_nonfinite_watts():
    from betterbench import power
    base = ("2026-01-01T00:00:00Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n"
            "2026-01-01T00:00:01Z, 0, GPU-A, 95, 1800, 400.0, 60, 9000\n")
    bad = (base
           + "2026-01-01T00:00:02Z, 0, GPU-A, 95, 1800, -400.0, 60, 9000\n"
           + "2026-01-01T00:00:03Z, 0, GPU-A, 95, 1800, nan, 60, 9000\n"
           + "2026-01-01T00:00:04Z, 0, GPU-A, 95, 1800, inf, 60, 9000\n"
           + "2026-01-01T00:00:05Z, 0, GPU-A, 95, 1800, -1, 60, 9000\n")
    series = power.parse_power_csv(bad)
    assert series["available"] is True
    assert series["rows_skipped"] == 4
    watts = [s["power_w"] for g in series["gpus"].values()
             for s in g["samples"]]
    assert watts == [400.0, 400.0]
    assert series["min_w"] >= 0
    t0 = series["t0_epoch_s"]
    win = power.energy_windows(series, {
        "full": {"start": t0, "end": t0 + 1.0}})["full"]
    assert win["energy_j"] == pytest.approx(400.0)
    assert win["energy_j"] >= 0
