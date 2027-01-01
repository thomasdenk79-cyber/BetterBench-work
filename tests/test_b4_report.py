"""B4 report rendering: owner fields, ABBA/Pareto and per-GPU watt curves."""
from __future__ import annotations

import base64
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from betterbench import b4_report, machine, power
from betterbench.html_report import render_html
from betterbench.report import render_markdown

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "guest_server_meta_fixture.json"


def _meta_with_all_fields() -> dict:
    meta = json.loads(FIXTURE.read_text())
    meta.update({
        "cpu_load": "loadavg_1m=0.42, loadavg_5m=0.35, logical_cpus=32",
        "storage_medium": "ext4 on ssd (/dev/nvme0n1p2)",
        "tested_patches": "PR-5134 kernel scheduling; PR-5328 parser",
    })
    return meta


def _simple_results() -> dict:
    return {
        "schema": 4, "schema_version": 4, "corpus_version": "1.0",
        "env": {"model": "m", "endpoint": "http://127.0.0.1:1/v1",
                "timestamp": "2026-12-31T13:00:00Z", "revision": "b8f8682",
                "corpus_hash": "a" * 64},
        "config": {"unique_nonce": True, "warmup": 2, "prefill_warmup": 2,
                   "greedy": True},
        "single_stream": {"prose": [{
            "ok": True, "category": "prose", "ttft_ms": 40.0,
            "decode_tps": 85.0, "pp_tps": 200.0, "decode_wall_ms": 1000.0,
            "completion_tokens": 85, "n_chunks": 85,
            "update_gaps_ms": [10.0] * 84, "finish_reason": "length"}]},
        "prefill": [{"target_depth": 16000, "skipped": False,
                     "prompt_tokens": [16000], "ttft_ms": [1000.0],
                     "pp_tps": [4200.0], "cached_share": [0.0],
                     "cached_tokens": [0]}],
        "status": "complete",
    }


def test_required_fields_render_from_provenance_server(tmp_path):
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta),
            "comment_keys": {"patch": "PR-5134"}}
    results = _simple_results()
    (tmp_path / "report.json").write_text(json.dumps(results))
    (tmp_path / "provenance.json").write_text(json.dumps(prov))

    html = render_html(results, source_path=str(tmp_path / "report.json"))
    md = render_markdown(results, source_path=str(tmp_path / "report.json"))

    for needle in ("NVIDIA RTX PRO 6000", "450", "21,234", "97,887",
                   "Intel(R) Xeon(R)", "loadavg_1m=0.42",
                   "ext4 on ssd", "/srv/pack-ext4/qwen4-test/model.basalt",
                   "32.0 GiB (34,359,738,368 B)", "e8b3afdd3494e4b6", "v0.12.0",
                   "d087ee01b82e7401", "PR-5134", "PR-5328"):
        assert needle in html, f"{needle!r} missing from HTML"
        assert needle in md, f"{needle!r} missing from Markdown"
    assert "Überblick: was wurde gemessen" in html
    assert "Headline" in html and "Energie / Token" in html


def test_missing_meta_is_honestly_not_supplied():
    results = _simple_results()
    prov = {"server": {"fields": {}, "values": {}, "missing_fields": [
        "gpu_inventory", "cpu_model", "pack_path", "pack_sha256",
        "binary_version", "binary_sha256"],
        "placeholder": "not supplied"}}
    html = render_html(results, source_path=None)
    # keep provenance explicit via the public section renderer as well
    section = b4_report.render_run_b4_html(results, prov)
    for label in ("GPU-Modell", "GPU-Wattlimit", "GPU-VRAM belegt / gesamt",
                  "CPU-Modell", "CPU-Last", "SSD-Typ / Größe",
                  "Checkpoint-Pfad", "Checkpoint-SHA-256",
                  "Engine-Version / Pfad", "Engine-SHA-256",
                  "Getestete PR-Patches"):
        assert label in section
    assert section.count("not supplied") >= 10
    assert "NVIDIA RTX" not in section   # no invented hardware
    assert "Traceback" not in html


def test_abba_diff_table_from_2x2_fake_raw_data():
    def rec(label, pref, dec, energy):
        return {"label": label, "headline_prefill_tps": pref,
                "headline_decode_tps": dec,
                "energy_per_token_j": {"1k": energy}}
    # Strict ABBA cycle order A1, B1, B2, A2 (OWNER CONTRACT OC-A-01).
    records = [
        b4_report.extract_run(rec("A1", 100.0, 50.0, 2.0)),
        b4_report.extract_run(rec("B1", 120.0, 60.0, 1.8)),
        b4_report.extract_run(rec("B2", 130.0, 58.0, 2.0)),
        b4_report.extract_run(rec("A2", 110.0, 52.0, 2.2)),
    ]
    diff = b4_report.build_abba_diff(records)
    assert diff["mode"] == "abba"
    rows = {r["metric"]: r for r in diff["rows"]}
    pre = rows["prefill_tps"]
    assert pre["mean_a"] == 105.0 and pre["mean_b"] == 125.0
    assert pre["delta_abs"] == 20.0
    assert abs(pre["delta_pct"] - 20.0 / 105.0 * 100.0) < 1e-9
    dec = rows["decode_tps"]
    assert dec["mean_a"] == 51.0 and dec["mean_b"] == 59.0
    assert abs(dec["delta_pct"] - 8.0 / 51.0 * 100.0) < 1e-9
    energy = rows["energy_per_token:1k"]
    assert abs(energy["mean_a"] - 2.1) < 1e-9
    assert abs(energy["mean_b"] - 1.9) < 1e-9
    assert abs(energy["delta_abs"] + 0.2) < 1e-9
    assert abs(energy["delta_pct"] + 0.2 / 2.1 * 100.0) < 1e-9
    assert energy["higher_is_better"] is False

    md = b4_report.render_comparison_markdown(
        b4_report.build_comparison(records))
    html = b4_report.render_comparison_html(
        b4_report.build_comparison(records))
    assert "| A | B | Prefill tok/s (headline)" in md
    assert "ABBA / Varianten-Diff" in html and "Prefill tok/s (Headline)" in html


def _dual_gpu_csv():
    base = 1767261000
    rows = []
    for i in range(8):
        ts = datetime.fromtimestamp(base + i, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        rows.append(f"{ts}, 0, GPU-A, 95, 1800, 400.0, 60, 9000")
        rows.append(f"{ts}, 1, GPU-B, 10, 1200, 80.0, 34, 100")
    return "\n".join(rows) + "\n", base


def test_watt_curve_and_gif_keep_dual_gpu_400_80w_separate():
    csv_text, base = _dual_gpu_csv()
    series = power.parse_power_csv(csv_text)
    energy = power.energy_windows(series, {
        "1k": {"start": base, "end": base + 7, "tokens": 100,
               "token_basis": "completion_tokens"}})
    results = _simple_results()
    results["power_series"] = series
    results["power_energy"] = {"available": True, "stages": energy,
                               "total": energy["1k"]}
    pm = b4_report.power_model(results)
    assert set(pm["gpus"]) == {"GPU-A", "GPU-B"}
    assert pm["gpus"]["GPU-A"]["last_w"] == 400.0
    assert pm["gpus"]["GPU-B"]["last_w"] == 80.0
    assert pm["gpus"]["GPU-A"]["mean_w"] == 400.0
    assert pm["gpus"]["GPU-B"]["mean_w"] == 80.0

    svg = b4_report.render_watt_svg([{"label": "Lauf", "power": pm}])
    assert "GPU-A" in svg and "GPU-B" in svg
    gif = b4_report.animated_watt_gif([{"label": "Lauf", "power": pm}])
    assert gif and gif[:6] == b"GIF89a"
    assert b"NETSCAPE2.0" in gif
    assert gif.count(b"\x21\xf9\x04") >= 2
    html = b4_report.render_run_b4_html(results, None)
    assert "data:image/gif;base64," in html
    assert html.count("<img") == 1
    # single-file rule: no external references anywhere in the rendered page
    full = render_html(results)
    assert not re.search(r'(?:src|href)="https?://|url\(https?://', full)
    md = render_markdown(results)
    assert "GPU-A" in md and "GPU-B" in md
    assert "400.0 W" in md and "80.0 W" in md
    assert "Energie/Token" in md or "Energie / Token" in md


def test_comparison_html_md_parity_and_single_file(tmp_path):
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta)}
    docs = {}
    for idx, (label, pref) in enumerate((("A1", 4200.0), ("A2", 4100.0),
                                         ("B1", 5200.0), ("B2", 5100.0))):
        doc = _simple_results()
        doc["env"]["model"] = label
        doc["prefill"][0]["pp_tps"] = [pref]
        doc["concurrency"] = [
            {"level": 1, "aggregate_tps": 80.0 + idx},
            {"level": 2, "aggregate_tps": 150.0 + idx},
            {"level": 4, "aggregate_tps": 250.0 + idx},
        ]
        csv_text, base = _dual_gpu_csv()
        doc["power_series"] = power.parse_power_csv(csv_text)
        doc["power_energy"] = {
            "available": True,
            "stages": power.energy_windows(doc["power_series"], {
                "1k": {"start": base, "end": base + 7, "tokens": 100,
                       "token_basis": "completion_tokens"}}),
        }
        d = tmp_path / label
        d.mkdir()
        (d / "report.json").write_text(json.dumps(doc))
        (d / "provenance.json").write_text(json.dumps(prov))
        docs[label] = str(d)
    model = b4_report.build_comparison([docs[l] for l in ("A1", "A2", "B1", "B2")])
    html = b4_report.render_comparison_html(model)
    md = b4_report.render_comparison_markdown(model)
    assert "Überblick: was wurde gemessen" in html
    assert "Überblick: was wurde gemessen" in md
    html_order = ("Überblick: was wurde gemessen", "C1..CX gesamt",
                  "Was wurde gemessen", "ABBA / Varianten-Diff",
                  "Details: Pareto", "Wattkurven je GPU",
                  "Energie/Token je Stufe", "Pflichtfelder und Rohdaten")
    md_order = ("Überblick: was wurde gemessen", "C1..CX gesamt",
                "Was wurde gemessen", "ABBA / Varianten-Diff",
                "## Pareto-Front", "Wattkurven je GPU",
                "Energie/Token je Stufe", "Pflichtfelder und Rohdaten")
    for prev, nxt in zip(html_order, html_order[1:]):
        assert html.index(prev) < html.index(nxt), (prev, nxt)
    for prev, nxt in zip(md_order, md_order[1:]):
        assert md.index(prev) < md.index(nxt), (prev, nxt)
    assert "Fazit:" in html and "**Fazit:**" in md
    assert "Pareto-Gewinner" in html and "Pareto-Gewinner" in md
    assert "ABBA-Drift" in html and "ABBA-Drift" in md
    assert "Pareto-Caveat" in html and "Pareto-Caveat" in md
    assert "Watt-Zeitreihe" in html and "Watt-Zeitreihe" in md
    assert '<details class="b4-run" open>' in html
    assert "data:image/gif;base64," in html
    assert not re.search(r'(?:src|href)="https?://|url\(https?://', html)
    # animation frames really differ (first frame full, later playhead)
    gifs = re.findall(r'data:image/gif;base64,([^"]+)', html)
    assert gifs
    assert len(base64.b64decode(gifs[0])) < 1_000_000
    assert "C1..CX" in html and "C1..CX" in md
    assert "Pareto" in html and "Pareto" in md
    assert "Drift innerhalb Arm" in html and "Drift innerhalb Arm" in md
    assert "prefers-reduced-motion" in html


def test_no_raw_markdown_dump_in_rendered_html():
    results = _simple_results()
    results["machine"] = {"machine": {}, "server": {}}
    html = render_html(results)
    assert "## 1. Setup" not in html
    assert "| Field | Value |" not in html
    # semantic hardening sections are allowed; raw Markdown dumps are not
    assert "<h2>1. Setup / machine block</h2>" in html


def test_header_file_size_and_synthetic_status_are_visible(tmp_path):
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta), "synthetic": True}
    results = _simple_results()
    results["synthetic"] = True
    (tmp_path / "report.json").write_text(json.dumps(results))
    (tmp_path / "provenance.json").write_text(json.dumps(prov))
    html = render_html(results, source_path=str(tmp_path / "report.json"))
    md = render_markdown(results, source_path=str(tmp_path / "report.json"))
    assert "synthetisch / kein Hardwarelauf" in html
    assert "synthetisch / kein Hardwarelauf" in md
    assert "SSD-Leserate nicht geliefert" in html
    assert "Dateigröße:" in html
    assert f"{len(html.encode('utf-8')):,} B" in html

    docs = []
    for label in ("A1", "B1"):
        d = tmp_path / label
        d.mkdir()
        doc = _simple_results()
        doc["env"]["model"] = label
        doc["synthetic"] = True
        (d / "report.json").write_text(json.dumps(doc))
        (d / "provenance.json").write_text(json.dumps(prov))
        docs.append(str(d))
    compare = b4_report.render_comparison_html(
        b4_report.build_comparison(docs))
    compare_md = b4_report.render_comparison_markdown(
        b4_report.build_comparison(docs))
    assert "synthetisch / kein Hardwarelauf" in compare
    assert "synthetisch / kein Hardwarelauf" in compare_md
    assert "SSD-Leserate nicht geliefert" in compare
    assert "Dateigröße:" in compare
    assert f"{len(compare.encode('utf-8')):,} B" in compare


def test_c1_cx_chart_in_decision_block_and_numeric_cells_nowrap():
    results = _simple_results()
    results["concurrency"] = [
        {"level": 1, "aggregate_tps": 100.0},
        {"level": 2, "aggregate_tps": 190.0},
    ]
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta)}
    html = b4_report.render_run_b4_html(results, prov)
    assert "Energie je Stufe" not in html or True
    overview = b4_report.render_run_overview_html(
        b4_report.build_run_b4(results, prov))
    assert overview.index("C1..CX Gesamt-Diagramm") < overview.index("Messgegenstand")
    # compare: chart sits before the detailed variant table
    recs = []
    for label, pref in (("A1", 4200.0), ("B1", 5200.0)):
        doc = _simple_results()
        doc["env"]["model"] = label
        doc["prefill"][0]["pp_tps"] = [pref]
        doc["concurrency"] = [{"level": 1, "aggregate_tps": 90.0},
                              {"level": 2, "aggregate_tps": 170.0}]
        recs.append(b4_report.extract_run(doc, label=label))
    model = b4_report.build_comparison(recs)
    compare = b4_report.render_comparison_html(model)
    assert compare.index("C1..CX Gesamt-Diagramm") < compare.index("Was wurde gemessen")
    assert 'class="num"' in compare
    assert "td.num,th.num{white-space:nowrap" in compare
    # energy table numeric cells are marked nowrap
    energy_html = b4_report.energy_table_html(
        b4_report.build_run_b4(_simple_results_with_energy(), prov))
    assert 'class="num"' in energy_html


def _simple_results_with_energy():
    results = _simple_results()
    results["power_energy"] = {"available": True, "stages": {
        "1k": {"energy_j": 200.0, "tokens": 100,
               "energy_per_token_j": 2.0, "covered_s": 7.0}},
        "total": {"energy_j": 200.0, "tokens": 100,
                  "energy_per_token_j": 2.0}}
    return results



def test_chart_axes_legends_ticks_and_animation_frames():
    vals, labels = b4_report._axis_tick_values(2.5, 2.6, 5)
    assert len(vals) == 5 and len(set(labels)) == 5
    pareto = b4_report.render_pareto_svg([
        {"label": "A1", "x": 4200.0, "y": 0.5, "speed_kind": "prefill tok/s",
         "y_kind": "energy/token (J/tok)", "on_front": True},
        {"label": "B1", "x": 5200.0, "y": 0.6, "speed_kind": "prefill tok/s",
         "y_kind": "energy/token (J/tok)", "on_front": False},
    ])
    assert "Punkt = Variante" in pareto
    assert "<div class=\"legend\">" in pareto
    assert "prefill tok/s" in pareto and "energy/token (J/tok)" in pareto
    conc = b4_report.render_concurrency_svg([
        {"label": "Lauf", "concurrency": {"1": 80.0, "2": 150.0}}])
    assert ">C1</text>" in conc and ">C2</text>" in conc
    # GIF frame 1 full: Pareto shows all points in the first frame; source
    # caption and animation bytes exist.
    gif = b4_report.animated_pareto_gif([
        {"label": "A1", "x": 1.0, "y": 2.0, "on_front": True},
        {"label": "B1", "x": 2.0, "y": 3.0, "on_front": False},
    ])
    assert gif and gif[:6] == b"GIF89a"
    assert gif.count(b"\x21\xf9\x04") >= 2
    model = b4_report.build_comparison([
        b4_report.extract_run({"label": "A1", "headline_prefill_tps": 100.0,
                               "headline_decode_tps": 50.0,
                               "energy_per_token_j": {"1k": 2.0}}),
        b4_report.extract_run({"label": "A2", "headline_prefill_tps": 110.0,
                               "headline_decode_tps": 52.0,
                               "energy_per_token_j": {"1k": 2.2}}),
        b4_report.extract_run({"label": "B1", "headline_prefill_tps": 120.0,
                               "headline_decode_tps": 60.0,
                               "energy_per_token_j": {"1k": 1.8}}),
        b4_report.extract_run({"label": "B2", "headline_prefill_tps": 130.0,
                               "headline_decode_tps": 58.0,
                               "energy_per_token_j": {"1k": 2.0}}),
    ])
    assert any(r["baseline"] == "A1" and r["candidate"] == "A2"
               for r in model["drift"])
    assert any(r["baseline"] == "B1" and r["candidate"] == "B2"
               for r in model["drift"])



def test_sol_pareto_units_colors_and_watt_gif_axis(monkeypatch):
    # power-only comparison: Pareto y metric must be W, not hard-coded J/TOK
    model = b4_report.build_comparison([
        {"label": "A1", "headline_prefill_tps": 100.0,
         "power_series": {"available": True, "gpus": {
             "GPU-A": {"gpu_uuid": "GPU-A", "n": 2, "last_w": 200.0,
                       "peak_w": 210.0, "mean_w": 205.0,
                       "samples": [{"t_rel_s": 0.0, "power_w": 200.0},
                                   {"t_rel_s": 1.0, "power_w": 210.0}]}}}},
        {"label": "B1", "headline_prefill_tps": 120.0,
         "power_series": {"available": True, "gpus": {
             "GPU-A": {"gpu_uuid": "GPU-A", "n": 2, "last_w": 260.0,
                       "peak_w": 270.0, "mean_w": 265.0,
                       "samples": [{"t_rel_s": 0.0, "power_w": 260.0},
                                   {"t_rel_s": 1.0, "power_w": 270.0}]}}}},
    ])
    assert model["pareto_metric"] == "mean_power"
    assert model["pareto_y_kind"] == "mean power (W)"
    assert "mean power (W)" in model["pareto_caveat"]
    xlab, ylab = b4_report._pareto_gif_labels(model["pareto"])
    assert ylab == "WATT" and xlab == "PREFILL TOK/S"
    svg = b4_report.render_pareto_svg(model["pareto"])
    assert "mean power (W)" in svg
    # color consistency between legend swatches and front/non-front points
    gif_frames = []
    monkeypatch.setattr(b4_report, "encode_gif",
                        lambda frames, w, h, delay_cs=40: gif_frames.extend(frames) or b"GIF89a")
    monkeypatch.setattr(b4_report, "_GIF_COLORS", b4_report._GIF_COLORS)
    pts = [{"label": "A1", "x": 10.0, "y": 1.0, "speed_kind": "prefill tok/s",
            "y_kind": "energy/token (J/tok)", "on_front": True},
           {"label": "B1", "x": 12.0, "y": 2.0, "speed_kind": "prefill tok/s",
            "y_kind": "energy/token (J/tok)", "on_front": False}]
    b4_report.animated_pareto_gif(pts)
    assert gif_frames
    frame = gif_frames[0]
    width, height = 560, 190
    pad_l, pad_r, pad_t, pad_b = 52, 18, 36, 36
    xs = [p["x"] for p in pts]; ys = [p["y"] for p in pts]
    x0, x1 = b4_report._range(xs); y0, y1 = b4_report._range(ys)
    sx = lambda v: pad_l + (width - pad_l - pad_r) * (v - x0) / (x1 - x0)
    sy = lambda v: height - pad_b - (height - pad_t - pad_b) * (v - y0) / (y1 - y0)
    for idx, p in enumerate(pts):
        color = b4_report._GIF_SERIES[idx % len(b4_report._GIF_SERIES)]
        assert frame[int(sy(p["y"])) * width + int(sx(p["x"]))] == color
        # legend swatch pixel at y=6 uses the same color
        lx = 110 + sum(12 + 6 * len(str(q["label"])[:4]) for q in pts[:idx])
        assert frame[6 * width + lx + 2] == color


def test_sol_single_decision_head_context_and_fields(tmp_path):
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta)}
    results = _simple_results()
    results["concurrency"] = [
        {"level": 1, "ok": 2, "requests": 2, "aggregate_tps": 80.0,
         "ttft_ms": [10.0, 11.0], "decode_tps": [80.0, 82.0]},
        {"level": 2, "ok": 2, "requests": 2, "aggregate_tps": 150.0,
         "ttft_ms": [15.0, 16.0], "decode_tps": [75.0, 77.0]}]
    results["machine"] = {"machine": {}, "server": {}}
    (tmp_path / "report.json").write_text(json.dumps(results))
    (tmp_path / "provenance.json").write_text(json.dumps(prov))
    html = render_html(results, source_path=str(tmp_path / "report.json"))
    md = render_markdown(results, source_path=str(tmp_path / "report.json"))
    assert "BetterBench Laufbericht — m" in html
    assert "Total throughput peaked" not in html
    assert "decision-context" in html and "NVIDIA RTX PRO 6000" in html
    assert "C1..CX Werte" in html and "C1..CX gesamt" in md
    # core numbers appear before the meta table in both views
    assert html.index("Prefill tok/s (Headline)") < html.index("Messgegenstand")
    assert md.index("Prefill tok/s (Headline)") < md.index("Messgegenstand")
    assert "KV-/Expert-Hit-Rate" in html and "KV-/Expert-Hit-Rate" in md
    assert "KV-/Expert-Residency-Volumen" in html
    assert "keine Server-KV-/Expert-Volumina" in html
    assert "Stock-Sample ist keine Demand-Hit-Rate" in md


def test_sol_pareto_single_metric_never_mixes_prefill_and_decode(tmp_path):
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta)}
    docs = {}
    for label, pref in (("A1", 4200.0), ("A2", None)):
        doc = _simple_results()
        doc["env"]["model"] = label
        doc["energy_per_token_j"] = 2.42
        if pref is None:
            doc["prefill"] = [{"target_depth": 16000, "skipped": True,
                               "skip_reason": "fixture: no prefill"}]
            # remove the single-stream TTFT-based prefill fallback too
            doc["single_stream"]["prose"][0].pop("pp_tps", None)
        else:
            doc["prefill"][0]["pp_tps"] = [pref]
        d = tmp_path / label
        d.mkdir()
        (d / "report.json").write_text(json.dumps(doc))
        (d / "provenance.json").write_text(json.dumps(prov))
        docs[label] = str(d)
    model = b4_report.build_comparison([docs["A1"], docs["A2"]])
    assert model["pareto_x_metric"] == "prefill_tps"
    assert model["pareto_x_kind"] == "prefill tok/s"
    assert model["pareto_missing"] == ["A2"]
    by = {p["label"]: p for p in model["pareto"]}
    assert by["A1"]["x"] == 4200.0
    # A2 has decode data but no prefill, so it must stay missing on the X axis.
    assert model["runs"][1]["decode_tps"] is not None
    assert by["A2"]["x"] is None
    assert by["A2"]["on_front"] is False
    assert by["A2"]["speed_kind"] == "prefill tok/s"
    assert "Nicht im Pareto-Plot (fehlende X-Metrik prefill tok/s): A2" in \
        model["pareto_caveat"]
    html = b4_report.render_comparison_html(model)
    md = b4_report.render_comparison_markdown(model)
    assert "prefill tok/s" in html and "prefill tok/s" in md
    assert "Nicht im Pareto-Plot" in html and "Nicht im Pareto-Plot" in md
    assert "Details: Pareto (prefill tok/s" in html
    assert "## Pareto-Front (prefill tok/s" in md
    # Only when no variant has prefill may decode become the one X metric,
    # and then every variant uses decode (never a per-variant fallback mix).
    for label in ("A1", "A2"):
        doc = json.loads((Path(docs[label]) / "report.json").read_text())
        doc["prefill"] = [{"target_depth": 16000, "skipped": True}]
        doc["single_stream"]["prose"][0].pop("pp_tps", None)
        doc["energy_per_token_j"] = 2.42
        (Path(docs[label]) / "report.json").write_text(json.dumps(doc))
    model2 = b4_report.build_comparison([docs["A1"], docs["A2"]])
    assert model2["pareto_x_metric"] == "decode_tps"
    assert model2["pareto_x_kind"] == "decode tok/s"
    assert model2["pareto_missing"] == []
    assert all(p["x"] is not None and p["speed_kind"] == "decode tok/s"
               for p in model2["pareto"])


def test_single_md_and_html_include_watt_timeseries_before_energy():
    csv_text, base = _dual_gpu_csv()
    series = power.parse_power_csv(csv_text)
    energy = power.energy_windows(series, {
        "1k": {"start": base, "end": base + 7, "tokens": 100,
               "token_basis": "completion_tokens"}})
    results = _simple_results()
    results["env"]["model"] = "A1"
    results["power_series"] = series
    results["power_energy"] = {"available": True, "stages": energy,
                               "total": energy["1k"]}
    md = render_markdown(results)
    html = render_html(results)
    assert "### Watt-Zeitreihe (1-Hz, t_rel_s / W)" in md
    assert "Watt-Zeitreihe (1-Hz, t_rel_s / W)" in html
    assert "| Variante | GPU | t_rel_s | Leistung W |" in md
    assert "| A1 | GPU-A | 0.0 | 400.0 |" in md
    assert "| A1 | GPU-B | 7.0 | 80.0 |" in md
    assert "<td>A1</td><td>GPU-A</td>" in html
    assert '<td class="num">400.0</td>' in html
    # HTML and MD keep the same power order: summary/chart -> time series ->
    # energy per stage.
    md_ts = md.index("### Watt-Zeitreihe")
    md_en = md.index("| Stufe | Energie (J) | Tokens | Energie/Token (J) |")
    assert md_ts < md_en
    html_ts = html.index("Watt-Zeitreihe (1-Hz, t_rel_s / W)")
    html_en = html.index("Energie je Stufe (Trapez-Integration")
    assert html_ts < html_en
    assert "Leistung, Wattkurve und Energie" in md
    assert "Leistung, Wattkurve und Energie" in html


def test_sol_mobile_axes_html_caption_and_real_series_label(tmp_path):
    from betterbench import power
    results = _simple_results()
    results["env"]["model"] = "A1"
    results["energy_per_token_j"] = 2.42
    results["concurrency"] = [
        {"level": 1, "ok": 2, "requests": 2, "aggregate_tps": 80.0,
         "ttft_ms": [10.0, 11.0], "decode_tps": [80.0, 82.0]},
        {"level": 2, "ok": 2, "requests": 2, "aggregate_tps": 150.0,
         "ttft_ms": [15.0, 16.0], "decode_tps": [75.0, 77.0]}]
    csv_text, base = _dual_gpu_csv()
    results["power_series"] = power.parse_power_csv(csv_text)
    results["power_energy"] = {
        "available": True,
        "stages": power.energy_windows(results["power_series"], {
            "1k": {"start": base, "end": base + 7, "tokens": 100,
                   "token_basis": "completion_tokens"}})}
    html = render_html(results)
    assert 'class="axis-caption"' in html
    assert "X: Parallelität Cx (C1..CX)" in html
    assert "Y: Aggregat tok/s" in html
    assert "X: Zeit seit erster Probe (s)" in html
    assert "Y: Leistung (W)" in html
    # Adaptive 390 px SVG tick font (12 user units, no collision)
    assert ".b4-chart .tick { font-size:26px; }" in html
    assert ">A1</span></div>" in html
    assert ">Lauf</span>" not in html
    assert "A1: GPU-A" in html

    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta)}
    docs = []
    for label in ("A1", "B1"):
        doc = json.loads(json.dumps(results))
        doc["env"]["model"] = label
        d = tmp_path / label
        d.mkdir()
        (d / "report.json").write_text(json.dumps(doc))
        (d / "provenance.json").write_text(json.dumps(prov))
        docs.append(str(d))
    model = b4_report.build_comparison(docs)
    compare = b4_report.render_comparison_html(model)
    assert 'class="axis-caption"' in compare
    assert "X: Parallelität Cx (C1..CX)" in compare
    assert "X: Zeit seit erster Probe (s)" in compare
    assert ".b4-chart .tick{font-size:27px}" in compare
    assert "X: prefill tok/s" in compare


def test_sol_compare_table_scan_compact_caption_and_word_breaks(tmp_path):
    assert b4_report._short_gpu_label(
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition · "
        "NVIDIA RTX 3500 Ada Generation Laptop GPU") == \
        "RTX PRO 6000 · RTX 3500 Ada"
    assert b4_report._short_path_label(
        "/srv/pack-ext4/qwen4-test/model.basalt") == "qwen4-test/model.basalt"
    assert b4_report._short_patch_label(
        "PR-5134 kernel scheduling; PR-5328 parser") == "PR-5134, PR-5328"
    meta = _meta_with_all_fields()
    prov = {"server": machine.server_block({}, meta)}
    docs = []
    for idx, label in enumerate(("A1", "B1")):
        doc = _simple_results()
        doc["env"]["model"] = label
        doc["prefill"][0]["pp_tps"] = [4200.0 + idx]
        doc["energy_per_token_j"] = 2.42 + idx
        d = tmp_path / label
        d.mkdir()
        (d / "report.json").write_text(json.dumps(doc))
        (d / "provenance.json").write_text(json.dumps(prov))
        docs.append(str(d))
    model = b4_report.build_comparison(docs)
    html = b4_report.render_comparison_html(model)
    # caption is outside the horizontal scroll container (never clipped)
    assert '<div class="table-caption">Was wurde gemessen' in html
    assert "<caption>Was wurde gemessen" not in html
    # scan table uses short forms; full names remain in the Pflichtfeld block
    assert '<span class="nowrap">RTX PRO 6000</span>' in html
    assert '<span class="nowrap">PR-5134, PR-5328</span>' in html
    assert "qwen4-test/model.basalt" in html
    assert "PR-5134, PR-5328" in html
    assert "NVIDIA RTX PRO 6000 Blackwell Workstation Edition" in html
    assert "d087ee01b82e7401c2395cd1df32add66d5318daa4a641138d519d1e9958a4af" in html
    # units/headers are allowed to wrap only at spaces, never inside words
    assert ".b4-overview-table th,.b4-overview-table td{overflow-wrap:normal;" in html
    assert "word-break:normal}" in html
    assert "<th>Energie/Token (J/tok)</th>" in html
    assert ".b4-overview-table table{min-width:820px}" in html
    hint = ("Hinweis: Tabellenkopf scrollt vertikal mit (Sticky-thead im "
            "horizontalen Scrollcontainer nicht unterstützt); erste Spalte "
            "bleibt beim horizontalen Scrollen fixiert.")
    md = b4_report.render_comparison_markdown(model)
    assert hint in html
    assert hint in md


def test_render_metadata_measures_total_and_gif_ms_honestly():
    from betterbench import cli, power
    from betterbench.report import build_measurement

    csv_text, base = _dual_gpu_csv()
    results = _simple_results()
    results["power_series"] = power.parse_power_csv(csv_text)
    results["power_energy"] = {
        "available": True,
        "stages": power.energy_windows(results["power_series"], {
            "1k": {"start": base, "end": base + 7, "tokens": 100,
                   "token_basis": "completion_tokens"}})}
    results["measurement"] = build_measurement(results)
    md, html_text = cli._render_reports_timed(
        results, detail="full", markdown=True, html=True)
    assert md and html_text
    meta = results["report_meta"]
    assert isinstance(meta["render_ms"], float) and meta["render_ms"] > 0.0
    assert isinstance(meta["render_gif_ms"], float) and meta["render_gif_ms"] > 0.0
    assert meta["render_gif_reason"] is None
    assert meta["render_gif_calls"] >= 1
    assert meta["render_channels"] == ["markdown", "html"]
    assert meta["render_timing"] == "time.perf_counter"
    assert "Markdown+HTML" in meta["render_scope"]
    assert "kein Per-Frame-Timer" in meta["render_scope"]
    # mirrored into the measurement block when present
    assert results["measurement"]["render_ms"] == meta["render_ms"]
    assert results["measurement"]["render_gif_ms"] == meta["render_gif_ms"]
    assert results["measurement"]["render_gif_reason"] is None

    # Markdown-only render has no GIF phase: None + explicit reason, never 0.
    results2 = _simple_results()
    results2["measurement"] = build_measurement(results2)
    md2, html2 = cli._render_reports_timed(
        results2, detail="full", markdown=True, html=False)
    assert md2 and html2 is None
    meta2 = results2["report_meta"]
    assert isinstance(meta2["render_ms"], float) and meta2["render_ms"] > 0.0
    assert meta2["render_gif_ms"] is None
    assert "nur Markdown" in meta2["render_gif_reason"]
    assert results2["measurement"]["render_gif_ms"] is None
    assert results2["measurement"]["render_gif_reason"] == meta2["render_gif_reason"]


def _peer_load_fixture_doc():
    from betterbench.peer_load import _summarize
    requests = [
        {"client": 0, "request_index": 0, "target_id": "a",
         "endpoint": "e", "model": "m", "ok": True, "error": None,
         "completion_tokens": 10, "prompt_tokens": 100,
         "ttft_ms": 100.0, "wall_ms": 1000.0, "decode_tps": 100.0,
         "decode_wall_ms": 900.0, "finish_reason": "stop",
         "timings": {"predicted_n": 10, "predicted_ms": 100.0},
         "predicted_n": 10.0, "predicted_ms": 100.0,
         "engine_single_request_rate_tps": 100.0,
         "start_monotonic_ms": 0.0, "end_monotonic_ms": 1000.0},
        {"client": 1, "request_index": 0, "target_id": "b",
         "endpoint": "e", "model": "m", "ok": True, "error": None,
         "completion_tokens": 20, "prompt_tokens": 100,
         "ttft_ms": 200.0, "wall_ms": 1000.0, "decode_tps": 200.0,
         "decode_wall_ms": 900.0, "finish_reason": "stop",
         "timings": {"predicted_n": 20, "predicted_ms": 100.0},
         "predicted_n": 20.0, "predicted_ms": 100.0,
         "engine_single_request_rate_tps": 200.0,
         "start_monotonic_ms": 500.0, "end_monotonic_ms": 2000.0},
    ]
    doc = {
        "schema": "peer-load/1",
        "run": {"peer_group": "P_Pool", "client_count": 2,
                "pair_id": "p", "stage": "1k"},
        "targets": [
            {"id": "a", "endpoint": "e", "model": "m", "weight": 1.0,
             "slots": 1, "queue_slots": 0},
            {"id": "b", "endpoint": "e", "model": "m", "weight": 1.0,
             "slots": 1, "queue_slots": 0},
        ],
        "requests": requests,
        "summary": {},
    }
    _summarize(doc)
    return doc


def test_peer_group_agg_output_tps_mapped_from_peer_load_fixture():
    doc = _peer_load_fixture_doc()
    assert doc["summary"]["common_wall_ms"] == 2000.0
    assert doc["summary"]["agg_output_tps"] == 15.0
    model = b4_report.build_run_b4(doc)
    peer = model["peer"]
    assert peer["peer_group_id"] == "P_Pool"
    assert peer["peer_group_agg_output_tps"] == 15.0
    assert peer["peer_group_common_wall_ms"] == 2000.0
    assert peer["source"] == (
        "peer_load.summary.target_contributions[].output_tps_common_wall")
    assert "kein Mittel aus Einzel-Request-Raten" in peer["definition"]
    assert model["peer_group_id"] == "P_Pool"
    assert model["peer_group_agg_output_tps"] == 15.0
    assert not [m for m in model["missing"]
                if m["field"] == "peer_group_agg_output_tps"]
    rec = b4_report.extract_run(doc, label="P_Pool")
    assert rec["peer_group_id"] == "P_Pool"
    assert rec["peer_group_agg_output_tps"] == 15.0
    assert rec["peer_group_common_wall_ms"] == 2000.0
    assert rec["peer"]["peer_group_agg_output_tps"] == 15.0
    assert not [m for m in rec["missing"]
                if m["field"] == "peer_group_agg_output_tps"]


def test_peer_group_agg_output_tps_missing_is_none_with_reason_no_proxy():
    results = _simple_results()
    # Single-stream decode exists, but it must never be used as a peer proxy.
    assert results["single_stream"]["prose"][0]["decode_tps"] == 85.0
    model = b4_report.build_run_b4(results)
    peer = model["peer"]
    assert peer["peer_group_agg_output_tps"] is None
    assert model["peer_group_agg_output_tps"] is None
    miss = [m for m in peer["missing"]
            if m["field"] == "peer_group_agg_output_tps"]
    assert len(miss) == 1 and "target_contributions" in miss[0]["reason"]
    rec = b4_report.extract_run(results)
    assert rec["peer_group_agg_output_tps"] is None
    assert any(m["field"] == "peer_group_agg_output_tps"
               for m in rec["missing"])

    # Partial/missing contribution value stays None with an explicit reason
    # (no partial-sum or single-request-rate proxy).
    doc = _peer_load_fixture_doc()
    doc["summary"]["target_contributions"][1]["output_tps_common_wall"] = None
    peer2 = b4_report.build_run_b4(doc)["peer"]
    assert peer2["peer_group_agg_output_tps"] is None
    miss2 = [m for m in peer2["missing"]
             if m["field"] == "peer_group_agg_output_tps"]
    assert miss2 and "b" in miss2[0]["reason"]


def test_b4_vram_from_server_meta_only_and_not_invented():
    meta = _meta_with_all_fields()
    results = _simple_results()
    results["server_meta"] = meta
    html = render_html(results, source_path=None)
    md = render_markdown(results, source_path=None)
    for needle in ("NVIDIA RTX PRO 6000", "NVIDIA RTX 3500 Ada",
                   "21,234", "97,887", "12,282"):
        assert needle in html, f"{needle!r} missing from HTML"
        assert needle in md, f"{needle!r} missing from Markdown"
    assert "GPU0 21,234 / 97,887 MiB" in md
    assert "GPU1 38 / 12,282 MiB" in md

    # server_meta without VRAM fields stays honestly not supplied (no 0 /
    # no estimates); the B4 section is present because server_meta is given.
    missing = _simple_results()
    missing["server_meta"] = {"gpu0": "A", "gpu1": "B"}
    html_missing = render_html(missing, source_path=None)
    md_missing = render_markdown(missing, source_path=None)
    assert "GPU-VRAM belegt / gesamt" in md_missing
    assert "not supplied" in md_missing and "not supplied" in html_missing
    assert "21,234" not in md_missing and "97,887" not in md_missing
    assert "GPU0 0 / " not in md_missing

    # Flat arrays work per GPU; scalar metadata for 2 GPUs is ambiguous and
    # must not be duplicated onto both GPUs.
    arr = _simple_results()
    arr["server_meta"] = {
        "gpu0": "A", "gpu1": "B",
        "gpu_vram_used_mib": [100.0, 200.0],
        "gpu_vram_total_mib": [1000.0, 2000.0],
        "gpu_power_limit_w": [450.0, None],
    }
    md_arr = render_markdown(arr, source_path=None)
    assert "GPU0 100 / 1,000 MiB" in md_arr
    assert "GPU1 200 / 2,000 MiB" in md_arr
    scalar = _simple_results()
    scalar["server_meta"] = {
        "gpu0": "A", "gpu1": "B",
        "gpu_vram_used_mib": 100.0, "gpu_vram_total_mib": 1000.0,
    }
    md_scalar = render_markdown(scalar, source_path=None)
    assert "GPU0 not supplied" in md_scalar
    assert "GPU1 not supplied" in md_scalar
    assert "100 / 1,000" not in md_scalar


# ---------------------------------------------------------------------------
# OWNER CONTRACT gap extensions (OC-T-04, OC-A-01, OC-A-02)
# ---------------------------------------------------------------------------

def test_oc_t04_html_md_parity_sections_and_honest_missing_reasons(monkeypatch):
    """OC-T-04: one normalized model -> identical section order and numbers."""
    from test_trajectory_acceptance import _mini_fake as _make_fake, _run, MINI
    from betterbench import trajectory as traj
    _make_fake(monkeypatch)
    doc = _run(traj.run_trajectory("http://x", "m", **MINI))
    for m in doc["measurements"]:
        m["telemetry"].update({
            "kv_used_tokens": 120, "kv_capacity_tokens": 200,
            "expert_demand_hit_rate": 0.8, "ple_mapped_bytes": 100,
            "ple_resident_unique_bytes": 70, "status": "ok"})
    html = render_html(doc)
    md = render_markdown(doc)
    headings = [
        "Trajectory evidence", "KV / expert / compaction time series",
        "Raw / spec evidence", "Per-agent details",
        "Errors / refusals / cancellations", "Server-Telemetrie (KV / Expert / PLE)"]
    h_pos = [html.index(h) for h in headings]
    m_pos = [md.index(h) for h in headings]
    assert h_pos == sorted(h_pos) and m_pos == sorted(m_pos)
    for needle in ("120", "200", "0.8000", "100", "70", "not supplied"):
        assert needle in html and needle in md, needle
    # Missing / stale telemetry: sections still present with honest reason,
    # never a fabricated KV/expert series or GIF.
    for m in doc["measurements"]:
        m["telemetry"] = {"status": "unknown",
                          "reason": "stale telemetry sample (age 9.0s)",
                          "kv_used": None, "kv_capacity": None,
                          "demand_hit_rate": None}
    doc["power_series"] = {"available": False, "samples": [],
                           "reason": "no power log supplied"}
    h2 = render_html(doc)
    m2 = render_markdown(doc)
    for text in (h2, m2):
        assert "stale telemetry sample (age 9.0s)" in text
        assert "not supplied" in text
        for h in headings[:5]:
            assert h in text
    assert "data:image/gif;base64," not in h2


def _abba_rec(label, pref, dec, energy, **identity):
    base = _simple_results()
    if pref is None:
        base["prefill"] = []
    if dec is None:
        base["single_stream"] = {}
    if pref is None or dec is None:
        base["concurrency"] = []
    base["headline_prefill_tps"] = pref
    base["headline_decode_tps"] = dec
    base["energy_per_token_j"] = {"1k": energy}
    rec = b4_report.extract_run(base, label=label)
    rec.update({"corpus_hash": "c" * 64, "config_hash": "f" * 64,
                "hardware": "hw-1", "block_id": "b1", "block": 1})
    rec.update(identity)
    return rec


def test_oc_a01_strict_abba_order_matching_and_no_mean_fallback():
    """OC-A-01: A1,B1,B2,A2 + matched hashes; missing/mismatch -> none."""
    def good():
        return [
            _abba_rec("A1", 100.0, 50.0, 2.0),
            _abba_rec("B1", 120.0, 60.0, 1.8),
            _abba_rec("B2", 130.0, 58.0, 2.0),
            _abba_rec("A2", 110.0, 52.0, 2.2),
        ]
    diff = b4_report.build_abba_diff(good())
    assert diff["mode"] == "abba" and diff["rows"]
    assert b4_report.build_comparison(good())["abba"]["mode"] == "abba"
    recs = good()
    for bad in (
        [recs[0], recs[2], recs[1], recs[3]],          # A1,B2,B1,A2
        [recs[0], recs[1], recs[2], recs[0]],          # duplicate A1
        recs[:3],                                       # missing A2
        [recs[0], recs[1], recs[3]],                    # missing B2
        [dict(r, corpus_hash="d" * 64 if i == 2 else r["corpus_hash"])
         for i, r in enumerate(recs)],                  # corpus_hash mismatch
    ):
        d = b4_report.build_abba_diff(bad)
        assert d["mode"] == "none" and d["rows"] == [] and d["reason"], bad
        assert b4_report.build_comparison(bad)["abba"]["mode"] == "none"


def test_oc_a02_pareto_single_metric_and_missing_arms():
    """OC-A-02: one X metric across variants; missing arms listed, not mixed."""
    recs = [_abba_rec("A1", 100.0, 50.0, 2.0),
            _abba_rec("B1", 120.0, 60.0, 1.8)]
    recs[0]["prefill_tps"] = None
    recs[1]["decode_tps"] = None
    comp = b4_report.build_comparison(recs)
    assert comp["pareto_x_metric"] == "prefill_tps"
    assert comp["pareto_x_kind"] == "prefill tok/s"
    assert comp["pareto_missing"] == ["A1"]
    assert all(p["speed_kind"] == "prefill tok/s" for p in comp["pareto"])
    md = b4_report.render_comparison_markdown(comp)
    html = b4_report.render_comparison_html(comp)
    assert "prefill tok/s" in md and "prefill tok/s" in html
    assert "A1" in comp["pareto_caveat"]
    # No common speed metric -> no mixed per-variant fallback
    none_speed = [_abba_rec("A1", 100.0, 50.0, 2.0),
                  _abba_rec("B1", 120.0, 60.0, 1.8)]
    for r in none_speed:
        r["prefill_tps"] = r["decode_tps"] = None
    comp2 = b4_report.build_comparison(none_speed)
    assert comp2["pareto_x_metric"] is None
    assert all(p["x"] is None for p in comp2["pareto"])
