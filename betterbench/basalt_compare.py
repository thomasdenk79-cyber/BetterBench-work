"""Side-by-side comparison of BetterBench parity fixtures and native basalt-bench.

The two tools deliberately measure on different clocks: BetterBench times the
client HTTP stream (``client_http_stream``), while ``basalt-bench`` reports
engine-internal decode timing from its own fresh engine process.  This module
keeps both raw values, states the method difference, and never presents the
comparison as a matched A/B or ABBA result.  Missing values stay ``None`` with
an explicit reason.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

FIXTURE_ORDER = ("conv", "struct", "prose")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _median(values: list[Any]) -> float | None:
    nums = [float(v) for v in values if _num(v) is not None]
    return statistics.median(nums) if nums else None


def parse_native_basalt_bench(doc: dict) -> dict:
    """Extract fixtures, prefill rows and provenance from native JSON."""
    doc = doc if isinstance(doc, dict) else {}
    summary_rows = [r for r in (doc.get("summary") or []) if isinstance(r, dict)]
    detail_rows = [r for r in (doc.get("results") or []) if isinstance(r, dict)]
    detail_by_test: dict[str, dict] = {}
    for row in detail_rows:
        test = row.get("test")
        if isinstance(test, str) and test not in detail_by_test:
            detail_by_test[test] = row

    fixtures: dict[str, dict] = {}
    prefill: dict[str, dict] = {}
    for srow in summary_rows:
        test = srow.get("test")
        if not isinstance(test, str):
            continue
        rec = detail_by_test.get(test) or {}
        if test.startswith("tg "):
            key = test[3:]
            fixtures[key] = {
                "test": test,
                "tok_s": _num(srow.get("tok_s_mean")),
                "tok_s_stddev": _num(srow.get("tok_s_stddev")),
                "tokens": _int_or_none(rec.get("tokens")),
                "decode_ms": _num(rec.get("decode_ms")),
                "accept_pct": _num(srow.get("accept_pct_mean")
                                   if srow.get("accept_pct_mean") is not None
                                   else rec.get("acceptance_pct")),
                "draft_len": _num(srow.get("draft_len_mean")
                                  if srow.get("draft_len_mean") is not None
                                  else rec.get("mean_draft_len")),
                "finish": rec.get("finish"),
                "basis": "engine_internal_native",
                "source_test": test,
            }
        elif test.startswith("pp"):
            depth_text = test[2:]
            prefill[test] = {
                "test": test,
                "depth_tokens": _int_or_none(rec.get("depth_tokens")),
                "engine_tok_s": _num(rec.get("engine_tok_s")
                                     if rec.get("engine_tok_s") is not None
                                     else srow.get("tok_s_mean")),
                "wall_tok_s": _num(rec.get("wall_tok_s")),
                "prompt_tokens": _int_or_none(rec.get("prompt_tokens")),
                "prompt_ms": _num(rec.get("prompt_ms")),
                "first_token_s": _num(rec.get("first_token_s")),
                "depth_label": depth_text,
                "basis": "engine_internal_native",
            }
    missing = [name for name, row in fixtures.items()
               if row.get("tokens") is None
               or row.get("decode_ms") is None]
    if not fixtures:
        weighted = {
            "tok_s": None, "tokens": None, "decode_ms": None,
            "basis": "token_weighted_over_fixtures",
            "reason": "no native fixture rows with tokens/decode_ms",
            "incomplete_fixtures": [],
        }
    elif missing:
        weighted = {
            "tok_s": None, "tokens": None, "decode_ms": None,
            "basis": "token_weighted_over_fixtures",
            "reason": ("incomplete native fixture evidence: "
                       + ", ".join(sorted(missing))),
            "incomplete_fixtures": sorted(missing),
        }
    else:
        tokens = sum(int(r["tokens"]) for r in fixtures.values())
        decode_ms = sum(float(r["decode_ms"]) for r in fixtures.values())
        weighted = {
            "tok_s": (tokens / (decode_ms / 1000.0)
                      if tokens > 0 and decode_ms > 0 else None),
            "tokens": tokens,
            "decode_ms": decode_ms,
            "basis": "token_weighted_over_fixtures",
            "reason": (None if tokens > 0 and decode_ms > 0 else
                       "native fixture tokens/decode_ms are zero"),
            "incomplete_fixtures": [],
        }
    return {
        "engine_version": doc.get("engine_version"),
        "commit": doc.get("commit"),
        "build_type": doc.get("build_type"),
        "model": doc.get("model"),
        "engine_args": doc.get("engine_args"),
        "engine_info": doc.get("engine_info"),
        "gpus": doc.get("gpus"),
        "repetitions": doc.get("repetitions"),
        "fixtures": fixtures,
        "prefill": prefill,
        "weighted": weighted,
    }


def parse_betterbench_parity(results: dict) -> dict:
    """Extract parity rows from a BetterBench results document."""
    results = results if isinstance(results, dict) else {}
    compat = results.get("compat")
    if not isinstance(compat, dict):
        try:
            from .compat import build_compat
            compat = build_compat(results)
        except Exception:
            compat = {}
    rows = {}
    for row in compat.get("results") or []:
        if not isinstance(row, dict) or not isinstance(row.get("test"), str):
            continue
        test = row["test"]
        rows[test] = {
            "test": test,
            "tok_s": _num(row.get("tok_s")),
            "tokens": _int_or_none(row.get("tokens")),
            "decode_ms": _num(row.get("decode_ms")),
            "runs": _int_or_none(row.get("runs")),
            "ttft_p95": _num(row.get("ttft_p95")),
            "ms_per_window": _num(row.get("ms_per_window")),
            "passes_per_s": _num(row.get("passes_per_s")),
            "basis": "client_http_stream",
            "reason": (None if row.get("tok_s") is not None else
                       "no successful runs with token evidence and decode wall"),
        }
    # Per-category single-stream E2E/FT2T summaries are additive context; the
    # compare table keeps decode throughput as the primary baseline axis.
    single = results.get("single_stream") if isinstance(
        results.get("single_stream"), dict) else {}
    for cat, recs in single.items():
        if cat not in rows or not isinstance(recs, list):
            continue
        ok = [r for r in recs if isinstance(r, dict) and r.get("ok")]
        rows[cat]["e2e_p50_ms"] = _median([r.get("wall_ms") for r in ok])
        rows[cat]["ft2t_p50_ms"] = _median([r.get("decode_wall_ms") for r in ok])

    prefill = {}
    for row in results.get("prefill") or []:
        if not isinstance(row, dict) or row.get("skipped"):
            continue
        depth = _int_or_none(row.get("target_depth"))
        if depth is None:
            continue
        pp = _median(row.get("pp_tps") or [])
        label = f"pp{depth}"
        prefill[label] = {
            "test": label,
            "depth_tokens": depth,
            "pp_tps": pp,
            "ttft_p50_ms": _median(row.get("ttft_ms") or []),
            "prompt_tokens": _median(row.get("prompt_tokens") or []),
            "basis": "client_http_stream",
            "reason": (None if pp is not None else "no pp_tps samples"),
        }
    env = results.get("env") if isinstance(results.get("env"), dict) else {}
    weighted_in = compat.get("weighted") if isinstance(
        compat.get("weighted"), dict) else {}
    weighted = {
        "tok_s": _num(weighted_in.get("tok_s")),
        "tokens": _int_or_none(weighted_in.get("tokens")),
        "decode_ms": _num(weighted_in.get("decode_ms")),
        "basis": "token_weighted_over_fixtures",
        "reason": (None if weighted_in.get("tok_s") is not None else
                   "compat.weighted.tok_s missing"),
    }
    return {
        "betterbench_version": results.get("betterbench_version"),
        "commit": env.get("revision"),
        "model": env.get("model") or ((results.get("run") or {}).get("model")
                                      if isinstance(results.get("run"), dict)
                                      else None),
        "endpoint": env.get("endpoint") or (
            (results.get("run") or {}).get("endpoint")
            if isinstance(results.get("run"), dict) else None),
        "fixtures": rows,
        "prefill": prefill,
        "weighted": weighted,
    }


def compare_parity(betterbench: dict, native: dict) -> dict:
    """Build the side-by-side comparison from already-parsed tool outputs."""
    bb = betterbench if isinstance(betterbench, dict) else {}
    nat = native if isinstance(native, dict) else {}
    bb_rows = bb.get("fixtures") if isinstance(bb.get("fixtures"), dict) else {}
    nat_rows = nat.get("fixtures") if isinstance(nat.get("fixtures"), dict) else {}

    def names(rows: dict) -> list[str]:
        ordered = [c for c in FIXTURE_ORDER if c in rows]
        ordered += sorted(c for c in rows if c not in ordered)
        return ordered

    all_names = list(dict.fromkeys(names(bb_rows) + names(nat_rows)))
    fixtures = []
    for name in all_names:
        b = bb_rows.get(name) if isinstance(bb_rows.get(name), dict) else {}
        n = nat_rows.get(name) if isinstance(nat_rows.get(name), dict) else {}
        b_tps = _num(b.get("tok_s"))
        n_tps = _num(n.get("tok_s"))
        delta = ((b_tps / n_tps - 1.0) * 100.0
                 if b_tps is not None and n_tps not in (None, 0) else None)
        reason = None
        if delta is None:
            if n_tps == 0:
                reason = "basalt-bench decode t/s is zero"
            elif b_tps is None or n_tps is None:
                missing = []
                if b_tps is None:
                    missing.append("BetterBench decode t/s")
                if n_tps is None:
                    missing.append("basalt-bench decode t/s")
                reason = "missing " + " and ".join(missing)
            else:
                reason = "delta not computable"
        fixtures.append({
            "category": name,
            "betterbench": b or None,
            "basalt_bench": n or None,
            "betterbench_decode_tps": b_tps,
            "basalt_bench_decode_tps": n_tps,
            "delta_pct_betterbench_vs_native": delta,
            "delta_reason": reason,
            "betterbench_tokens": b.get("tokens"),
            "basalt_bench_tokens": n.get("tokens"),
        })

    prefill = []
    bb_pref = bb.get("prefill") if isinstance(bb.get("prefill"), dict) else {}
    nat_pref = nat.get("prefill") if isinstance(nat.get("prefill"), dict) else {}
    for key in sorted(set(bb_pref) | set(nat_pref),
                      key=lambda k: (bb_pref.get(k) or nat_pref.get(k) or {})
                      .get("depth_tokens") or 0):
        b = bb_pref.get(key) if isinstance(bb_pref.get(key), dict) else {}
        n = nat_pref.get(key) if isinstance(nat_pref.get(key), dict) else {}
        b_tps = _num(b.get("pp_tps"))
        n_tps = _num(n.get("engine_tok_s"))
        delta = ((b_tps / n_tps - 1.0) * 100.0
                 if b_tps is not None and n_tps not in (None, 0) else None)
        pref_reason = None
        if delta is None:
            if n_tps == 0:
                pref_reason = "basalt-bench prefill engine t/s is zero"
            elif b_tps is None or n_tps is None:
                pref_reason = ("missing BetterBench pp_tps or native "
                               "engine_tok_s")
            else:
                pref_reason = "prefill delta not computable"
        prefill.append({
            "test": key,
            "depth_tokens": b.get("depth_tokens") or n.get("depth_tokens"),
            "betterbench_pp_tps": b_tps,
            "basalt_bench_engine_tok_s": n_tps,
            "basalt_bench_wall_tok_s": _num(n.get("wall_tok_s")),
            "delta_pct_betterbench_vs_native": delta,
            "delta_reason": pref_reason,
            "betterbench_basis": b.get("basis"),
            "basalt_bench_basis": n.get("basis"),
        })

    bw = bb.get("weighted") if isinstance(bb.get("weighted"), dict) else {}
    nw = nat.get("weighted") if isinstance(nat.get("weighted"), dict) else {}
    b_w, n_w = _num(bw.get("tok_s")), _num(nw.get("tok_s"))
    w_delta = ((b_w / n_w - 1.0) * 100.0
               if b_w is not None and n_w not in (None, 0) else None)
    w_reason = None
    if w_delta is None:
        if n_w == 0:
            w_reason = "basalt-bench weighted decode t/s is zero"
        elif b_w is None or n_w is None:
            reasons = []
            if b_w is None:
                reasons.append("BetterBench weighted t/s missing"
                               + (f" ({bw.get('reason')})" if bw.get("reason")
                                  else ""))
            if n_w is None:
                reasons.append("basalt-bench weighted t/s missing"
                               + (f" ({nw.get('reason')})" if nw.get("reason")
                                  else ""))
            w_reason = "; ".join(reasons)
        else:
            w_reason = "weighted delta not computable"
    weighted = {
        "betterbench_tok_s": b_w,
        "basalt_bench_tok_s": n_w,
        "delta_pct_betterbench_vs_native": w_delta,
        "delta_reason": w_reason,
        "betterbench_tokens": bw.get("tokens"),
        "basalt_bench_tokens": nw.get("tokens"),
    }

    bb_model = bb.get("model")
    nat_model = nat.get("model")
    same_model = None
    model_reason = "model name or pack path missing on one side"
    if isinstance(bb_model, str) and isinstance(nat_model, str):
        bb_clean, nat_clean = bb_model.strip(), nat_model.strip()
        same_model = bool(bb_clean and nat_clean and (
            bb_clean == nat_clean
            or Path(bb_clean).name == Path(nat_clean).name))
        model_reason = None if same_model else (
            "model identifiers differ; verify same checkpoint/engine before "
            "drawing conclusions")
    caveats = [
        "Timing basis differs: BetterBench measures client HTTP stream "
        "(client_http_stream, network/parsing included); basalt-bench reports "
        "engine-internal decode timing from a fresh native engine process.",
        "This is a side-by-side comparison, not a matched A/B or ABBA and not "
        "an identical-clock claim.",
        "Prompt token counts can differ when chat-template rendering differs; "
        "check tokens per fixture before interpreting small deltas.",
    ]
    bb_set, nat_set = set(bb_rows), set(nat_rows)
    if bb_set != nat_set:
        caveats.append(
            "Category sets differ: BetterBench="
            f"{sorted(bb_set)} vs basalt-bench={sorted(nat_set)}; weighted "
            "values cover different category sets and are not directly "
            "comparable.")
    if same_model is False:
        caveats.append(f"Model identifiers differ: BetterBench={bb_model!r}, "
                       f"basalt-bench={nat_model!r}.")
    return {
        "comparison_kind": "betterbench_vs_basalt_bench",
        "matched_ab_claim": False,
        "method_bases": {
            "betterbench": "client_http_stream",
            "basalt_bench": "engine_internal_native",
        },
        "model_same": same_model,
        "model_reason": model_reason,
        "provenance": {
            "betterbench_version": bb.get("betterbench_version"),
            "betterbench_commit": bb.get("commit"),
            "betterbench_model": bb_model,
            "betterbench_endpoint": bb.get("endpoint"),
            "basalt_bench_engine_version": nat.get("engine_version"),
            "basalt_bench_commit": nat.get("commit"),
            "basalt_bench_model": nat_model,
            "basalt_bench_engine_args": nat.get("engine_args"),
            "basalt_bench_repetitions": nat.get("repetitions"),
        },
        "fixtures": fixtures,
        "weighted": weighted,
        "prefill": prefill,
        "category_sets": {
            "betterbench": sorted(bb_set),
            "basalt_bench": sorted(nat_set),
            "same": bb_set == nat_set,
        },
        "caveats": caveats,
    }


def compare_files(betterbench_path: str | Path,
                  native_path: str | Path) -> dict:
    bb_doc = json.loads(Path(betterbench_path).read_text(encoding="utf-8"))
    nat_doc = json.loads(Path(native_path).read_text(encoding="utf-8"))
    return compare_parity(parse_betterbench_parity(bb_doc),
                          parse_native_basalt_bench(nat_doc))


def _fmt(value: Any, digits: int = 1, unit: str = "") -> str:
    v = _num(value)
    if v is None:
        return "not supplied"
    return f"{v:,.{digits}f}{unit}"


def _fmt_delta(value: Any) -> str:
    v = _num(value)
    if v is None:
        return "not supplied"
    return f"{v:+.1f}%"


def render_markdown(report: dict) -> str:
    """Render the comparison as Markdown with both tools side by side."""
    report = report if isinstance(report, dict) else {}
    prov = report.get("provenance") if isinstance(
        report.get("provenance"), dict) else {}
    lines = ["# BetterBench vs basalt-bench (conv, struct, prose)", ""]
    lines.append("**Einordnung:** Side-by-side-Vergleich zweier Messmethoden "
                 "(client HTTP vs. Engine-intern native). Kein gematchtes "
                 "A/B/ABBA und keine identische Uhr.")
    lines.append("")
    lines.append(f"- **BetterBench:** {prov.get('betterbench_version') or 'not supplied'}"
                 f" @ {prov.get('betterbench_commit') or 'not supplied'}"
                 f" · Modell `{prov.get('betterbench_model') or 'not supplied'}`"
                 f" · Endpoint `{prov.get('betterbench_endpoint') or 'not supplied'}`")
    reps = prov.get("basalt_bench_repetitions")
    lines.append(f"- **basalt-bench:** engine "
                 f"{prov.get('basalt_bench_engine_version') or 'not supplied'}"
                 f" @ {prov.get('basalt_bench_commit') or 'not supplied'}"
                 f" · Modell `{prov.get('basalt_bench_model') or 'not supplied'}`"
                 f" · repetitions {reps if reps is not None else 'not supplied'}")
    if report.get("model_same") is True:
        lines.append("- **Modell-Match:** ja (gleiche Kennung)")
    elif report.get("model_same") is False:
        lines.append(f"- **Modell-Match:** nein — {report.get('model_reason')}")
    else:
        lines.append(f"- **Modell-Match:** unklar — {report.get('model_reason')}")
    lines.append("")
    lines.append("## Decode-Fixtures")
    lines.append("")
    lines.append("| category | BetterBench decode t/s (client HTTP) | basalt-bench decode t/s (native) | Delta BB vs. native | BB tokens | native tokens | Reason |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in report.get("fixtures") or []:
        b = row.get("betterbench") or {}
        n = row.get("basalt_bench") or {}
        lines.append(
            f"| {row.get('category')} | "
            f"{_fmt(row.get('betterbench_decode_tps'))} | "
            f"{_fmt(row.get('basalt_bench_decode_tps'))} | "
            f"{_fmt_delta(row.get('delta_pct_betterbench_vs_native'))} | "
            f"{row.get('betterbench_tokens') if row.get('betterbench_tokens') is not None else 'not supplied'} | "
            f"{row.get('basalt_bench_tokens') if row.get('basalt_bench_tokens') is not None else 'not supplied'} | "
            f"{row.get('delta_reason') or '—'} |")
    w = report.get("weighted") if isinstance(report.get("weighted"), dict) else {}
    lines.append(f"| **weighted** | **{_fmt(w.get('betterbench_tok_s'))}** | "
                 f"**{_fmt(w.get('basalt_bench_tok_s'))}** | "
                 f"**{_fmt_delta(w.get('delta_pct_betterbench_vs_native'))}** | "
                 f"{w.get('betterbench_tokens') if w.get('betterbench_tokens') is not None else 'not supplied'} | "
                 f"{w.get('basalt_bench_tokens') if w.get('basalt_bench_tokens') is not None else 'not supplied'} | "
                 f"{w.get('delta_reason') or '—'} |")
    prefill = report.get("prefill") or []
    if prefill:
        lines.append("")
        lines.append("## Prefill")
        lines.append("")
        lines.append("| depth | BetterBench PP t/s (client) | basalt-bench engine t/s | basalt-bench wall t/s | Delta BB vs. native engine | Reason |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for row in prefill:
            lines.append(
                f"| {row.get('test')} | "
                f"{_fmt(row.get('betterbench_pp_tps'))} | "
                f"{_fmt(row.get('basalt_bench_engine_tok_s'))} | "
                f"{_fmt(row.get('basalt_bench_wall_tok_s'))} | "
                f"{_fmt_delta(row.get('delta_pct_betterbench_vs_native'))} | "
                f"{row.get('delta_reason') or '—'} |")
    lines.append("")
    lines.append("## Einordnung / Caveats")
    lines.append("")
    for c in report.get("caveats") or []:
        lines.append(f"- {c}")
    lines.append("")
    return "\n".join(lines)
