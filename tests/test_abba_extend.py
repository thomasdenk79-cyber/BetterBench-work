"""BBA-12: blockwise ABBA extension (wrapper around abba_ab)."""
from __future__ import annotations

import asyncio

from betterbench.config import Config
from betterbench.corpus import Prompt
from betterbench.runner import abba_ab, abba_ab_extended, ABBA_ORDER
from betterbench.client import RunResult


def _prompt():
    return Prompt(id="p1", category="cat1", input_len_bucket="short", output_len_bucket="short",
                  max_tokens=8, messages=[{"role": "user", "content": "hi"}])


def _ok_result(*, decode_tps=10.0, ttft_ms=5.0):
    r = RunResult(ok=True, category="cat1", prompt_id="p1")
    r.decode_tps = decode_tps
    r.ttft_ms = ttft_ms
    r.decode_wall_ms = 1000.0
    r.n_chunks = 8
    r.update_gaps_ms = [10.0] * 7
    r.completion_tokens = 8
    r.prompt_tokens = 4
    return r


def _install_fake_stream_chat(monkeypatch, seq=None):
    calls = []

    async def fake(endpoint, model, messages, **kwargs):
        calls.append({"endpoint": endpoint, "model": model, "messages": messages, **kwargs})
        if seq is not None:
            v = seq[min(len(calls) - 1, len(seq) - 1)]
            if isinstance(v, Exception):
                raise v
            if isinstance(v, dict):
                r = _ok_result(**v)
            else:
                r = _ok_result(decode_tps=float(v))
        else:
            r = _ok_result()
        r.endpoint = endpoint
        r.model = model
        return r

    monkeypatch.setattr("betterbench.runner.stream_chat", fake)
    return calls


def test_abba_max_cycles_1_unchanged(monkeypatch):
    # BBA-12 acceptance: default / max_cycles 1 == existing abba_ab behavior.
    _install_fake_stream_chat(monkeypatch)
    cfg = Config(warmup=0, abba_repetitions=1, abba_max_cycles=1)
    corpus = {"cat1": [_prompt()]}
    r1 = asyncio.run(abba_ab("http://a", "http://b", "m", corpus, cfg, log=lambda *a: None))
    _install_fake_stream_chat(monkeypatch)
    r2 = asyncio.run(abba_ab_extended("http://a", "http://b", "m", corpus, cfg, log=lambda *a: None, max_cycles=1))
    assert r2["mode"] == "abba"
    assert r2["order"] == [x for x, _ in ABBA_ORDER]
    assert len(r2["blocks"]) == 4
    assert [b["label"] for b in r2["blocks"]] == ["A1", "B1", "B2", "A2"]
    # same structure/summary shape as abba_ab
    assert set(r1.keys()) == set(r2.keys())
    assert r1["summary"].keys() == r2["summary"].keys()


def test_abba_extended_never_half_cycle(monkeypatch):
    # BBA-12 acceptance: never half cycle; all raw blocks remain.
    calls = _install_fake_stream_chat(monkeypatch)
    cfg = Config(warmup=0, abba_repetitions=1, abba_max_cycles=3, conf=0.95)
    corpus = {"cat1": [_prompt()]}
    r = asyncio.run(abba_ab_extended("http://a", "http://b", "m", corpus, cfg, log=lambda *a: None, max_cycles=3))
    # 3 full cycles * 4 blocks = 12 blocks
    assert r["extension"]["cycles_run"] in (1, 2, 3)
    assert len(r["blocks"]) == r["extension"]["cycles_run"] * 4
    labels = [b["label"] for b in r["blocks"]]
    for i in range(r["extension"]["cycles_run"]):
        assert labels[i*4:(i+1)*4] == ["A1", "B1", "B2", "A2"]
    # no half cycle: every cycle has all 4
    assert all(c["summary"]["pct_diff"] is not None for c in r["cycles"])


def test_abba_extended_upper_limit(monkeypatch):
    # BBA-12 acceptance: upper limit respected.
    _install_fake_stream_chat(monkeypatch)
    cfg = Config(warmup=0, abba_repetitions=1, abba_max_cycles=2)
    corpus = {"cat1": [_prompt()]}
    r = asyncio.run(abba_ab_extended("http://a", "http://b", "m", corpus, cfg, log=lambda *a: None, max_cycles=2))
    assert r["extension"]["planned_cycles"] == 2
    assert r["extension"]["cycles_run"] <= 2
    assert len(r["blocks"]) == r["extension"]["cycles_run"] * 4


def test_abba_extended_preserves_all_raw_blocks(monkeypatch):
    # BBA-12 acceptance: all raw blocks remain.
    _install_fake_stream_chat(monkeypatch)
    cfg = Config(warmup=0, abba_repetitions=1, abba_max_cycles=2)
    corpus = {"cat1": [_prompt()]}
    r = asyncio.run(abba_ab_extended("http://a", "http://b", "m", corpus, cfg, log=lambda *a: None, max_cycles=2))
    assert len(r["cycles"]) == r["extension"]["cycles_run"]
    # each cycle keeps its own blocks
    for c in r["cycles"]:
        assert [b["label"] for b in c["blocks"]] == ["A1", "B1", "B2", "A2"]
    # aggregated blocks carry cycle number
    assert all("cycle" in b for b in r["blocks"])


def test_abba_extended_ci_per_cycle_difference(monkeypatch):
    # BBA-12: CI unit is per-cycle B-A difference, not per request; no CI for 1 cycle.
    _install_fake_stream_chat(monkeypatch)
    cfg = Config(warmup=0, abba_repetitions=1, abba_max_cycles=1)
    corpus = {"cat1": [_prompt()]}
    r1 = asyncio.run(abba_ab_extended("http://a", "http://b", "m", corpus, cfg, log=lambda *a: None, max_cycles=1))
    # single cycle: no CI/significance claim from extension path; base abba_ab has no extension
    assert "extension" not in r1  # max_cycles=1 returns abba_ab() unchanged

    _install_fake_stream_chat(monkeypatch)
    cfg2 = Config(warmup=0, abba_repetitions=1, abba_max_cycles=2)
    r2 = asyncio.run(abba_ab_extended("http://a", "http://b", "m", corpus, cfg2, log=lambda *a: None, max_cycles=2))
    ext = r2["extension"]
    assert ext["statistics_unit"].startswith("B-A percent difference per full ABBA cycle")
    assert "Multiple looks" in ext["multiple_testing_note"]
    # 2 cycles => CI exists
    assert r2["summary"]["n_cycles"] == 2
    assert r2["summary"]["ci"] is not None
    assert r2["summary"]["ci"]["n_cycles"] == 2


# --- OWNER CONTRACT gap extension (OC-A-03) ---

def test_oc_a03_ci_only_from_complete_cycles():
    from betterbench.runner import _aggregate_abba_cycles
    complete = {"cycle": 1, "summary": {"a_med": 100.0, "b_med": 110.0,
                                        "pct_diff": 10.0}}
    partial = {"cycle": 2, "summary": {"a_med": 100.0, "b_med": None,
                                       "pct_diff": None}}
    agg = _aggregate_abba_cycles([complete, partial], "http://a", "http://b",
                                 "m", planned=2, threshold=1.0, conf=0.95,
                                 stop_reason="test")
    assert agg["summary"]["ci"] is None
    assert agg["summary"]["per_cycle_pct_diff"] == [10.0, None]
    assert agg["summary"]["significant"] is None


def test_oc_a03_incomplete_cycle_has_no_mean_fallback():
    from betterbench.runner import summarize_abba_blocks
    blocks = [
        {"label": "A1", "side": "a", "decode_tps": [100.0]},
        {"label": "B1", "side": "b", "decode_tps": [110.0]},
        {"label": "B2", "side": "b", "decode_tps": [120.0]},
        # A2 missing -> incomplete cycle, no unweighted mean of one A block
    ]
    s = summarize_abba_blocks(blocks)
    assert s["a_med"] is None and s["b_med"] is None
    assert s["pct_diff"] is None
    assert s.get("reason")


# --- additional BBA-12 acceptance checks (iceman) ---

import json
import pytest


def _fake_cycle(pct_diff, a_med=100.0):
    b_med = a_med * (1 + pct_diff / 100.0)
    blocks = []
    for label, side in ABBA_ORDER:
        med = a_med if side == "a" else b_med
        blocks.append({
            "label": label, "side": side, "endpoint": "ea" if side == "a" else "eb",
            "runs_ok": 1, "runs_failed": 0,
            "decode_tps": [med], "ttft_ms": [10.0], "gap_median_ms": [1.0],
            "decode_tps_med": med, "ttft_p95": 10.0,
            "tpot_p50_ms": 10.0, "tpot_p95_ms": 10.0,
            "ms_per_window": 10.0, "passes_per_s": 100.0,
            "window_basis": "client_stream_delivery",
            "engine_ms_per_window": None, "engine_passes_per_s": None,
        })
    return {
        "mode": "abba", "order": [l for l, _ in ABBA_ORDER],
        "endpoint_a": "ea", "endpoint_b": "eb", "model": "m",
        "blocks": blocks,
        "summary": {"a_med": a_med, "b_med": b_med, "pct_diff": pct_diff,
                    "drift_a_pct": 0.0, "drift_b_pct": 0.0},
        "server_gpu": None, "server_power": None,
    }


def test_abba_extended_stops_early_when_ci_narrow(monkeypatch):
    seq = [_fake_cycle(1.0), _fake_cycle(1.0), _fake_cycle(1.0)]
    calls = {"n": 0}

    async def fake_abba(*a, **k):
        i = calls["n"]; calls["n"] += 1; return seq[i]

    monkeypatch.setattr("betterbench.runner.abba_ab", fake_abba)
    res = asyncio.run(abba_ab_extended(
        "ea", "eb", "m", {"cat1": [_prompt()]},
        Config(warmup=0, abba_repetitions=1, conf=0.95, target_mde_pct=5.0),
        log=lambda *a: None, max_cycles=3))
    assert calls["n"] == 2  # early stop after 2nd full cycle
    assert res["extension"]["planned_cycles"] == 3
    assert res["extension"]["cycles_run"] == 2
    assert res["extension"]["stopped_early"] is True
    assert res["extension"]["stop_reason"] == "ci_narrow_enough"
    assert len(res["blocks"]) == 8
    assert [b["cycle"] for b in res["blocks"]] == [1, 1, 1, 1, 2, 2, 2, 2]


def test_abba_extended_significance_only_full_preplanned(monkeypatch):
    # early-stopped => not significance-eligible
    seq = [_fake_cycle(2.0), _fake_cycle(2.0), _fake_cycle(2.0)]
    calls = {"n": 0}
    async def fake_abba(*a, **k):
        i = calls["n"]; calls["n"] += 1; return seq[i]
    monkeypatch.setattr("betterbench.runner.abba_ab", fake_abba)
    res = asyncio.run(abba_ab_extended(
        "ea", "eb", "m", {"cat1": [_prompt()]},
        Config(warmup=0, abba_repetitions=1, conf=0.95, target_mde_pct=5.0),
        log=lambda *a: None, max_cycles=3))
    assert res["extension"]["stopped_early"] is True
    assert res["summary"]["significance_eligible"] is False
    assert res["summary"]["significant"] is None
    assert "Multiple looks" in res["extension"]["multiple_testing_note"]

    # planned==3, full preplanned count reached (CI stayed wide after 2 cycles):
    # adaptive 3rd-cycle gate was crossed (data-dependent) => no boolean significance.
    calls["n"] = 0
    seq2 = [_fake_cycle(2.0), _fake_cycle(2.1), _fake_cycle(1.9)]
    async def fake_abba2(*a, **k):
        i = calls["n"]; calls["n"] += 1; return seq2[i]
    monkeypatch.setattr("betterbench.runner.abba_ab", fake_abba2)
    res2 = asyncio.run(abba_ab_extended(
        "ea", "eb", "m", {"cat1": [_prompt()]},
        Config(warmup=0, abba_repetitions=1, conf=0.95, target_mde_pct=0.5),
        log=lambda *a: None, max_cycles=3))
    assert res2["extension"]["cycles_run"] == 3
    assert res2["extension"]["stopped_early"] is False
    assert res2["summary"]["significance_eligible"] is False
    assert res2["summary"]["significant"] is None
    assert "descriptive only" in res2["extension"]["multiple_testing_note"].lower()


def test_abba_extended_nonadaptive_full_plan_keeps_boolean_significance(monkeypatch):
    # planned==2 is non-adaptive: cycle 2 runs deterministically (no CI gate before it).
    # Full preplanned 2-cycle run keeps the existing boolean significance behavior.
    calls = {"n": 0}
    seq = [_fake_cycle(2.0), _fake_cycle(2.1)]
    async def fake_abba(*a, **k):
        i = calls["n"]; calls["n"] += 1; return seq[i]
    monkeypatch.setattr("betterbench.runner.abba_ab", fake_abba)
    res = asyncio.run(abba_ab_extended(
        "ea", "eb", "m", {"cat1": [_prompt()]},
        Config(warmup=0, abba_repetitions=1, conf=0.95, target_mde_pct=0.5),
        log=lambda *a: None, max_cycles=2))
    assert res["extension"]["planned_cycles"] == 2
    assert res["extension"]["cycles_run"] == 2
    assert res["extension"]["stopped_early"] is False
    assert res["summary"]["significance_eligible"] is True
    assert res["summary"]["significant"] is True
    assert isinstance(res["summary"]["significant"], bool)


def test_abba_extended_invalid_max_cycles():
    with pytest.raises(ValueError):
        asyncio.run(abba_ab_extended("ea", "eb", "m", {"cat1": [_prompt()]}, Config(), max_cycles=0))
    with pytest.raises(ValueError):
        asyncio.run(abba_ab_extended("ea", "eb", "m", {"cat1": [_prompt()]}, Config(), max_cycles=4))


def test_cli_abba_max_cycles_1_keeps_legacy_shape(server, tmp_path):
    from betterbench.cli import main
    out = tmp_path / "ab.json"
    main(["ab", "--endpoint-a", server(), "--endpoint-b", server(),
          "--model", "mock", "--abba", "--abba-max-cycles", "1", "--out", str(out)])
    ab = json.loads(out.read_text())
    assert ab["mode"] == "abba"
    assert ab["order"] == ["A1", "B1", "B2", "A2"]
    assert len(ab["blocks"]) == 4
    assert "extension" not in ab
    assert "cycles" not in ab


def test_t_crit_df1_95_exact_and_small_df_sample():
    # Blocking fix (Hy41 BBA-12): Cornish-Fisher gave df=1 95% ~9.71 (too narrow).
    # Exact two-sided t critical values (reference: standard t table / scipy).
    from betterbench.metrics import _t_crit
    assert abs(_t_crit(1, 0.95) - 12.706204736432095) < 1e-9
    assert abs(_t_crit(1, 0.90) - 6.313751514675041) < 1e-9
    assert abs(_t_crit(1, 0.99) - 63.65674116287158) < 1e-9
    # Stichprobe df=2,5 gegen Standardwerte (exakt tabelliert)
    assert abs(_t_crit(2, 0.95) - 4.302652729911275) < 1e-9
    assert abs(_t_crit(5, 0.95) - 2.5705818366147395) < 1e-9
    # df=10 not in small table -> Cornish-Fisher fallback (known small error)
    assert abs(_t_crit(10, 0.95) - 2.2281388519649385) < 0.01


def test_unsupported_confidence_is_rejected_not_defaulted():
    from betterbench.metrics import (_t_crit, paired_compare,
                                     paired_ci_halfwidth_pct,
                                     required_pairs_for_mde)
    a = [100.0, 101.0, 99.0, 102.0]
    b = [101.0, 100.0, 100.0, 103.0]
    for bad in (0.80, 0.999, float("nan"), float("inf"), True, "0.95"):
        with pytest.raises(ValueError, match="unsupported confidence"):
            paired_compare(a, b, conf=bad)
        with pytest.raises(ValueError, match="unsupported confidence"):
            _t_crit(1, bad)
        with pytest.raises(ValueError, match="unsupported confidence"):
            required_pairs_for_mde(0.1, 1.0, conf=bad)
        with pytest.raises(ValueError, match="unsupported confidence"):
            paired_ci_halfwidth_pct(a, b, conf=bad)
    for good in (0.90, 0.95, 0.99):
        assert paired_compare(a, b, conf=good).conf == good
        assert _t_crit(1, good) == _t_crit(1, float(good))


def test_invalid_confidence_rejected_in_config_and_cli(tmp_path):
    import json
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"conf": 0.8}))
    with pytest.raises(ValueError, match="unsupported confidence"):
        Config.load(path)
    with pytest.raises(ValueError, match="unsupported confidence"):
        Config(conf=0.8)
    from betterbench.cli import main
    with pytest.raises(SystemExit, match="unsupported confidence"):
        main(["ab", "--endpoint-a", "http://a.test/v1",
              "--endpoint-b", "http://b.test/v1", "--model", "mock",
              "--config", str(path), "--out", str(tmp_path / "out.json")])


def test_abba_extended_rejects_implausible_ci_width_threshold(monkeypatch):
    from betterbench.runner import abba_ab_extended
    from betterbench.config import Config
    from betterbench.corpus import Prompt
    # >100 pp is meaningless (would almost always early-stop) => hard reject, no silent clamp.
    with pytest.raises(ValueError, match="abba_ci_width_pct must be in"):
        asyncio.run(abba_ab_extended(
            "ea", "eb", "m", {"cat1": [_prompt()]},
            Config(warmup=0, abba_repetitions=1), log=lambda *a: None,
            max_cycles=2, ci_width_pct=101.0))
    with pytest.raises(ValueError, match="abba_ci_width_pct must be in"):
        asyncio.run(abba_ab_extended(
            "ea", "eb", "m", {"cat1": [_prompt()]},
            Config(warmup=0, abba_repetitions=1), log=lambda *a: None,
            max_cycles=2, ci_width_pct=0.0))
    # NaN/inf must be rejected (NaN compares falsely with <=/>= guards).
    with pytest.raises(ValueError, match="abba_ci_width_pct must be in"):
        asyncio.run(abba_ab_extended(
            "ea", "eb", "m", {"cat1": [_prompt()]},
            Config(warmup=0, abba_repetitions=1), log=lambda *a: None,
            max_cycles=2, ci_width_pct=float("nan")))
    with pytest.raises(ValueError, match="abba_ci_width_pct must be in"):
        asyncio.run(abba_ab_extended(
            "ea", "eb", "m", {"cat1": [_prompt()]},
            Config(warmup=0, abba_repetitions=1), log=lambda *a: None,
            max_cycles=2, ci_width_pct=float("inf")))
    with pytest.raises(ValueError, match="abba_ci_width_pct must be in"):
        asyncio.run(abba_ab_extended(
            "ea", "eb", "m", {"cat1": [_prompt()]},
            Config(warmup=0, abba_repetitions=1), log=lambda *a: None,
            max_cycles=2, ci_width_pct=float("-inf")))


def test_abba_extended_accepts_boundary_100(monkeypatch):
    # 100 pp is the documented hard upper bound and is allowed (not clamped).
    from betterbench.runner import abba_ab_extended
    from betterbench.config import Config
    from betterbench.corpus import Prompt
    seq = [_fake_cycle(1.0), _fake_cycle(1.0)]
    calls = {"n": 0}
    async def fake_abba(*a, **k):
        i = calls["n"]; calls["n"] += 1; return seq[i]
    monkeypatch.setattr("betterbench.runner.abba_ab", fake_abba)
    res = asyncio.run(abba_ab_extended(
        "ea", "eb", "m", {"cat1": [_prompt()]},
        Config(warmup=0, abba_repetitions=1, conf=0.95),
        log=lambda *a: None, max_cycles=2, ci_width_pct=100.0))
    assert res["extension"]["ci_width_pct_threshold"] == 100.0
    assert res["extension"]["cycles_run"] == 2


def test_abba_extended_early_stop_warning_contains_width_and_remaining(monkeypatch):
    from betterbench.runner import abba_ab_extended
    from betterbench.config import Config
    from betterbench.corpus import Prompt
    seq = [_fake_cycle(1.0), _fake_cycle(1.0), _fake_cycle(1.0)]
    calls = {"n": 0}
    async def fake_abba(*a, **k):
        i = calls["n"]; calls["n"] += 1; return seq[i]
    monkeypatch.setattr("betterbench.runner.abba_ab", fake_abba)
    res = asyncio.run(abba_ab_extended(
        "ea", "eb", "m", {"cat1": [_prompt()]},
        Config(warmup=0, abba_repetitions=1, conf=0.95, target_mde_pct=5.0),
        log=lambda *a: None, max_cycles=3))
    assert res["extension"]["stopped_early"] is True
    w = res["extension"]["early_stop_warning"]
    assert w is not None
    assert "2/3 cycles" in w
    assert "1 planned cycles remaining" in w
    assert "0 pp" in w or "CI width" in w
    assert "no alpha correction" in w.lower() or "No alpha correction" in w
