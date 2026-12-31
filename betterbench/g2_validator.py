"""G2 M0 run-dir validator (storage-contract v2 aware).

Paper-only acceptance gate for the G2 M0 measurement cells.  It reads the
immutable ``results/<run-id>/`` directories written by BetterBench's storage
contract and returns PASS/FAIL per cell plus an overall verdict.

Hard rules (no silent PASS): every required field is checked by path; missing
or malformed evidence is a FAIL naming that field.  Cold proof and warm series
are kept separate: ``cold_first`` records must show ``cache_n == 0`` and
``prompt_n == prompt_tokens``; warm records must not contain cold records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from . import storage
from .g2_spec import (
    ALLOWED_TIMING_KEYS, DECODE_CATEGORIES, OPTIONAL_TIMING_KEYS,
    PASS_RUNS, PREFILL_DEPTHS, PREFILL_MAX_TOKENS, REQUIRED_TIMING_KEYS,
    SERVER_COLD_MESSAGE,
)

SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
CELL_ORDER = ("run-0", "run-1", "run-2", "run-3")
PASS_CELLS = tuple(f"run-{n}" for n in range(1, PASS_RUNS + 1))
REQUIRED_COMMENT_KEYS = ("url", "repo", "branch", "commit", "patch")
REQUIRED_PROVENANCE_FIELDS = (
    "schema_version", "run_id", "created_at", "betterbench_version", "flags",
    "host", "comment", "comment_keys", "status", "binary_sha256",
    "pack_sha256", "measurement_schema", "clock_id", "origin_ns",
    "client_gpu_snapshot", "server_gpu_snapshot", "artifacts",
)


def _issue(issues: list[dict], field: str, message: str) -> None:
    issues.append({"field": field, "message": message})


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def _load_json(path: Path, field: str, issues: list[dict]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _issue(issues, field, f"unreadable or invalid JSON: {exc}")
        return None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_timings(label: str, timings: Any, prompt_tokens: Any,
                      issues: list[dict]) -> frozenset[str] | None:
    """Validate one ``timings`` dict and return its key set."""
    if not isinstance(timings, dict):
        _issue(issues, f"{label}.timings", "missing or not an object")
        return None
    keys = frozenset(timings.keys())
    for key in REQUIRED_TIMING_KEYS:
        if key not in timings:
            _issue(issues, f"{label}.timings.{key}", "missing required timing key")
    for key in sorted(keys - ALLOWED_TIMING_KEYS):
        _issue(issues, f"{label}.timings.{key}",
               "unexpected timing key outside the 7 required + 6 optional set")
    if "cache_n" in timings:
        cn = timings.get("cache_n")
        if not _is_int(cn):
            _issue(issues, f"{label}.timings.cache_n",
                   f"must be integer 0, got {cn!r}")
        elif cn != 0:
            _issue(issues, f"{label}.timings.cache_n",
                   f"cold proof requires cache_n == 0, got {cn}")
    if "prompt_n" in timings:
        pn = timings.get("prompt_n")
        if not _is_int(pn) or pn <= 0:
            _issue(issues, f"{label}.timings.prompt_n",
                   f"must be positive integer, got {pn!r}")
        elif not _is_int(prompt_tokens) or pn != prompt_tokens:
            _issue(issues, f"{label}.timings.prompt_n",
                   f"prompt_n ({pn}) != prompt_tokens ({prompt_tokens!r})")
    for key in ("prompt_ms", "prompt_per_second", "predicted_ms",
                "predicted_per_second"):
        if key in timings:
            val = timings.get(key)
            if not _is_number(val) or float(val) <= 0:
                _issue(issues, f"{label}.timings.{key}",
                       f"must be finite number > 0, got {val!r}")
    if "predicted_n" in timings:
        val = timings.get("predicted_n")
        if not _is_int(val) or val <= 0:
            _issue(issues, f"{label}.timings.predicted_n",
                   f"must be positive integer, got {val!r}")
    # Optional keys are allowed by the 7+6 contract; if supplied, reject NaN/inf
    # for the numeric timing fields without demanding their presence.
    for key in OPTIONAL_TIMING_KEYS:
        if key in timings and key not in ("decode_windows", "decode_window_tokens"):
            val = timings.get(key)
            if val is not None and not _is_number(val):
                _issue(issues, f"{label}.timings.{key}",
                       f"optional timing must be finite number, got {val!r}")
    return keys


def _validate_record_basics(label: str, rec: Any, issues: list[dict]) -> None:
    if not isinstance(rec, dict):
        _issue(issues, label, "record missing or not an object")
        return
    if rec.get("ok") is not True:
        _issue(issues, f"{label}.ok", f"must be true, got {rec.get('ok')!r}")
    if rec.get("completed") is not True:
        _issue(issues, f"{label}.completed",
               f"must be true, got {rec.get('completed')!r}")
    vi = rec.get("validation_issues")
    if not isinstance(vi, list):
        _issue(issues, f"{label}.validation_issues",
               "missing or not a list")
    elif vi:
        _issue(issues, f"{label}.validation_issues",
               f"must be empty for a PASS record, got {vi!r}")
    if rec.get("schema_version") != 4:
        _issue(issues, f"{label}.schema_version",
               f"must be 4, got {rec.get('schema_version')!r}")


def _validate_config(report: dict, cell: str, issues: list[dict]) -> None:
    cfg = report.get("config")
    if not isinstance(cfg, dict):
        _issue(issues, "report.config", "missing or not an object")
        return
    expected_int = 1 if cell == "run-0" else 3
    checks = {
        "runs_per_category": expected_int,
        "warmup": 2,
        "prefill_warmup": 2,
        "prefill_runs": expected_int,
        "prefill_depths": list(PREFILL_DEPTHS),
        "prefill_max_tokens": PREFILL_MAX_TOKENS,
        "unique_nonce": True,
        "greedy": True,
        "seed": 42,
        "run_single_stream": True,
        "run_prefill": True,
        "run_concurrency": False,
        "run_cache": False,
        "system_sampling": True,
        "system_sample_interval_s": 1.0,
    }
    for key, want in checks.items():
        if key not in cfg:
            _issue(issues, f"report.config.{key}", "missing config field")
        elif cfg.get(key) != want:
            _issue(issues, f"report.config.{key}",
                   f"must be {want!r}, got {cfg.get(key)!r}")


def _validate_server_cold_proof(report: dict, issues: list[dict]) -> str | None:
    cold = report.get("cold")
    if not isinstance(cold, dict):
        _issue(issues, "report.cold", "missing or not an object")
        cold = {}
    load_s = cold.get("load_s")
    if not _is_number(load_s) or float(load_s) <= 0:
        _issue(issues, "report.cold.load_s",
               f"must be finite > 0, got {load_s!r}")

    sa = report.get("server_adapter")
    if not isinstance(sa, dict):
        _issue(issues, "report.server_adapter", "missing or not an object")
        sa = {}
    sa_load = sa.get("load_s")
    if not _is_number(sa_load) or float(sa_load) <= 0:
        _issue(issues, "report.server_adapter.load_s",
               f"must be finite > 0, got {sa_load!r}")
    elif _is_number(load_s) and float(sa_load) != float(load_s):
        _issue(issues, "report.server_adapter.load_s",
               f"must equal cold.load_s ({load_s!r}), got {sa_load!r}")
    engine = sa.get("engine") if isinstance(sa.get("engine"), dict) else {}
    eng_load = engine.get("load_s")
    if not _is_number(eng_load) or float(eng_load) <= 0:
        _issue(issues, "report.server_adapter.engine.load_s",
               f"must be finite > 0, got {eng_load!r}")
    elif _is_number(sa_load) and float(eng_load) != float(sa_load):
        _issue(issues, "report.server_adapter.engine.load_s",
               f"must equal server_adapter.load_s ({sa_load!r}), got {eng_load!r}")
    inst = sa.get("engine_instance_id")
    if not isinstance(inst, str) or not inst.strip():
        _issue(issues, "report.server_adapter.engine_instance_id",
               "missing engine instance ID")
        inst = None
    warm = sa.get("warm") if isinstance(sa.get("warm"), dict) else {}
    if warm.get("verified") is not False:
        _issue(issues, "report.server_adapter.warm.verified",
               f"must be false (server reports cold), got {warm.get('verified')!r}")
    if sa.get("warm_verified") is not False:
        _issue(issues, "report.server_adapter.warm_verified",
               f"must be false (dual-emit flat mirror), got {sa.get('warm_verified')!r}")

    cw = report.get("cold_warm")
    if not isinstance(cw, dict):
        _issue(issues, "report.cold_warm", "missing or not an object")
        cw = {}
    wv = cw.get("warm_verification")
    if not isinstance(wv, dict):
        _issue(issues, "report.cold_warm.warm_verification",
               "missing or not an object")
    else:
        if wv.get("status") != "server_reports_cold":
            _issue(issues, "report.cold_warm.warm_verification.status",
                   f"must be 'server_reports_cold', got {wv.get('status')!r}")
        if wv.get("source") != "server_adapter":
            _issue(issues, "report.cold_warm.warm_verification.source",
                   f"must be 'server_adapter', got {wv.get('source')!r}")
    reasons = cw.get("contaminated_reasons")
    if not isinstance(reasons, list):
        _issue(issues, "report.cold_warm.contaminated_reasons",
               "missing or not a list")
    elif reasons != [SERVER_COLD_MESSAGE]:
        _issue(issues, "report.cold_warm.contaminated_reasons",
               "must contain exclusively the single server-cold message "
               f"{SERVER_COLD_MESSAGE!r}, got {reasons!r}")
    if cw.get("cold_contaminated") is not True:
        _issue(issues, "report.cold_warm.cold_contaminated",
               "expected true in M0 (warm-headline gate; server reports cold); "
               "M0 PASS must not demand false")
    hits = cw.get("prefix_cache_hits")
    if not isinstance(hits, dict):
        _issue(issues, "report.cold_warm.prefix_cache_hits",
               "missing or not an object")
    else:
        for phase in ("single_stream", "prefill"):
            if phase not in hits:
                _issue(issues, f"report.cold_warm.prefix_cache_hits.{phase}",
                       "missing prefix cache hit counter")
        for phase, val in hits.items():
            if not _is_int(val) or val != 0:
                _issue(issues, f"report.cold_warm.prefix_cache_hits.{phase}",
                       f"must be 0, got {val!r}")
    pre = cw.get("preconditions")
    if not isinstance(pre, dict):
        _issue(issues, "report.cold_warm.preconditions",
               "missing or not an object")
    else:
        for phase in ("single_stream", "prefill"):
            item = pre.get(phase)
            if not isinstance(item, dict):
                _issue(issues, f"report.cold_warm.preconditions.{phase}",
                       "missing precondition block")
            elif item.get("met") is not True:
                _issue(issues, f"report.cold_warm.preconditions.{phase}.met",
                       f"warm precondition not met: {item!r}")
    return inst


def _validate_cold_records(
        report: dict, issues: list[dict],
        reference_key_set: frozenset[str] | None = None
) -> tuple[frozenset[str] | None, list[tuple[str, frozenset[str]]]]:
    """Validate the 4 decode + 2 prefill cold_first records (6 total)."""
    record_sets: list[tuple[str, frozenset[str]]] = []
    cold = report.get("cold") if isinstance(report.get("cold"), dict) else {}
    cold_single = cold.get("single_stream")
    if not isinstance(cold_single, dict):
        _issue(issues, "report.cold.single_stream", "missing or not an object")
        cold_single = {}
    for cat in DECODE_CATEGORIES:
        label = f"report.cold.single_stream.{cat}"
        rec = cold_single.get(cat)
        if not isinstance(rec, dict):
            _issue(issues, label, "missing cold_first decode record")
            continue
        _validate_record_basics(label, rec, issues)
        pt = rec.get("prompt_tokens")
        if not _is_int(pt) or pt <= 0:
            _issue(issues, f"{label}.prompt_tokens",
                   f"must be positive integer, got {pt!r}")
        for key in ("ttft_ms", "wall_ms", "decode_wall_ms"):
            val = rec.get(key)
            if not _is_number(val) or float(val) <= 0:
                _issue(issues, f"{label}.{key}",
                       f"must be finite > 0, got {val!r}")
        ct = rec.get("completion_tokens")
        if not _is_int(ct) or ct <= 0:
            _issue(issues, f"{label}.completion_tokens",
                   f"must be positive integer, got {ct!r}")
        keys = _validate_timings(label, rec.get("timings"), pt, issues)
        if keys is not None:
            record_sets.append((label, keys))

    prefill = report.get("prefill")
    if not isinstance(prefill, list):
        _issue(issues, "report.prefill", "missing or not a list")
        prefill = []
    by_depth: dict[int, list[dict]] = {}
    for item in prefill:
        if isinstance(item, dict) and _is_int(item.get("target_depth")):
            by_depth.setdefault(item["target_depth"], []).append(item)
    for depth in PREFILL_DEPTHS:
        label = f"report.prefill[{depth}]"
        entries = by_depth.get(depth, [])
        if len(entries) != 1:
            _issue(issues, label,
                   f"expected exactly one prefill entry for depth {depth}, "
                   f"got {len(entries)}")
            continue
        entry = entries[0]
        cf = entry.get("cold_first")
        if not isinstance(cf, dict):
            _issue(issues, f"{label}.cold_first", "missing or not an object")
            continue
        pt = cf.get("prompt_tokens")
        if not _is_int(pt) or pt <= 0:
            _issue(issues, f"{label}.cold_first.prompt_tokens",
                   f"must be positive integer, got {pt!r}")
        for key in ("ttft_ms", "pp_tps"):
            val = cf.get(key)
            if not _is_number(val) or float(val) <= 0:
                _issue(issues, f"{label}.cold_first.{key}",
                       f"must be finite > 0, got {val!r}")
        keys = _validate_timings(
            f"{label}.cold_first", cf.get("timings"), pt, issues)
        if keys is not None:
            record_sets.append((f"{label}.cold_first", keys))

    if len(record_sets) != 6:
        _issue(issues, "report.cold.record_count",
               f"expected 6 cold_first records (4 decode + 2 prefill), got {len(record_sets)}")

    run_key_set: frozenset[str] | None = None
    if record_sets:
        first_label, first_keys = record_sets[0]
        run_key_set = first_keys
        for label, keys in record_sets[1:]:
            if keys != first_keys:
                _issue(issues, f"{label}.timings.key_set",
                       "cold key set differs from "
                       f"{first_label}: missing={sorted(first_keys - keys)}, "
                       f"extra={sorted(keys - first_keys)}")
                run_key_set = None
        if reference_key_set is not None:
            for label, keys in record_sets:
                if keys != reference_key_set:
                    _issue(issues, f"{label}.timings.key_set",
                           "cold key set differs from run-0 reference: "
                           f"missing={sorted(reference_key_set - keys)}, "
                           f"extra={sorted(keys - reference_key_set)}")
                    run_key_set = None
    return run_key_set, record_sets


def _validate_warm_separation(report: dict, issues: list[dict]) -> None:
    """Warm measurements must live separately and never contain cold records."""
    cfg = report.get("config") if isinstance(report.get("config"), dict) else {}
    runs_per_category = cfg.get("runs_per_category")
    prefill_runs = cfg.get("prefill_runs")
    cold = report.get("cold") if isinstance(report.get("cold"), dict) else {}
    cold_single = cold.get("single_stream") if isinstance(cold.get("single_stream"), dict) else {}
    warm_single = report.get("single_stream")
    if not isinstance(warm_single, dict):
        _issue(issues, "report.single_stream", "missing warm single_stream object")
        warm_single = {}
    for cat in DECODE_CATEGORIES:
        label = f"report.single_stream.{cat}"
        recs = warm_single.get(cat)
        if not isinstance(recs, list):
            _issue(issues, label, "missing warm record list")
            continue
        if _is_int(runs_per_category) and len(recs) != runs_per_category:
            _issue(issues, label,
                   f"warm run count {len(recs)} != runs_per_category {runs_per_category}")
        cold_rec = cold_single.get(cat)
        for idx, rec in enumerate(recs):
            if isinstance(rec, dict) and isinstance(cold_rec, dict) and rec == cold_rec:
                _issue(issues, f"{label}[{idx}]",
                       "warm_mixing: cold_first record appears in warm single_stream")
            if isinstance(rec, dict) and rec.get("cold_first"):
                _issue(issues, f"{label}[{idx}].cold_first",
                       "warm record carries a cold_first marker (mixed series)")

    prefill = report.get("prefill")
    if not isinstance(prefill, list):
        _issue(issues, "report.prefill", "missing warm prefill list")
        return
    for entry in prefill:
        if not isinstance(entry, dict):
            continue
        depth = entry.get("target_depth")
        label = f"report.prefill[{depth}]"
        for key in ("ttft_ms", "pp_tps", "prompt_tokens"):
            vals = entry.get(key)
            if not isinstance(vals, list):
                _issue(issues, f"{label}.{key}",
                       "warm prefill series missing or not a list")
                continue
            if _is_int(prefill_runs) and len(vals) != prefill_runs:
                _issue(issues, f"{label}.{key}",
                       f"warm prefill count {len(vals)} != prefill_runs {prefill_runs}")
            for idx, val in enumerate(vals):
                if isinstance(val, dict):
                    _issue(issues, f"{label}.{key}[{idx}]",
                           "warm_mixing: non-scalar/cold object inside warm prefill series")
                elif key != "prompt_tokens" and not _is_number(val):
                    _issue(issues, f"{label}.{key}[{idx}]",
                           f"warm prefill value must be finite number, got {val!r}")


def _validate_power_log(run_dir: Path, prov: Any, issues: list[dict]) -> None:
    ref_path = run_dir / "power-log-ref.json"
    ref = _load_json(ref_path, "power-log-ref.json", issues)
    if not isinstance(ref, dict):
        return
    if ref.get("status") != "copied":
        _issue(issues, "power-log-ref.json.status",
               f"must be 'copied', got {ref.get('status')!r}")
    copy_rel = ref.get("copy")
    if not isinstance(copy_rel, str) or not copy_rel:
        _issue(issues, "power-log-ref.json.copy", "missing copied power-log path")
        return
    copy_path = (run_dir / copy_rel).resolve()
    try:
        copy_path.relative_to(run_dir.resolve())
    except ValueError:
        _issue(issues, "power-log-ref.json.copy",
               f"path escapes run dir: {copy_rel!r}")
        return
    if not copy_path.is_file():
        _issue(issues, f"power-log-ref.json.copy({copy_rel})",
               "copied power log file missing")
        return
    data = copy_path.read_bytes()
    if not data:
        _issue(issues, f"power-log-ref.json.copy({copy_rel})",
               "copied power log is empty")
    if not any(line.strip() for line in data.splitlines()):
        _issue(issues, f"power-log-ref.json.copy({copy_rel})",
               "copied power log has no non-empty rows")
    digest = _sha256_bytes(data)
    if ref.get("sha256") != digest:
        _issue(issues, "power-log-ref.json.sha256",
               f"sha256 mismatch: ref={ref.get('sha256')!r} actual={digest}")
    if ref.get("bytes") != len(data):
        _issue(issues, "power-log-ref.json.bytes",
               f"byte count mismatch: ref={ref.get('bytes')!r} actual={len(data)}")
    if isinstance(prov, dict):
        artifacts = prov.get("artifacts")
        if not isinstance(artifacts, dict):
            _issue(issues, "provenance.artifacts", "missing artifacts object")
        else:
            art = artifacts.get(copy_rel)
            if not isinstance(art, dict):
                _issue(issues, f"provenance.artifacts[{copy_rel}]",
                       "power-log copy missing from provenance artifacts")
            else:
                if art.get("sha256") != digest:
                    _issue(issues, f"provenance.artifacts[{copy_rel}].sha256",
                           "artifact sha256 does not match power log copy")
                if art.get("bytes") != len(data):
                    _issue(issues, f"provenance.artifacts[{copy_rel}].bytes",
                           "artifact byte count does not match power log copy")


def _validate_provenance(run_dir: Path, report: Any, prov: Any,
                         cell: str, issues: list[dict]) -> None:
    if not isinstance(prov, dict):
        _issue(issues, "provenance.json", "missing or not an object")
        return
    for issue in storage.validate_provenance(prov):
        _issue(issues, "provenance", issue)
    for key in REQUIRED_PROVENANCE_FIELDS:
        if key not in prov:
            _issue(issues, f"provenance.{key}", "missing provenance field")
    if prov.get("schema_version") != 4:
        _issue(issues, "provenance.schema_version",
               f"must be 4, got {prov.get('schema_version')!r}")
    comment = prov.get("comment")
    if storage.comment_missing(comment):
        _issue(issues, "provenance.comment",
               "mandatory --comment is missing or blank")
    keys = prov.get("comment_keys")
    if not isinstance(keys, dict):
        _issue(issues, "provenance.comment_keys", "missing or not an object")
    else:
        for key in REQUIRED_COMMENT_KEYS:
            val = keys.get(key)
            if not isinstance(val, str) or not val.strip():
                _issue(issues, f"provenance.comment_keys.{key}",
                       f"missing comment prefix value {key}:")
    if isinstance(report, dict) and report.get("comment") != comment:
        _issue(issues, "report.comment",
               "report comment does not match provenance comment")
    for key in ("binary_sha256", "pack_sha256"):
        val = prov.get(key)
        if not isinstance(val, str) or not SHA256_HEX.match(val):
            _issue(issues, f"provenance.{key}",
                   f"must be a concrete 64-hex SHA-256, got {val!r}")
    if prov.get("status") != "complete":
        _issue(issues, "provenance.status",
               f"must be 'complete', got {prov.get('status')!r}")
    if cell in PASS_CELLS and prov.get("baseline_ref") != "run-0":
        _issue(issues, "provenance.baseline_ref",
               f"pass cell must reference run-0, got {prov.get('baseline_ref')!r}")
    srv = prov.get("server_gpu_snapshot")
    if not isinstance(srv, dict):
        _issue(issues, "provenance.server_gpu_snapshot", "missing or not an object")
    else:
        if srv.get("start") is not None or srv.get("end") is not None:
            _issue(issues, "provenance.server_gpu_snapshot",
                   "must stay null (server GPU not queried from client)")
        if srv.get("reason") != "server_gpu_not_queried":
            _issue(issues, "provenance.server_gpu_snapshot.reason",
                   f"must be 'server_gpu_not_queried', got {srv.get('reason')!r}")
    artifacts = prov.get("artifacts")
    if not isinstance(artifacts, dict):
        _issue(issues, "provenance.artifacts", "missing or not an object")
        return
    for name in ("report.json", "report.md", "power-log-ref.json"):
        art = artifacts.get(name)
        if not isinstance(art, dict):
            _issue(issues, f"provenance.artifacts[{name}]",
                   "required run artifact missing from provenance")
            continue
        p = run_dir / name
        if not p.is_file():
            _issue(issues, name, "artifact file missing in run dir")
            continue
        data = p.read_bytes()
        if art.get("sha256") != _sha256_bytes(data):
            _issue(issues, f"provenance.artifacts[{name}].sha256",
                   "artifact sha256 mismatch")
        if art.get("bytes") != len(data):
            _issue(issues, f"provenance.artifacts[{name}].bytes",
                   "artifact byte count mismatch")


def validate_run_dir(run_dir: str | Path, *, cell: str | None = None,
                     reference_key_set: frozenset[str] | None = None) -> dict:
    """Validate one immutable run directory. Returns PASS/FAIL and issues."""
    path = Path(run_dir)
    cell_name = cell or path.name
    issues: list[dict] = []
    if not path.is_dir():
        _issue(issues, "run_dir", f"run directory missing: {path}")
        return {"cell": cell_name, "run_dir": str(path), "status": "FAIL",
                "issues": issues, "cold_key_set": None, "instance_id": None}
    report = _load_json(path / "report.json", "report.json", issues)
    prov = _load_json(path / "provenance.json", "provenance.json", issues)
    if not (path / "report.md").is_file():
        _issue(issues, "report.md", "missing report.md in run dir")
    if not (path / "report.html").is_file():
        # HTML is optional in storage v2; note only as an issue if absent? The
        # G2 plan runs without --no-html, so require it for citation evidence.
        _issue(issues, "report.html", "missing report.html in run dir")

    run_key_set = None
    instance_id = None
    if not isinstance(report, dict):
        _issue(issues, "report.json", "report root must be an object")
    else:
        if report.get("status") != "complete":
            _issue(issues, "report.status",
                   f"must be 'complete', got {report.get('status')!r}")
        if report.get("schema_version") != 4:
            _issue(issues, "report.schema_version",
                   f"must be 4, got {report.get('schema_version')!r}")
        if report.get("partial_reason") is not None:
            _issue(issues, "report.partial_reason",
                   f"must be null for complete run, got {report.get('partial_reason')!r}")
        _validate_config(report, cell_name, issues)
        instance_id = _validate_server_cold_proof(report, issues)
        run_key_set, _ = _validate_cold_records(report, issues, reference_key_set)
        _validate_warm_separation(report, issues)

    _validate_provenance(path, report, prov, cell_name, issues)
    _validate_power_log(path, prov, issues)

    return {
        "cell": cell_name,
        "run_dir": str(path),
        "status": "PASS" if not issues else "FAIL",
        "issues": issues,
        "cold_key_set": sorted(run_key_set) if run_key_set is not None else None,
        "instance_id": instance_id,
    }


def validate_cells(cells: dict[str, str | Path]) -> dict:
    """Validate the M0 cell sequence and return per-cell + overall verdict."""
    overall_issues: list[dict] = []
    missing = [c for c in CELL_ORDER if c not in cells]
    for c in missing:
        _issue(overall_issues, f"cells.{c}", "missing M0 cell run directory")
    results: list[dict] = []
    reference_key_set = None
    if "run-0" in cells:
        r0 = validate_run_dir(cells["run-0"], cell="run-0")
        results.append(r0)
        if r0["cold_key_set"] is not None:
            reference_key_set = frozenset(r0["cold_key_set"])
    for c in CELL_ORDER[1:]:
        if c not in cells:
            continue
        results.append(validate_run_dir(
            cells[c], cell=c, reference_key_set=reference_key_set))

    # Fresh process per cell: the engine instance ID must be unique.
    seen_instances: dict[str, str] = {}
    for res in results:
        inst = res.get("instance_id")
        if not inst:
            continue
        if inst in seen_instances:
            res["issues"].append({
                "field": "report.server_adapter.engine_instance_id",
                "message": f"duplicate engine instance ID {inst!r} also in "
                           f"{seen_instances[inst]} (fresh process per cell required)"})
            res["status"] = "FAIL"
        else:
            seen_instances[inst] = res["cell"]

    for res in results:
        if res["status"] != "PASS":
            continue
    if missing:
        pass
    elif any(r["status"] != "PASS" for r in results):
        _issue(overall_issues, "cells", "one or more M0 cells FAIL")
    elif reference_key_set is None:
        _issue(overall_issues, "cells.run-0", "no reference cold key set available")
    for res in results:
        if res["status"] != "PASS":
            _issue(overall_issues, f"cells.{res['cell']}",
                   f"cell FAIL with {len(res['issues'])} issue(s)")
    overall = "PASS" if not overall_issues and not missing and len(results) == 4 \
        and all(r["status"] == "PASS" for r in results) else "FAIL"
    return {
        "plan_version": "g2-m0-plan-v2",
        "overall": overall,
        "issues": overall_issues,
        "cells": results,
    }


def _parse_run_arg(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected CELL=RUN_DIR")
    cell, path = value.split("=", 1)
    if not cell or not path:
        raise argparse.ArgumentTypeError("expected CELL=RUN_DIR")
    return cell, path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Validate G2 M0 run directories against the M0 acceptance gate.")
    p.add_argument("--run", action="append", type=_parse_run_arg, required=True,
                   metavar="CELL=RUN_DIR",
                   help="e.g. --run run-0=/path/to/results/<run-id>")
    p.add_argument("--json-out", default=None,
                   help="optional path to write the verdict JSON")
    args = p.parse_args(argv)
    cells = dict(args.run)
    verdict = validate_cells(cells)
    text = json.dumps(verdict, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if verdict["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
