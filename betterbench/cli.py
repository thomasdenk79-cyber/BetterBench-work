"""BetterBench command line: run · report · compare (files | no args = interactive session) · ab."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import secrets
import sys
import time
from pathlib import Path

from . import CORPUS_VERSION, RESULTS_SCHEMA, __version__
from .client import get_model_context, probe_endpoint
from .config import REASONING_EFFORTS, Config
from .corpus import load_corpus, order_corpus
from .compat import build_compat
from .env import corpus_content_hash, derive_warm_cold, fingerprint
from .engine_fields import summarize_engine_fields
from .hardening import (DETAILS, analyze_cold_warm, build_cold_block,
                        normalize_detail)
from .machine import (collect_machine, concurrency_gate_issues,
                      is_synthetic_server_meta)
from .metrics import paired_compare, validate_conf
from .atomic_io import _atomic_write
from .html_report import render_html
from .report import (build_measurement, render_ab_markdown, render_markdown,
                     sample_gate)
from .schema_check import validate_results
from .smart_schema import validate_smart_run
from .server_adapter import validate_server_adapter
from .runner import (abba_ab, abba_ab_extended, concurrency_sweep, paired_ab, prefill_sweep,
                     single_stream)
from .multiturn import cache_sweep, multiturn_descriptor
from .prefill import prefill_descriptor
from .runs import allocate_run_dir, betterbench_home, RUNS_SUBDIR
from .sysmetrics import SystemSampler
from . import update
from . import storage
from . import power
from .power import PowerLogError


# `--quick` preset: a short smoke run, not a publishable measurement.
QUICK_PASSES = 5
QUICK_WARMUP = 1


def _kv(value: str) -> tuple[str, str]:
    key, sep, val = value.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    return key.strip(), val.strip()


def _positive_int(value: str) -> int:
    if not value.lstrip("+").isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(
            f"expected a whole number of 1 or more, got {value!r}")
    return int(value)


def _non_negative_int(value: str) -> int:
    if not value.lstrip("+").isdigit():
        raise argparse.ArgumentTypeError(
            f"expected a whole number of 0 or more, got {value!r}")
    return int(value)


def _json_object(value: str) -> dict:
    try:
        obj = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"expected a JSON object, got {value!r}: {e}")
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError(
            f"expected a JSON object, got {type(obj).__name__}")
    return obj


def _load(cfg_path, overrides: dict) -> Config:
    try:
        cfg = Config.load(cfg_path)
    except ValueError as e:
        sys.exit(str(e))
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    try:
        validate_conf(cfg.conf)
    except ValueError as e:
        sys.exit(str(e))
    if cfg.reasoning_effort is not None and cfg.reasoning_effort not in REASONING_EFFORTS:
        sys.exit(f"reasoning_effort must be null or one of {', '.join(REASONING_EFFORTS)}")
    try:
        cfg.report_detail = normalize_detail(cfg.report_detail)
    except ValueError as e:
        sys.exit(str(e))
    if (not isinstance(cfg.system_sample_interval_s, (int, float))
            or cfg.system_sample_interval_s < 0.1):
        sys.exit("system_sample_interval_s must be a number >= 0.1")
    return cfg


def _html_path(out: str, html_out: str | None) -> Path:
    return Path(html_out) if html_out else Path(out).with_suffix(".html")


def _apply_transport_compatibility(args, cfg) -> None:
    """Fail-open sampling compatibility; default behavior is unchanged."""
    if getattr(args, "no_top_k", False):
        cfg.top_k = None
        args._top_k_omitted = True


def _top_k_provenance(args) -> dict | None:
    if not getattr(args, "_top_k_omitted", False):
        return None
    return {
        "top_k": None,
        "top_k_reason": ("--no-top-k: omitted from every chat-completions "
                         "payload for openai-responses compatibility; no "
                         "replacement value was invented"),
    }


def _atomic_write_bundle(items: list[tuple[Path, str]]) -> None:
    """Stage every artifact, then publish all of them together.

    A failure while staging (e.g. an output path that is a directory) leaves
    every existing report/provenance file untouched and no stray temps.
    """
    staged: list[tuple[Path, Path]] = []
    try:
        for path, text in items:
            path = Path(path)
            if path.is_dir():
                raise OSError(f"output path is a directory: {path}")
            tmp = path.with_name(
                f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            staged.append((tmp, path))
        for tmp, path in staged:
            os.replace(tmp, path)
    except BaseException:
        for tmp, _ in staged:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _hash_sources(args, server_meta: dict | None = None) -> tuple[str | None, str | None]:
    note = dict(getattr(args, "note", None) or [])
    meta = server_meta if isinstance(server_meta, dict) else {}
    binary = (getattr(args, "binary_sha256", None) or meta.get("binary_sha256")
              or note.get("binary_sha256"))
    pack = (getattr(args, "pack_sha256", None) or meta.get("pack_sha256")
            or note.get("pack_sha256"))
    return binary, pack


def _power_log_source(args) -> str | None:
    direct = getattr(args, "power_log", None)
    if direct:
        return direct
    return dict(getattr(args, "note", None) or []).get("power_log")


def _validate_power_log(args) -> None:
    """Fail closed before measuring when a supplied --power-log is unreadable."""
    source = _power_log_source(args)
    if not source:
        return
    try:
        power.read_power_log(source)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")


def _attach_power(report: dict, args, groups: dict | None = None) -> None:
    """Parse the supplied 1-Hz power CSV into report[power_series/energy]."""
    source = _power_log_source(args)
    if not source:
        report["power_series"] = {
            "schema": power.POWER_SERIES_SCHEMA,
            "available": False,
            "reason": power.NO_POWER_REASON,
            "unit": "W", "time_unit": "s", "n": 0, "interval_s": None,
            "t0": None, "t0_epoch_s": None, "duration_s": None,
            "mean_w": None, "min_w": None, "max_w": None,
            "gpu_index": None, "gpu_uuid": None,
            "gpu_count": 0, "gpu_uuids": [], "gpus": {},
            "samples": [], "rows_skipped": 0, "duplicate_rows": 0,
        }
        energy = {"unit": "J", "method": "trapezoid",
                  "available": False, "reason": power.NO_POWER_REASON}
        if groups:
            empty_result = {
                "start": None, "end": None, "duration_s": None,
                "covered_s": None, "coverage_fraction": None,
                "energy_j": None,
                "energy_per_token_j": None, "tokens": None,
                "token_basis": None, "reason": power.NO_POWER_REASON}
            for group_name, value in groups.items():
                if group_name == "total":
                    spec = value if isinstance(value, dict) else {}
                    energy["total"] = {
                        **empty_result,
                        "start": spec.get("start"), "end": spec.get("end"),
                        "tokens": spec.get("tokens"),
                        "token_basis": spec.get("token_basis")}
                else:
                    windows = value if isinstance(value, dict) else {}
                    energy[group_name] = {
                        name: {**empty_result,
                               "start": spec.get("start"),
                               "end": spec.get("end"),
                               "tokens": spec.get("tokens"),
                               "token_basis": spec.get("token_basis")}
                        for name, spec in windows.items()}
        report["power_energy"] = energy
        return
    try:
        data = power.read_power_log(source)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    series = power.parse_power_csv(data.decode("utf-8", "replace"))
    series["source_sha256"] = storage.sha256_bytes(data)
    series["source_bytes"] = len(data)
    report["power_series"] = series
    energy: dict = {"unit": "J", "method": "trapezoid",
                    "basis": "trapezoid integral of linear P(t) between 1-Hz samples",
                    "available": bool(series.get("available")),
                    "reason": series.get("reason")}
    if groups:
        for group_name, value in groups.items():
            if group_name == "total":
                spec = value if isinstance(value, dict) else {}
                energy["total"] = power.energy_windows(
                    series, {"total": spec}).get("total", {
                        "energy_j": None, "energy_per_token_j": None,
                        "reason": "total window not supplied"})
            else:
                windows = value if isinstance(value, dict) else {}
                energy[group_name] = power.energy_windows(series, windows)
    report["power_energy"] = energy


def _write_out_power_log(out: str | Path, args) -> None:
    source = _power_log_source(args)
    if source:
        storage.write_power_log_sidecar(out, source)


def _apply_client_gpu_pin(args, cfg) -> None:
    pin = getattr(args, "client_gpu_index", None)
    if pin:
        args._client_gpu_indices = sorted({int(x) for x in pin})
    else:
        from_cfg = getattr(cfg, "client_gpu_indices", None)
        args._client_gpu_indices = ([int(x) for x in from_cfg]
                                    if from_cfg else None)


def _client_gpu_indices(args) -> list[int] | None:
    values = getattr(args, "_client_gpu_indices", None)
    if values is None:
        values = getattr(args, "client_gpu_index", None)
    if not values:
        return None
    return sorted({int(x) for x in values})


def _open_default_run(args, model: str, endpoint, *,
                      server_meta: dict | None = None) -> tuple[Path | None, str | None, dict | None]:
    """Allocate and index a v2 run dir for commands without explicit --out.

    Returns ``(run_dir, run_id, gpu_start_snapshot)``; explicit --out keeps the
    legacy file contract and returns ``(None, None, None)`` here.
    """
    if getattr(args, "out", None):
        return None, None, None
    root = storage.results_root()
    storage.recover_orphans(root)
    run_dir, run_id = storage.allocate_results_run(
        model, getattr(args, "name", None), endpoint=endpoint,
        argv=getattr(args, "_argv", None), comment=getattr(args, "comment", None))
    binary, pack = _hash_sources(args, server_meta)
    storage.index_started(
        root, run_id=run_id, model=model,
        binary_sha256=binary, pack_sha256=pack,
        comment=getattr(args, "comment", None), endpoint=endpoint)
    print(f"output: {run_dir}")
    return run_dir, run_id, storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args))


def _write_default_run(run_dir: Path, run_id: str, report: dict, *,
                       args, model: str, endpoint, markdown: str,
                       html_text: str | None = None,
                       server_meta: dict | None = None,
                       gpu_start: dict | None = None,
                       gpu_end: dict | None = None,
                       status: str = "complete",
                       reason: str | None = None,
                       power_groups: dict | None = None,
                       extra_provenance: dict | None = None) -> dict:
    _attach_power(report, args, power_groups)
    storage.apply_report_metadata(
        report, run_id=run_id, comment=getattr(args, "comment", None),
        baseline_ref=getattr(args, "baseline_ref", None))
    report["status"] = status
    report["partial_reason"] = reason
    binary, pack = _hash_sources(args, server_meta)
    prov = storage.build_provenance(
        run_id, model=model, endpoint=endpoint,
        argv=getattr(args, "_argv", None),
        comment=getattr(args, "comment", None),
        binary_sha256=binary, pack_sha256=pack,
        baseline_ref=getattr(args, "baseline_ref", None),
        server_meta=server_meta, note=dict(getattr(args, "note", None) or []),
        gpu_snapshot_start=gpu_start, gpu_snapshot_end=gpu_end,
        results=report, status=status, reason=reason)
    if isinstance(extra_provenance, dict):
        prov.update(extra_provenance)
    for issue in storage.validate_provenance(prov):
        print(f"warning: provenance — {issue}")
    written = storage.write_run_bundle(
        run_dir, report=report, markdown=markdown, provenance=prov,
        html_text=html_text, power_log_source=_power_log_source(args))
    storage.index_finished(
        storage.results_root(), run_id=run_id, status=status, reason=reason,
        model=model, comment=getattr(args, "comment", None),
        comment_keys=storage.parse_comment_keys(getattr(args, "comment", None)),
        report_dir=run_id, artifacts=written.get("artifacts"))
    print(f"\nwrote {run_dir / 'report.json'}")
    return written


def _partial_markdown(report: dict, reason: str) -> str:
    model = (report.get("env") or {}).get("model", "?")
    lines = ["# BetterBench report (PARTIAL)", "",
             f"- **status**: partial — {reason}",
             f"- **model**: `{model}`"]
    comment = report.get("comment")
    if storage.comment_missing(comment):
        lines.append(f"- **⚠️ comment**: {storage.COMMENT_MISSING_TEXT}")
    else:
        lines.append(f"- **comment**: {comment}")
    return "\n".join(lines) + "\n"


def _add_storage_flags(parser, *, has_hash_flags: bool = True) -> None:
    parser.add_argument("--comment", default=None, metavar="TEXT",
                        help="free-text comment stored verbatim in provenance, "
                             "report header and index.jsonl (prefix convention "
                             "url:/repo:/branch:/commit:/patch: is extracted "
                             "as comment_keys side fields, never validated)")
    parser.add_argument("--baseline-ref", default=None, metavar="REF",
                        help="optional verbatim baseline reference (run id, "
                             "commit, patch) recorded in provenance")
    parser.add_argument("--power-log", default=None, metavar="PATH",
                        help="power log file copied into the run directory raw/ "
                             "with sha256; without it power-log-ref is unavailable")
    parser.add_argument("--client-gpu-index", action="append", type=int,
                        default=None, metavar="N",
                        help="pin the client GPU snapshot to nvidia-smi index N "
                             "(repeatable; without it all client GPUs are "
                             "labelled 'alle GPUs des Clients, ungepinnt')")
    if has_hash_flags:
        parser.add_argument("--binary-sha256", default=None,
                            help="engine binary SHA-256 for provenance (never guessed)")
        parser.add_argument("--pack-sha256", default=None,
                            help="model pack SHA-256 for provenance (never guessed)")


def _render_timed(results: dict, render_fn, *, channels: list[str]):
    """Run one report renderer and record perf_counter render metadata."""
    from . import b4_report
    t0 = time.perf_counter()
    with b4_report.capture_render_gif_timing() as gif_acc:
        out = render_fn()
    b4_report.attach_render_metadata(
        results, render_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
        gif_acc=gif_acc, channels=list(channels))
    return out


def _render_reports_timed(results: dict, *, detail: str | None = None,
                          source_path: str | None = None,
                          markdown: bool = True, html: bool = False,
                          provenance: dict | None = None):
    """Render Markdown/HTML in one timed window; returns (md, html_text)."""
    from . import b4_report
    t0 = time.perf_counter()
    md = None
    html_text = None
    channels: list[str] = []
    with b4_report.capture_render_gif_timing() as gif_acc:
        if markdown:
            md = render_markdown(results, detail=detail, source_path=source_path,
                                 provenance=provenance)
            channels.append("markdown")
        if html:
            html_text = render_html(results, detail=detail, source_path=source_path,
                                    provenance=provenance)
            channels.append("html")
    b4_report.attach_render_metadata(
        results, render_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
        gif_acc=gif_acc, channels=channels)
    return md, html_text


def _emit_html(results: dict, out: str, html_out: str | None, disabled: bool,
               detail: str | None = None, html_text: str | None = None) -> None:
    """Write the standalone HTML report beside the results JSON."""
    if disabled:
        return
    path = _html_path(out, html_out)
    if html_text is None:
        html_text = render_html(results, detail=detail)
    _atomic_write(path, html_text)
    print(f"\nwrote {path}  —  open it in a browser for the charted report:")
    print(f"    file://{path.resolve()}")


def _write_csv_sidecars(doc: dict, out: str | Path, args) -> None:
    """Optional additive CSV projection from the already normalized document."""
    if not (getattr(args, "csv", False) or getattr(args, "csv_out", None)):
        return
    from . import b4_report
    directory = Path(getattr(args, "csv_out", None) or Path(out).parent)
    for path in b4_report.write_csv_sidecars(doc, directory):
        print(f"wrote {path}")


# The measured phases, in the order they run: CLI selector flag -> the
# Config field that decides whether the phase happens at all. `cache` is
# opt-in in its config field: it deliberately warms the prefix cache, so it
# runs last (the nonce'd phases must not inherit its prefixes) and never
# unasked.
PHASES = {"decode": "run_single_stream",
          "prefill": "run_prefill",
          "concurrency": "run_concurrency",
          "cache": "run_cache"}


def _phase_overrides(args) -> dict:
    """Resolve --decode / --prefill / --concurrency into Config overrides.

    Naming a phase selects it and *only* it, so `--prefill` is the whole
    command needed to re-measure prompt processing; naming several runs those
    several. With none named, nothing here overrides the config file — the
    older `--no-*` flags still switch a phase off, and a `run_*: false` in a
    --config file is finally honoured instead of being overwritten.
    """
    selected = set(args.only or ())
    contradicted = [f"--{n}" for n in ("prefill", "concurrency")
                    if n in selected and getattr(args, f"no_{n}")]
    if contradicted:
        sys.exit(f"{' and '.join(contradicted)} asked for and switched off in the "
                 f"same command — drop one.")
    if selected:
        return {field: (name in selected or (name == "cache" and args.with_cache))
                for name, field in PHASES.items()}
    return {"run_prefill": False if args.no_prefill else None,
            "run_concurrency": False if args.no_concurrency else None,
            "run_cache": True if args.with_cache else None}


def _synthetic_hash_input(cfg) -> dict | None:
    """Versioned descriptors for every synthetic generator selected for this run."""
    descriptors = {}
    if cfg.run_prefill:
        descriptors["prefill"] = prefill_descriptor(cfg)
    if cfg.run_cache:
        descriptors["multiturn"] = multiturn_descriptor(cfg)
    if cfg.run_concurrency and cfg.concurrency_multiturn:
        descriptors["concurrency_multiturn"] = multiturn_descriptor(
            cfg, concurrency=True)
    return descriptors or None


def _api_key(flag_value: str | None) -> str | None:
    """Flag first, then the env var — so the key can stay out of shell history."""
    return flag_value or os.environ.get("BETTERBENCH_API_KEY") or None


def _resolve_out(explicit: str | None, model: str, name: str | None, fname: str) -> Path:
    """Explicit --out wins; otherwise a fresh, versioned dir under
    $BETTERBENCH_HOME (default ~/.betterbench)/runs/ — never the cwd."""
    if not explicit:
        return allocate_run_dir(model, name) / fname
    p = Path(explicit)
    if p.is_dir():
        # A reused dir keeps the PREVIOUS run's results.json sitting there while
        # this run writes nothing - stale numbers then read as fresh. Fail loud.
        sys.exit(f"--out {p} is an existing directory; pass a new file path, or "
                 "omit --out to get a versioned run dir")
    return p


# Top-level keys only a server-adapter/1 document (Stufe-B design, section
# 1.2) uses. The legacy flat --server-meta format (host, power_limit,
# basalt_bench, ...) has none of them, so a file carrying one of these keys
# is an adapter attempt and is validated strictly instead of being passed
# through silently.
_SERVER_ADAPTER_MARKERS = frozenset({
    "schema", "captured_at", "cell", "guest", "gpus", "warm", "engine",
    "engine_fields",
})


def _load_server_meta(path):
    """Load a ``--server-meta`` JSON file.

    Legacy flat objects pass through unchanged for the machine block.  A
    server-adapter/1 document is checked with ``validate_server_adapter``
    (``null`` only with a ``missing[]`` entry, never silently repaired);
    any issue aborts the run before measuring, listing every reason.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"--server-meta: {e}")
    if not isinstance(data, dict):
        sys.exit("--server-meta JSON must be an object")
    if is_synthetic_server_meta(data):
        sys.exit("--server-meta: refusing synthetic fixture metadata "
                 f"(source={data.get('source')!r}); "
                 "collect live guest metadata for a real run")
    if _SERVER_ADAPTER_MARKERS & data.keys():
        issues = validate_server_adapter(data)
        if issues:
            sys.exit("--server-meta: invalid server-adapter/1: "
                     + "; ".join(issues))
    return data


def _server_meta_field(meta: dict | None, *, missing_reason: str) -> dict:
    """Honest provenance entry for server_meta in report JSON outputs."""
    if isinstance(meta, dict):
        return {
            "status": "supplied",
            "available": True,
            "source": "--server-meta",
            "meta_schema": meta.get("meta_schema") or meta.get("schema"),
            "max_running": meta.get("max_running"),
            "reason": None,
        }
    return {"status": "unknown", "available": False, "reason": missing_reason}


def _resolve_server_meta(args, target_concurrency: int, label: str, *,
                         require_meta: bool | None = None,
                         missing_reason: str | None = None) -> dict | None:
    """Load --server-meta once and run the fail-closed max_running >= C gate.

    A missing metadata file aborts before any measurement whenever a
    concurrency stage/C>1 is planned (``require_meta`` defaults to
    ``target_concurrency > 1``).  C1-only runs without a concurrency stage may
    proceed without metadata; ``missing_reason`` documents that exception for
    the honest ``server_meta`` block persisted in the output.
    """
    meta_path = getattr(args, "server_meta", None)
    target = int(target_concurrency)
    require = (target > 1) if require_meta is None else bool(require_meta)
    if not meta_path:
        if require:
            issues = concurrency_gate_issues(None, target)
            sys.exit(f"{label}: " + "; ".join(issues))
        return None
    meta = _load_server_meta(meta_path)
    issues = concurrency_gate_issues(meta, target)
    if issues:
        sys.exit(f"{label}: " + "; ".join(issues))
    return meta


def _capacity_gate(args, target_concurrency: int, label: str, *,
                   require_meta: bool | None = None,
                   missing_reason: str | None = None) -> dict | None:
    """Backward-compatible wrapper around :func:`_resolve_server_meta`."""
    return _resolve_server_meta(args, target_concurrency, label,
                                require_meta=require_meta,
                                missing_reason=missing_reason)


def cmd_run(args):
    # --passes wins over the config file; --quick only fills in what wasn't asked
    # for explicitly, so `--quick --warmup 3` keeps the 3 warmups you asked for.
    passes, warmup = args.passes, args.warmup
    if args.quick:
        passes = QUICK_PASSES if passes is None else passes
        warmup = QUICK_WARMUP if warmup is None else warmup

    api_key = _api_key(args.api_key)

    cfg = _load(args.config, {
        "runs_per_category": passes, "warmup": warmup,
        "greedy": args.greedy or None,
        "reasoning_effort": args.reasoning_effort,
        "seed": args.seed, "max_model_len": args.max_model_len,
        "cache_turns": args.cache_turns, "cache_sessions": args.cache_sessions,
        "cache_seed_tokens": args.cache_seed_tokens,
        "cache_reply_max_tokens": args.cache_reply_tokens,
        "concurrency_multiturn": args.concurrency_multiturn or None,
        "unique_nonce": args.unique_nonce,
        "prefill_cacheable": args.prefill_cacheable or None,
        "chat_template_kwargs": args.chat_template_kwargs,
        "report_detail": args.report_detail,
        "system_sampling": args.system_sampling,
        "system_sample_interval_s": (args.system_sample_interval
                                     if args.system_sample_interval is not None
                                     else args.sampler_interval),
        **_phase_overrides(args),
    })
    _apply_client_gpu_pin(args, cfg)
    _apply_transport_compatibility(args, cfg)
    phases = [name for name, field in PHASES.items() if getattr(cfg, field)]
    if not phases:
        sys.exit("every phase is switched off — nothing to measure. Pass "
                 "--decode, --prefill, --concurrency or --cache to pick one.")
    # The prefill and multi-turn cache/concurrency sweeps synthesise their own
    # prompts, so runs without single-stream or single-shot concurrency neither
    # need a corpus nor should record one they never read.
    needs_corpus = (cfg.run_single_stream
                    or (cfg.run_concurrency and not cfg.concurrency_multiturn))
    corpus = (order_corpus(load_corpus(args.corpus, args.categories), cfg.category_order)
              if needs_corpus else {})
    if not corpus and needs_corpus:
        if args.corpus:
            sys.exit(f"no prompts found in --corpus {args.corpus!r} "
                     f"(need *.jsonl files; check --categories {args.categories})")
        from .corpus import corpus_search_paths
        searched = "\n  ".join(str(p) for p in corpus_search_paths())
        sys.exit("no prompts found. Looked in:\n  " + searched +
                 "\nIf you installed with `pip install -e .`, this is a known "
                 "path issue — update to the latest version, or pass "
                 "--corpus /path/to/corpus/v1 explicitly.")
    _validate_power_log(args)
    banner = f"BetterBench {__version__} · corpus v{CORPUS_VERSION}"
    if needs_corpus:
        banner += (f" · {sum(len(v) for v in corpus.values())} prompts "
                   f"in {len(corpus)} categories")
    print(banner)
    print(f"phases: {', '.join(phases)}")
    if cfg.run_single_stream:
        print(f"{cfg.warmup} warmup + {cfg.runs_per_category} measured passes per category"
              f"{'  (quick mode — smoke check, not a publishable result)' if args.quick else ''}")

    targets = []
    if cfg.run_concurrency:
        targets = [int(x) for x in (cfg.concurrency_levels or [])
                   if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if getattr(cfg, "auto_concurrency_scale", False):
            targets += [int(x) for x in (cfg.concurrency_scale_levels or [])
                        if isinstance(x, (int, float))
                        and not isinstance(x, bool)]
    target_concurrency = max(targets) if targets else 1
    server_meta = _resolve_server_meta(
        args, target_concurrency, "run",
        require_meta=bool(cfg.run_concurrency),
        missing_reason=("server metadata not supplied (--server-meta "
                        "missing); C1-only run without a concurrency stage "
                        "allowed (gate at C=1 trivially satisfied)"))
    server_meta_dict = server_meta if isinstance(server_meta, dict) else {}

    results = {
        "schema": RESULTS_SCHEMA,
        "betterbench_version": __version__,
        "corpus_version": CORPUS_VERSION,
        "config": cfg.as_dict(),
        "env": fingerprint(args.endpoint, args.model,
                           {"categories": list(corpus.keys()),
                            "notes": dict(args.note or [])},
                           command=getattr(args, "_argv", None),
                           warm_cold=derive_warm_cold(cfg)),
        "server_meta": _server_meta_field(
            server_meta,
            missing_reason=("server metadata not supplied (--server-meta "
                            "missing); C1-only run without a concurrency "
                            "stage allowed (gate at C=1 trivially satisfied)")),
    }
    if getattr(args, "provider", None):
        results["env"]["provider"] = args.provider
    if server_meta is not None:
        results["server_adapter"] = server_meta
    top_k_provenance = _top_k_provenance(args)
    if top_k_provenance is not None:
        results["request_compatibility"] = top_k_provenance
    if needs_corpus:
        results["env"]["fixture_order"] = list(corpus)
    results["env"]["corpus_hash"] = corpus_content_hash(
        corpus, synthetic=_synthetic_hash_input(cfg))
    # Which sources the prompts actually came from: the loaded corpus
    # categories, plus the synthetic generators a phase would have used. The
    # hash covers corpus content and versioned source descriptors; random
    # nonces and server-generated replies are deliberately not hashed.
    sources = [f"corpus:{c}" for c in corpus]
    if cfg.run_prefill:
        sources.append("synthetic:prefill")
    if cfg.run_cache:
        sources.append("synthetic:multiturn")
    if cfg.run_concurrency and cfg.concurrency_multiturn:
        sources.append("synthetic:concurrency_multiturn")
    results["env"]["corpus_sources"] = sources

    # Resolve the model's context window: explicit override, else auto-detect.
    # Used to skip prefill depths and multi-turn cache seeds that wouldn't fit
    # (avoids HTTP 400s mid-sweep), so only those sweeps earn the round trip.
    needs_ctx = (cfg.run_prefill or cfg.run_cache
                 or (cfg.run_concurrency and cfg.concurrency_multiturn))
    max_ctx = cfg.max_model_len
    if needs_ctx:
        max_ctx = max_ctx or get_model_context(args.endpoint, args.model,
                                                api_key=api_key)
        if max_ctx:
            print(f"model max context: {max_ctx} tokens"
                  f"{'' if cfg.max_model_len else ' (auto-detected from /v1/models)'}")
        else:
            print("model max context: unknown — will skip any depth the server rejects "
                  "(pass --max-model-len to skip up front)")
    results["env"]["max_model_len"] = max_ctx

    # Settle the destination here, before the measuring starts. Every check that
    # can abort a run without measuring anything — phases, corpus — is already
    # behind us, so a run that dies in validation still leaves no empty
    # directory. Allocating *after* the sweeps instead cost two things: an
    # unwritable $BETTERBENCH_HOME or a full disk was discovered only once the
    # measurement was done and no longer recoverable, and the directory's
    # timestamp recorded when a run finished rather than when it started.
    run_dir = run_id = gpu_start = None
    if args.out:
        out = _resolve_out(args.out, args.model, args.name, "results.json")
        print(f"output: {out}")
    else:
        run_dir, run_id, gpu_start = _open_default_run(
            args, args.model, args.endpoint, server_meta=server_meta_dict)
        out = run_dir / "report.json"

    # Pre-flight liveness: /models first, origin /health as fallback, so a
    # server behind a gateway that 401s /models is not declared dead. A miss
    # is a warning, never a hard stop — the measured request is the truth.
    probe = probe_endpoint(args.endpoint, api_key=api_key)
    if not probe["alive"]:
        print(f"warning: pre-flight found no 200 on /models ({probe['models']}) "
              f"or /health ({probe['health']}) — continuing anyway")

    # Nothing of ours on the wire from here on: the next request timed is the
    # one being measured.
    update.settle()

    sampler = SystemSampler(interval=cfg.system_sample_interval_s,
                            enabled=cfg.system_sampling)
    sampler.start()
    cold_samples: dict = {}
    measure_error: BaseException | None = None
    phase_windows: dict[str, dict] = {}
    run_started_wall = time.time()

    def _record_phase_window(name: str, t0: float, t1: float) -> None:
        tokens, basis = power.tokens_for_result_phase(name, results.get(name))
        phase_windows[name] = {"start": t0, "end": t1,
                               "tokens": tokens, "token_basis": basis}

    try:
        if cfg.run_single_stream:
            sampler.set_phase("single_stream")
            t0 = time.time()
            results["single_stream"] = asyncio.run(
                single_stream(args.endpoint, args.model, corpus, cfg,
                              api_key=api_key, cold=cold_samples))
            _record_phase_window("single_stream", t0, time.time())
        if cfg.run_prefill:
            sampler.set_phase("prefill")
            t0 = time.time()
            results["prefill"] = asyncio.run(
                prefill_sweep(args.endpoint, args.model, cfg, max_ctx=max_ctx,
                              api_key=api_key))
            _record_phase_window("prefill", t0, time.time())
        if cfg.run_concurrency:
            sampler.set_phase("concurrency")
            t0 = time.time()
            results["concurrency"] = asyncio.run(
                concurrency_sweep(args.endpoint, args.model, corpus, cfg,
                                  max_ctx=max_ctx, api_key=api_key))
            _record_phase_window("concurrency", t0, time.time())
        # Last: unlike the nonce'd phases, this one deliberately warms the server's
        # prefix cache, and it must not leave that warmth on anyone else's numbers.
        if cfg.run_cache:
            sampler.set_phase("cache")
            t0 = time.time()
            results["cache"] = asyncio.run(
                cache_sweep(args.endpoint, args.model, cfg, max_ctx=max_ctx,
                            api_key=api_key))
            _record_phase_window("cache", t0, time.time())
    except BaseException as exc:      # partial report is written below
        measure_error = exc
    finally:
        summary = sampler.stop()
    run_finished_wall = time.time()
    results["system"] = summary
    power_groups = {
        "phases": phase_windows,
        "total": {"start": run_started_wall, "end": run_finished_wall,
                  "tokens": None, "token_basis": None},
    }
    if measure_error is not None:
        if run_dir is not None:
            reason = f"{type(measure_error).__name__}: {measure_error}"
            storage.apply_report_metadata(
                results, run_id=run_id, comment=args.comment,
                baseline_ref=args.baseline_ref)
            results["status"] = "partial"
            results["partial_reason"] = reason
            try:
                md = render_markdown(results, detail=cfg.report_detail)
            except Exception:
                md = _partial_markdown(results, reason)
            gpu_end = storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args))
            try:
                _write_default_run(
                    run_dir, run_id, results, args=args, model=args.model,
                    endpoint=args.endpoint, markdown=md, html_text=None,
                    server_meta=server_meta_dict, gpu_start=gpu_start,
                    gpu_end=gpu_end, status="partial", reason=reason,
                    power_groups=power_groups)
            except Exception as write_exc:
                print(f"warning: partial report write failed: {write_exc}")
        raise measure_error

    # Persist which percentiles are under-sampled, so the report's footnote is
    # a recorded fact rather than a claim recomputed at render time.
    results["sample_gate"] = sample_gate(results)
    # Measurement provenance: what was timed and what the numbers compare to.
    results["measurement"] = build_measurement(results)
    # Additive compatibility view for cross-tool fixture comparisons.  The
    # schema version and all native BetterBench fields remain unchanged.
    results["compat"] = build_compat(results)
    machine = collect_machine(dict(args.note or []), server_meta)
    machine["tools"]["betterbench"] = {
        "version": __version__, "revision": results["env"].get("revision"),
    }
    machine["tools"]["basalt_bench"] = (
        server_meta_dict.get("basalt_bench")
        or dict(args.note or []).get("basalt_bench")
        or server_meta_dict.get("basalt_bench_version")
        or dict(args.note or []).get("basalt_bench_version")
        or "not supplied"
    )
    results["machine"] = machine
    if getattr(args, "engine_log", None):
        from .engine_metrics import load_engine_log
        parsed = load_engine_log(args.engine_log)
        ef: dict = {}
        if parsed.get("expert_vram_hit_rate") is not None:
            ef["expert_vram_hit_pct"] = {
                "value": parsed["expert_vram_hit_rate"] * 100.0,
                "source": "engine_log", "phase": "engine_log"}
        rc = parsed.get("ple_rowcache") or {}
        if rc.get("fill") is not None:
            ef["ple_rc_fill_pct"] = {
                "value": rc["fill"] * 100.0,
                "source": "engine_log", "phase": "engine_log"}
        if (rc.get("hit") is not None and rc.get("miss") is not None
                and (rc.get("hit") + rc.get("miss")) > 0):
            ef["ple_rc_hit_pct"] = {
                "value": 100.0 * rc["hit"] / (rc["hit"] + rc["miss"]),
                "source": "engine_log", "phase": "engine_log"}
        if ef:
            sa = dict(results.get("server_adapter") or {})
            merged_ef = dict(sa.get("engine_fields") or {})
            merged_ef.update(ef)
            sa["engine_fields"] = merged_ef
            results["server_adapter"] = sa
    results["cold"] = build_cold_block(results)
    if cold_samples:
        results["cold"]["single_stream"] = cold_samples
        results["cold"]["warmup_per_category"] = cfg.warmup
    results["cold_warm"] = analyze_cold_warm(results)
    results["engine_fields"] = summarize_engine_fields(results)
    for issue in validate_results(results):
        print(f"warning: schema — {issue}")

    if run_dir is not None:
        storage.apply_report_metadata(
            results, run_id=run_id, comment=args.comment,
            baseline_ref=args.baseline_ref)
        results["status"] = "complete"
        results["partial_reason"] = None
        md, html_text = _render_reports_timed(
            results, detail=cfg.report_detail,
            source_path=str(run_dir / "report.json"),
            markdown=True, html=not args.no_html)
        gpu_end = storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args))
        _write_default_run(
            run_dir, run_id, results, args=args, model=args.model,
            endpoint=args.endpoint, markdown=md, html_text=html_text,
            server_meta=server_meta_dict, gpu_start=gpu_start, gpu_end=gpu_end,
            status="complete", power_groups=power_groups)
        print(md)
        return

    storage.apply_report_metadata(
        results, run_id=None, comment=getattr(args, "comment", None),
        baseline_ref=getattr(args, "baseline_ref", None))
    _attach_power(results, args, power_groups)
    try:
        _write_out_power_log(out, args)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    md, html_text = _render_reports_timed(
        results, detail=cfg.report_detail, source_path=str(out),
        markdown=True, html=not args.no_html)
    _atomic_write(out, json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    print(md)
    _emit_html(results, str(out), args.html_out, args.no_html,
               detail=cfg.report_detail, html_text=html_text)


def cmd_report(args):
    results = json.loads(Path(args.results).read_text())
    detail = args.report_detail or (results.get("config") or {}).get(
        "report_detail") or "full"
    detail = normalize_detail(detail)
    if args.html:
        path = _html_path(args.results, args.out)
        _, html_text = _render_reports_timed(
            results, detail=detail, source_path=args.results,
            markdown=False, html=True)
        _atomic_write(path, html_text)
        print(f"wrote {path}")
        print(f"    file://{path.resolve()}")
        return
    md, _ = _render_reports_timed(
        results, detail=detail, source_path=args.results,
        markdown=True, html=False)
    if args.out:
        _atomic_write(args.out, md)
        print(f"wrote {args.out}")
    else:
        print(md)


def cmd_ab(args):
    key_a = _api_key(args.api_key_a)
    key_b = _api_key(args.api_key_b)
    cfg = _load(args.config, {
        "greedy": True if not args.sampled else None,   # A/B defaults to greedy
        "reasoning_effort": args.reasoning_effort,
        "target_mde_pct": args.mde, "ab_max_pairs": args.max_pairs, "seed": args.seed,
        "unique_nonce": args.unique_nonce,
        "chat_template_kwargs": args.chat_template_kwargs,
    })
    _apply_client_gpu_pin(args, cfg)
    ab_meta_missing_reason = (
        "server metadata not supplied (--server-meta missing); C1-only A/B "
        "run allowed (gate at C=1 trivially satisfied)")
    server_meta = _resolve_server_meta(
        args, 1, "ab", require_meta=False,
        missing_reason=ab_meta_missing_reason)
    server_meta_field = _server_meta_field(
        server_meta, missing_reason=ab_meta_missing_reason)
    _validate_power_log(args)
    corpus = order_corpus(load_corpus(args.corpus, args.categories), cfg.category_order)
    # An A/B result that doesn't record which box, which GPU or which day it ran
    # is not archivable — and A/B is this tool's headline claim. Built before the
    # sweep rather than after it, so `env.timestamp` is when the comparison
    # started, which is what `run` already records.
    env = fingerprint(args.endpoint_a, args.model,
                      {"categories": list(corpus.keys()),
                       "endpoint_b": args.endpoint_b,
                       "notes": dict(args.note or [])},
                      command=getattr(args, "_argv", None),
                      warm_cold=derive_warm_cold(cfg))
    # Settle the destination before measuring — see cmd_run.
    run_dir = run_id = gpu_start = None
    if args.out:
        out = _resolve_out(args.out, args.model, args.name, "ab.json")
        print(f"output: {out}")
    else:
        run_dir, run_id, gpu_start = _open_default_run(
            args, args.model, [args.endpoint_a, args.endpoint_b])
        out = run_dir / "report.json"
    update.settle()                      # see cmd_run
    ab: dict = {}
    measure_error: BaseException | None = None
    ab_started_wall = time.time()
    try:
        if getattr(args, "abba", False):
            max_cycles = int(getattr(args, "abba_max_cycles", 1) or 1)
            if max_cycles < 1 or max_cycles > 3:
                raise SystemExit("--abba-max-cycles must be between 1 and 3")
            ci_width_pct = getattr(args, "abba_ci_width_pct", None)
            ab = asyncio.run(abba_ab_extended(
                args.endpoint_a, args.endpoint_b, args.model,
                corpus, cfg, api_key_a=key_a, api_key_b=key_b,
                max_cycles=max_cycles, ci_width_pct=ci_width_pct))
        else:
            ab = asyncio.run(paired_ab(args.endpoint_a, args.endpoint_b, args.model,
                                       corpus, cfg, api_key_a=key_a, api_key_b=key_b))
    except BaseException as exc:
        measure_error = exc
    ab_finished_wall = time.time()
    ab_power_groups = {
        "phases": {"ab": {"start": ab_started_wall, "end": ab_finished_wall,
                          "tokens": None, "token_basis": None}},
        "total": {"start": ab_started_wall, "end": ab_finished_wall,
                  "tokens": None, "token_basis": None},
    }
    if measure_error is not None:
        if run_dir is not None:
            reason = f"{type(measure_error).__name__}: {measure_error}"
            ab = {"schema": RESULTS_SCHEMA, "betterbench_version": __version__,
                  "corpus_version": CORPUS_VERSION, "config": cfg.as_dict(),
                  "env": env, "server_meta": server_meta_field, **ab}
            if server_meta is not None:
                ab["server_adapter"] = server_meta
            storage.apply_report_metadata(
                ab, run_id=run_id, comment=args.comment,
                baseline_ref=args.baseline_ref)
            ab["status"] = "partial"
            ab["partial_reason"] = reason
            md = f"# BetterBench — paired A/B (PARTIAL)\n\n- **status**: partial — {reason}\n"
            if storage.comment_missing(args.comment):
                md += f"- **⚠️ comment**: {storage.COMMENT_MISSING_TEXT}\n"
            else:
                md += f"- **comment**: {args.comment}\n"
            try:
                _write_default_run(
                    run_dir, run_id, ab, args=args, model=args.model,
                    endpoint=[args.endpoint_a, args.endpoint_b], markdown=md,
                    server_meta=server_meta, gpu_start=gpu_start,
                    gpu_end=storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args)),
                    status="partial", reason=reason,
                    power_groups=ab_power_groups)
            except Exception as write_exc:
                print(f"warning: partial report write failed: {write_exc}")
        raise measure_error
    ab = {"schema": RESULTS_SCHEMA, "betterbench_version": __version__,
          "corpus_version": CORPUS_VERSION, "config": cfg.as_dict(),
          "env": env, "server_meta": server_meta_field, **ab}
    if server_meta is not None:
        ab["server_adapter"] = server_meta
    ab["env"]["fixture_order"] = list(corpus)
    ab["env"]["corpus_hash"] = corpus_content_hash(corpus)
    ab["env"]["corpus_sources"] = [f"corpus:{c}" for c in corpus]
    ab["measurement"] = build_measurement(ab)
    for issue in validate_results(ab):
        print(f"warning: schema — {issue}")
    if run_dir is not None:
        storage.apply_report_metadata(
            ab, run_id=run_id, comment=args.comment,
            baseline_ref=args.baseline_ref)
        ab["status"] = "complete"
        ab["partial_reason"] = None
        md = _render_timed(ab, lambda: render_ab_markdown(ab),
                           channels=["markdown"])
        _write_default_run(
            run_dir, run_id, ab, args=args, model=args.model,
            endpoint=[args.endpoint_a, args.endpoint_b], markdown=md,
            server_meta=server_meta, gpu_start=gpu_start,
            gpu_end=storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args)), status="complete",
            power_groups=ab_power_groups)
        print(md)
        return
    storage.apply_report_metadata(
        ab, run_id=None, comment=getattr(args, "comment", None),
        baseline_ref=getattr(args, "baseline_ref", None))
    _attach_power(ab, args, ab_power_groups)
    try:
        _write_out_power_log(out, args)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    md = _render_timed(ab, lambda: render_ab_markdown(ab),
                       channels=["markdown"])
    _atomic_write(out, json.dumps(ab, indent=2))
    print(f"wrote {out}")
    print(md)


def _simple_run_markdown(title: str, model: str, comment: str | None,
                         status: str, reason: str | None) -> str:
    lines = [f"# BetterBench {title} report", "",
             f"- **model**: `{model}`",
             f"- **status**: {status}" + (f" — {reason}" if reason else "")]
    if storage.comment_missing(comment):
        lines.append(f"- **⚠️ comment**: {storage.COMMENT_MISSING_TEXT}")
    else:
        lines.append(f"- **comment**: {comment}")
    return "\n".join(lines) + "\n"


def _write_partial_simple(run_dir: Path, run_id: str, payload: dict, *,
                          args, model: str, endpoint, title: str,
                          reason: str, gpu_start: dict | None,
                          server_meta: dict | None = None,
                          server_meta_field: dict | None = None) -> None:
    """Best-effort partial report for smart-run/peer-run aborts."""
    try:
        storage.apply_report_metadata(
            payload, run_id=run_id, comment=getattr(args, "comment", None),
            baseline_ref=getattr(args, "baseline_ref", None))
        payload["status"] = "partial"
        payload["partial_reason"] = reason
        if server_meta_field is not None:
            payload["server_meta"] = server_meta_field
        if server_meta is not None:
            payload["server_adapter"] = server_meta
        md = _simple_run_markdown(title, model, getattr(args, "comment", None),
                                  "partial", reason)
        _write_default_run(
            run_dir, run_id, payload, args=args, model=model, endpoint=endpoint,
            markdown=md, server_meta=server_meta, gpu_start=gpu_start,
            gpu_end=storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args)), status="partial",
            reason=reason)
    except Exception as write_exc:
        print(f"warning: partial report write failed: {write_exc}")


def _load_profile_arg(value):
    """Resolve --profile: a JSON profile file becomes a SmartProfile object.

    A plain label is kept as a string (backward compatible).  When the value
    names an existing file it is strictly validated via BBA-2 smart_profile
    and returned as an object so timeout gate and checkpoint identity hash
    share the same canonical ``as_dict()`` payload.
    """
    if not value:
        return None, None
    p = Path(value)
    if not p.exists():
        return value, None
    from .smart_profile import load_profile
    try:
        profile_obj = load_profile(p)
    except (OSError, ValueError) as e:
        sys.exit(f"smart-run: invalid profile {value}: {e}")
    return profile_obj.name, profile_obj


def _wall_epoch_offset(started_wall: float, mono_at_start: float,
                       origin_s) -> float | None:
    """Convert recorder-relative monotonic seconds to wall-clock epoch.

    ``epoch(t) = offset + t`` where ``t = monotonic - origin_s``.  Returns
    ``None`` if ``origin_s`` is missing/invalid so callers can fail honestly
    instead of mixing clock domains.
    """
    if (isinstance(origin_s, (int, float))
            and not isinstance(origin_s, bool)):
        origin = float(origin_s)
        if not math.isfinite(origin):
            return None
        return started_wall - mono_at_start + origin
    return None


def _smart_power_groups(doc: dict, started: float, finished: float,
                        wall_offset: float | None) -> dict:
    """Group smart-run measurements into per-stage wall-clock windows.

    ``wall_offset`` is the recorder-origin-to-epoch offset (``T0 - M0 +
    origin_s`` for recorder-relative measurements; ``T0 - M0`` for absolute
    monotonic-ms measurements).  When it is unknown the stage windows stay
    null with a reason instead of mixing monotonic and epoch time.
    """
    if wall_offset is None:
        tokens_by_stage: dict[str, dict] = {}
        stage_reason = ("wall_offset_s unavailable; monotonic stage "
                        "timestamps not mapped to wall epoch")
        for measurement in doc.get("measurements") or []:
            if not isinstance(measurement, dict):
                continue
            stage = measurement.get("stage")
            if not isinstance(stage, str) or not stage:
                continue
            entry = tokens_by_stage.setdefault(stage, {
                "start": None, "end": None, "tokens": 0,
                "token_basis": "completion_tokens", "_has_tokens": False,
                "stage_windows_reason": stage_reason,
                "start_reason": stage_reason, "end_reason": stage_reason})
            ct = measurement.get("completion_tokens")
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                entry["tokens"] += ct
                entry["_has_tokens"] = True
        for entry in tokens_by_stage.values():
            if not entry.pop("_has_tokens", False):
                entry["tokens"] = None
                entry["token_basis"] = None
        return {
            "stages": tokens_by_stage,
            "total": {"start": started, "end": finished,
                      "tokens": None, "token_basis": None},
        }
    stages: dict[str, dict] = {}
    for measurement in doc.get("measurements") or []:
        if not isinstance(measurement, dict):
            continue
        stage = measurement.get("stage")
        start_ms = measurement.get("start_monotonic_ms")
        end_ms = measurement.get("end_monotonic_ms")
        if (not isinstance(stage, str) or not stage
                or not isinstance(start_ms, (int, float))
                or isinstance(start_ms, bool)
                or not isinstance(end_ms, (int, float))
                or isinstance(end_ms, bool)):
            continue
        start_wall = wall_offset + float(start_ms) / 1000.0
        end_wall = wall_offset + float(end_ms) / 1000.0
        entry = stages.setdefault(stage, {
            "start": start_wall, "end": max(start_wall, end_wall),
            "tokens": 0, "token_basis": "completion_tokens",
            "_has_tokens": False})
        entry["start"] = min(entry["start"], start_wall)
        entry["end"] = max(entry["end"], max(start_wall, end_wall))
        ct = measurement.get("completion_tokens")
        if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
            entry["tokens"] += ct
            entry["_has_tokens"] = True
    for entry in stages.values():
        if not entry.pop("_has_tokens", False):
            entry["tokens"] = None
            entry["token_basis"] = None
    return {
        "stages": stages,
        "total": {"start": started, "end": finished,
                  "tokens": None, "token_basis": None},
    }


def _trajectory_profile_path(value: str) -> str:
    if value in (None, "general", "general-standard"):
        p = (Path(__file__).resolve().parents[1]
             / "config" / "general-standard.json")
    elif value == "trajectory-general":
        # Legacy alias kept for existing callers; canonical is general-standard.
        p = (Path(__file__).resolve().parents[1]
             / "config" / "trajectory-general.json")
    else:
        p = Path(value)
    if not p.is_file():
        sys.exit(f"smart-run trajectory: profile not found: {p}")
    return str(p)


def _load_capability_provider(value, *, raw_spec_off: bool = False):
    """Parse declarative --capability-provider evidence (never enables RAW)."""
    provider = None
    if value:
        p = Path(value)
        if p.is_file():
            try:
                provider = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                sys.exit(f"--capability-provider: invalid JSON file: {exc}")
        else:
            try:
                provider = json.loads(value)
            except json.JSONDecodeError:
                provider = {"kind": str(value)}
    if raw_spec_off and not (
            isinstance(provider, dict) and isinstance(provider.get("raw_capability"), dict)):
        provider = {"kind": "unverified",
                    "raw_capability": {
                        "verified": False,
                        "reason": "--raw-spec-off requires verified engine evidence"}}
    return provider


def _attach_client_metadata(doc: dict, args, server_meta: dict | None) -> None:
    """Record BetterBench version, provider and client machine on smart docs."""
    from .env import git_revision
    doc["betterbench_version"] = __version__
    machine = doc.get("machine") if isinstance(doc.get("machine"), dict) else None
    if machine is None:
        machine = collect_machine(dict(getattr(args, "note", None) or []),
                                  server_meta)
    tools = machine.setdefault("tools", {})
    bb_tool = tools.get("betterbench") if isinstance(
        tools.get("betterbench"), dict) else {}
    tools["betterbench"] = {
        "version": __version__,
        "revision": bb_tool.get("revision") or git_revision(),
    }
    doc["machine"] = machine
    provider = getattr(args, "provider", None)
    if provider:
        doc["provider"] = provider
        doc.setdefault("run", {})["provider"] = provider


def _trajectory_provenance_extra(doc: dict, args, *, server_meta: dict | None,
                                 telemetry_artifact, out_path: Path | None) -> dict:
    """Contract §7.3 provenance sidecar fields (unknown values stay null+reason)."""
    run = doc.get("run") or {}
    note = dict(getattr(args, "note", None) or [])
    power_path = _power_log_source(args)
    git_commit = (run.get("git_commit") or note.get("git_commit")
                  or (server_meta or {}).get("git_commit"))
    synthetic = bool(doc.get("synthetic") or getattr(args, "synthetic", False))
    return {
        "profile": run.get("profile"),
        "profile_hash": run.get("profile_hash"),
        "profile_overrides": run.get("profile_overrides", {}),
        "server_meta": server_meta if isinstance(server_meta, dict) else None,
        "server_meta_reason": (None if isinstance(server_meta, dict)
                               else "--server-meta missing"),
        "telemetry_artifact": telemetry_artifact,
        "synthetic": synthetic,
        "synthetic_reason": ("declared synthetic run" if synthetic
                             else "not declared synthetic"),
        "git_commit": git_commit,
        "git_commit_reason": (None if git_commit
                              else "git commit not supplied"),
        "corpus_hash": run.get("corpus_hash"),
        "capability_decision": run.get("capability_decision"),
        "power_log_path": power_path,
        "spec_control_arm": run.get("spec_control_arm"),
        "request_compatibility": _top_k_provenance(args),
        "out_path": str(out_path) if out_path else None,
    }


def _cmd_smart_trajectory(args, cfg, key) -> None:
    """Run the B3 General/Standard trajectory from the smart-run CLI."""
    from . import checkpoint as checkpoint_mod, growing, storage, trajectory
    from .smart_schema import validate_smart_run
    import signal
    profile_path = _trajectory_profile_path(getattr(args, "trajectory", None))
    traj_missing_reason = ("server metadata missing (--server-meta missing); "
                           "trajectory requires max_running >= CX")
    meta_path = getattr(args, "server_meta", None)
    if not meta_path:
        sys.exit("smart-run trajectory: --server-meta with verified max_running "
                 "is required (fail-closed)")
    meta = _load_server_meta(meta_path)

    # Precedence: --trajectory profile < --profile < explicit CLI overrides.
    overrides: dict = {}
    profile_label = None
    if getattr(args, "profile", None):
        p = Path(args.profile)
        if p.is_file():
            try:
                pdata = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                sys.exit(f"--profile: invalid JSON: {exc}")
            if isinstance(pdata, dict) and ("trajectory" in pdata or "cx" in pdata
                                            or "turns_per_block" in pdata
                                            or "blocks" in pdata):
                profile_path = str(p)
                profile_label = pdata.get("profile") or p.name
            else:
                profile_label, _ = _load_profile_arg(args.profile)
        else:
            profile_label, _ = _load_profile_arg(args.profile)
        overrides["profile"] = profile_label
    for flag, key in (("admission_policy", "admission_policy"),
                      ("admission_fill_ratio", "admission_fill_ratio"),
                      ("hold_policy", "hold_policy"),
                      ("spec_control_arm", "spec_control_arm")):
        val = getattr(args, flag, None)
        if val is not None:
            overrides[key] = val
    if getattr(args, "categories", None) is not None:
        overrides["blocks"] = list(args.categories)
    capability_provider = _load_capability_provider(
        getattr(args, "capability_provider", None),
        raw_spec_off=bool(getattr(args, "raw_spec_off", False)))
    if capability_provider is not None:
        overrides["capability_provider"] = capability_provider
    if getattr(args, "spec_control_arm", None) is not None:
        overrides["spec_control_arm"] = args.spec_control_arm
    overrides["profile_overrides"] = {
        k: trajectory._json_safe(v) for k, v in overrides.items()
        if k != "profile_overrides"}
    try:
        resolved = trajectory.resolve_trajectory_config(profile_path, overrides)
    except ValueError as exc:
        sys.exit(f"smart-run trajectory config error: {exc}")
    if getattr(args, "no_top_k", False):
        # The profile resolver intentionally ignores None overrides, so set the
        # explicit omitted sentinel after resolution; the client then leaves
        # top_k out instead of receiving the profile's numeric default.  The
        # resolved profile hash must cover the effective override, otherwise
        # provenance would still describe the numeric-default profile.
        resolved["top_k"] = None
        resolved["profile_hash"] = trajectory._sha256_obj({
            k: v for k, v in resolved.items()
            if k not in ("clock", "cancel_event", "cancel_flag",
                         "system_sampler", "profile_hash")})
    cx = int(resolved["cx"])
    gate_issues = concurrency_gate_issues(meta, cx)
    if gate_issues:
        sys.exit(f"smart-run trajectory (CX={cx}): " + "; ".join(gate_issues))

    # Fail closed on unverified RAW/spec-off claims before any output write.
    arm_match = trajectory._resolve_spec_control_arm(
        resolved, resolved["profile_hash"], resolved.get("corpus_hash"))
    cap_check = trajectory._capability(
        resolved.get("capability_provider"), "raw",
        spec_control_arm=(arm_match["arm"] if arm_match["matched"] is not False
                          else None),
        spec_control_match=arm_match)
    provider = resolved.get("capability_provider")
    declared_raw = (isinstance(provider, dict)
                    and isinstance(provider.get("raw_capability"), dict)
                    and provider["raw_capability"].get("verified") is True)
    if (getattr(args, "raw_spec_off", False) or declared_raw) and cap_check["state"] != "verified":
        sys.exit(f"smart-run trajectory: unverified raw spec-off claim "
                 f"({cap_check['reason']}); refusing to enable RAW")

    meta_field = _server_meta_field(meta, missing_reason=traj_missing_reason)
    max_running = int(meta["max_running"])
    run_dir = run_id = gpu_start = None
    if args.out:
        out = _resolve_out(args.out, args.model, args.name, "trajectory.json")
        print(f"output: {out}")
    else:
        run_dir, run_id, gpu_start = _open_default_run(
            args, args.model, args.endpoint)
        out = run_dir / "report.json"
    update.settle()
    started_wall = time.time()
    mono_at_start = time.monotonic()
    from . import server_kv
    telemetry_provider = None
    try:
        telemetry_provider = server_kv.BasaltTelemetryProvider(
            args.endpoint, model=args.model, timeout_s=2.0,
            api_key=key,
            clock_ns=lambda: int(round(time.monotonic() * 1e9)),
            clock_id="monotonic_ns:absolute",
            expected_scope=(
                getattr(args, "telemetry_scope", None)
                or f"model:{args.model}"))
        telemetry_provider.start(int(round(time.monotonic() * 1e9)))
    except Exception as exc:
        print(f"warning: server-kv collector unavailable: {exc}")
        telemetry_provider = None

    # G7: client-machine system sampler tagged with phase 'trajectory'.
    sample_interval = (getattr(args, "system_sample_interval", None)
                       or getattr(args, "sampler_interval", None) or 1.0)
    sampling_enabled = getattr(args, "system_sampling", None)
    if sampling_enabled is None:
        sampling_enabled = True
    try:
        sampler = SystemSampler(interval=float(sample_interval),
                                enabled=bool(sampling_enabled))
    except Exception as exc:
        print(f"warning: system sampler unavailable: {exc}")
        sampler = None
    # trajectory.run_trajectory owns phase 'trajectory', start/stop and the
    # single client_machine system-document projection.

    cancel_event = asyncio.Event()

    async def _run_trajectory() -> dict:
        loop = asyncio.get_running_loop()
        prev_handler = None
        installed_loop_handler = False
        try:
            prev_handler = signal.getsignal(signal.SIGINT)
            loop.add_signal_handler(signal.SIGINT, cancel_event.set)
            installed_loop_handler = True
        except (NotImplementedError, RuntimeError, ValueError):
            def _sigint(_signum, _frame):
                cancel_event.set()  # cooperative only; never kill a stream
            try:
                signal.signal(signal.SIGINT, _sigint)
            except (ValueError, OSError):
                pass
        try:
            run_kwargs = dict(
                trajectory=dict(resolved,
                                system_sampler=sampler,
                                telemetry_provider=telemetry_provider,
                                cancel_event=cancel_event),
                output_tokens=args.output_tokens,
                temperature=0.0, top_p=cfg.top_p,
                top_k=resolved.get("top_k"),
                seed=cfg.seed, timeout=cfg.timeout_s, api_key=key,
                extra_body=cfg.extra_body() or None,
                max_running=max_running,
                engine_instance_id=getattr(args, "engine_instance_id", "unknown"),
            )
            return await growing.run_trajectory(
                args.endpoint, args.model, profile=profile_path, **run_kwargs)
        finally:
            if installed_loop_handler:
                try:
                    loop.remove_signal_handler(signal.SIGINT)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
            if prev_handler is not None:
                try:
                    signal.signal(signal.SIGINT, prev_handler)
                except (ValueError, OSError):
                    pass

    try:
        doc = asyncio.run(_run_trajectory())
    finally:
        doc_telemetry = None
        if telemetry_provider is not None:
            try:
                telemetry_provider.stop(int(round(time.monotonic() * 1e9)))
                doc_telemetry = telemetry_provider.export_document()
            except Exception as exc:
                doc_telemetry = {"schema": "server-kv-telemetry/1",
                                 "available": False,
                                 "reason": f"telemetry export error: {exc}",
                                 "samples": [], "probes": []}
    if telemetry_provider is not None and isinstance(doc, dict):
        try:
            if run_dir is not None:
                tel_path = run_dir / "telemetry.jsonl"
                tel_label = "telemetry.jsonl"
            else:
                tel_path = Path(out).with_suffix(".telemetry.jsonl")
                tel_label = tel_path.name
            artifact = server_kv.append_telemetry_jsonl(
                tel_path, doc_telemetry, file_label=tel_label)
            doc_telemetry["artifact"] = artifact
            doc["telemetry_artifact"] = artifact
        except Exception as exc:
            doc_telemetry["artifact"] = {
                "error": f"telemetry.jsonl write failed: {exc}"}
        doc["telemetry"] = doc_telemetry
    finished_wall = time.time()
    # Measurements are recorder-relative (t = monotonic - origin_s); power CSV
    # timestamps are wall-clock epoch.  epoch(t) = (T0 - M0 + origin_s) + t,
    # where T0/M0 are epoch and monotonic at CLI start.  Use that offset so
    # energy windows align with the 1-Hz CSV across monotonic clock domains.
    origin_s = doc.get("run", {}).get("wall_origin_monotonic_s")
    wall_offset = _wall_epoch_offset(started_wall, mono_at_start, origin_s)
    wall_offset_reason = None
    if wall_offset is None:
        wall_offset_reason = (
            "run.wall_origin_monotonic_s missing/invalid; recorder-relative "
            "timestamps cannot be mapped to wall epoch")
    power_groups = _smart_power_groups(doc, started_wall, finished_wall,
                                       wall_offset)
    doc["server_meta"] = meta_field
    doc["server_adapter"] = meta
    run_block = doc.setdefault("run", {})
    run_block.setdefault("model", args.model)
    run_block.setdefault("endpoint", args.endpoint)
    run_block["wall_offset_s"] = wall_offset
    _attach_client_metadata(doc, args, meta)
    if wall_offset_reason:
        run_block["wall_offset_reason"] = wall_offset_reason
    top_k_provenance = _top_k_provenance(args)
    if top_k_provenance is not None:
        doc["request_compatibility"] = top_k_provenance
    from . import fairness
    _attach_power(doc, args, power_groups)
    fairness.attach_fairness(doc, power_series=doc.get("power_series"))
    for issue in validate_smart_run(doc):
        print(f"warning: schema — {issue}")
    status = doc.get("status") or "complete"
    out_path = Path(out) if not run_dir else None
    provenance_extra = _trajectory_provenance_extra(
        doc, args, server_meta=meta,
        telemetry_artifact=doc.get("telemetry_artifact"),
        out_path=out_path)
    doc_synthetic = provenance_extra["synthetic"]
    if doc_synthetic:
        doc["synthetic"] = True
    if run_dir is not None:
        doc["status"] = status
        md, html_text = _render_reports_timed(
            doc, detail="full", markdown=True,
            html=not getattr(args, "no_html", False))
        storage.apply_report_metadata(
            doc, run_id=run_id, comment=args.comment,
            baseline_ref=args.baseline_ref)
        _write_default_run(
            run_dir, run_id, doc, args=args, model=args.model,
            endpoint=args.endpoint, markdown=md, html_text=html_text,
            server_meta=meta, gpu_start=gpu_start,
            gpu_end=storage.capture_client_gpu_snapshot(
                gpu_indices=_client_gpu_indices(args)),
            status=status, reason=doc.get("partial_reason"),
            power_groups=power_groups, extra_provenance=provenance_extra)
        _write_csv_sidecars(doc, run_dir, args)
        print(md)
        return
    storage.apply_report_metadata(
        doc, run_id=None, comment=getattr(args, "comment", None),
        baseline_ref=getattr(args, "baseline_ref", None))
    try:
        _write_out_power_log(out, args)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    md, html_text = _render_reports_timed(
        doc, detail="full", source_path=str(out), markdown=True,
        html=not getattr(args, "no_html", False))
    checkpoint_mod.write_document(out, doc)
    print(f"wrote {out}")
    md_path = Path(out).with_suffix(".md")
    _atomic_write(md_path, md)
    print(f"wrote {md_path}")
    if html_text is not None:
        html_path = _html_path(str(out), getattr(args, "html_out", None))
        _atomic_write(html_path, html_text)
        print(f"wrote {html_path}")
    prov = storage.build_provenance(
        run_id, model=args.model, endpoint=args.endpoint,
        argv=getattr(args, "_argv", None),
        comment=getattr(args, "comment", None),
        server_meta=meta, note=dict(getattr(args, "note", None) or []),
        results=doc, status=status, reason=doc.get("partial_reason"))
    prov.update(provenance_extra)
    prov_path = Path(out).with_suffix(".provenance.json")
    _atomic_write(prov_path, json.dumps(prov, indent=2))
    print(f"wrote {prov_path}")
    _write_csv_sidecars(doc, out, args)


def cmd_smart_run(args):
    from .growing import (
        CATEGORY_TASKS, ResumeWarmupFailed, canonical_engine_instance_id,
        parse_stage_tokens, smart_run,
    )
    from . import calibrate, checkpoint as checkpoint_mod
    if args.engine_instance_id not in (None, "unknown"):
        canon = canonical_engine_instance_id(args.engine_instance_id)
        if not canon.startswith("pid:") or "@" not in canon:
            sys.exit("smart-run: --engine-instance-id must be 'unknown' or "
                     "the canonical cell_gate format pid:<pid>@<start_time>")
        args.engine_instance_id = canon
    cfg = Config.load(args.config)
    _apply_client_gpu_pin(args, cfg)
    _apply_transport_compatibility(args, cfg)
    _validate_power_log(args)
    key = _api_key(args.api_key)
    if getattr(args, "trajectory", None) is not None:
        return _cmd_smart_trajectory(args, cfg, key)
    if not args.stages:
        sys.exit("smart-run: --stages is required unless --trajectory is used")
    stages = [parse_stage_tokens(s) for s in args.stages]
    cats = list(args.categories or CATEGORY_TASKS)
    profile_label, profile_obj = _load_profile_arg(args.profile)
    smart_target_c = max(1, int(getattr(args, "replicates", 1) or 1))
    smart_missing_reason = (
        "server metadata not supplied (--server-meta missing); C1-only "
        "smart-run (replicates=1) allowed (gate at C=1 trivially satisfied)"
        if smart_target_c == 1 else
        "server metadata missing (--server-meta missing); concurrency gate "
        f"requires max_running >= {smart_target_c}")
    server_meta = _resolve_server_meta(
        args, smart_target_c, "smart-run",
        require_meta=smart_target_c > 1,
        missing_reason=smart_missing_reason)
    server_meta_field = _server_meta_field(
        server_meta, missing_reason=smart_missing_reason)
    fname = "calibration.json" if args.calibrate_only else "smart-run.json"
    run_dir = run_id = gpu_start = None
    if args.out:
        out = _resolve_out(args.out, args.model, args.name, fname)
        print(f"output: {out}")
    else:
        run_dir, run_id, gpu_start = _open_default_run(
            args, args.model, args.endpoint)
        out = run_dir / "report.json"
    checkpoint_path = (Path(args.checkpoint) if args.checkpoint
                       else Path(out).parent / checkpoint_mod.CHECKPOINT_FILENAME)
    identity = checkpoint_mod.build_identity(
        profile=profile_obj if profile_obj is not None else profile_label,
        model=args.model, endpoint=args.endpoint,
        binary_sha256=args.binary_sha256, pack_sha256=args.pack_sha256)
    if args.resume:
        try:
            _, _, existing_identity = checkpoint_mod.read_checkpoint(checkpoint_path)
            reasons = (["resume refused: checkpoint does not exist"]
                       if not checkpoint_path.exists()
                       else checkpoint_mod.check_resume_identity(
                           identity, existing_identity))
            if reasons:
                raise checkpoint_mod.ResumeRefused("; ".join(reasons))
        except checkpoint_mod.ResumeRefused as e:
            sys.exit(str(e))
    update.settle()
    cal_started_wall = time.time()
    cal = asyncio.run(calibrate.run_calibration(
        args.endpoint, args.model,
        plan_stages=stages, plan_output_tokens=args.output_tokens,
        replicates=args.replicates, categories=cats,
        temperature=0.0, top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed,
        timeout=cfg.timeout_s, api_key=key,
        extra_body=cfg.extra_body() or None,
        log=print,
    ))
    cal_finished_wall = time.time()
    cal_power_groups = {
        "stages": {},
        "total": {"start": cal_started_wall, "end": cal_finished_wall,
                  "tokens": None, "token_basis": None},
    }
    estimate = cal["estimate"]
    if args.calibrate_only:
        if run_dir is not None:
            md = _simple_run_markdown("smart-run calibration", args.model,
                                      args.comment, "complete", None)
            cal["server_meta"] = server_meta_field
            if server_meta is not None:
                cal["server_adapter"] = server_meta
            _write_default_run(
                run_dir, run_id, cal, args=args, model=args.model,
                endpoint=args.endpoint, markdown=md, server_meta=server_meta,
                gpu_start=gpu_start, gpu_end=storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args)),
                status="complete", power_groups=cal_power_groups)
            print(md)
            return
        storage.apply_report_metadata(
            cal, run_id=None, comment=getattr(args, "comment", None),
            baseline_ref=getattr(args, "baseline_ref", None))
        cal["server_meta"] = server_meta_field
        if server_meta is not None:
            cal["server_adapter"] = server_meta
        _attach_power(cal, args, cal_power_groups)
        try:
            _write_out_power_log(out, args)
        except PowerLogError as exc:
            sys.exit(f"--power-log: {exc}")
        _atomic_write(out, json.dumps(cal, indent=2))
        print(f"wrote {out}")
        return
    run_timeout_s, timeout_source = calibrate.resolve_request_timeout_s(
        profile=profile_obj,
        explicit=args.request_timeout_s, fallback=cfg.timeout_s)
    timeout_issues = calibrate.validate_request_timeout(
        run_timeout_s, estimate, stages)
    if timeout_issues:
        # Fail closed: neither an unverifiable estimate nor a missing profile
        # timeout may start a measured run (BBA-5 "muss").
        if run_dir is not None:
            _write_partial_simple(
                run_dir, run_id, {"calibration": cal}, args=args,
                model=args.model, endpoint=args.endpoint, title="smart-run",
                reason="; ".join(timeout_issues), gpu_start=gpu_start,
                server_meta=server_meta, server_meta_field=server_meta_field)
        sys.exit("; ".join(timeout_issues))
    if args.max_minutes is not None:
        budget_issues = calibrate.check_max_minutes(estimate, args.max_minutes)
        if budget_issues:
            if run_dir is not None:
                _write_partial_simple(
                    run_dir, run_id, {"calibration": cal}, args=args,
                    model=args.model, endpoint=args.endpoint, title="smart-run",
                    reason="; ".join(budget_issues), gpu_start=gpu_start,
                    server_meta=server_meta, server_meta_field=server_meta_field)
            sys.exit("; ".join(budget_issues))
    try:
        smart_started_wall = time.time()
        smart_mono_start = time.monotonic()
        wall_offset = smart_started_wall - smart_mono_start
        doc = asyncio.run(smart_run(
            args.endpoint, args.model, stages, cats,
            replicates=args.replicates,
            output_tokens=args.output_tokens,
            profile=profile_label,
            profile_obj=profile_obj,
            peer_group=args.peer_group,
            temperature=0.0,
            top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed,
            timeout=run_timeout_s if run_timeout_s is not None else cfg.timeout_s,
            api_key=key,
            extra_body=cfg.extra_body() or None,
            engine_instance_id=args.engine_instance_id,
            binary_sha256=args.binary_sha256,
            pack_sha256=args.pack_sha256,
            checkpoint_path=checkpoint_path,
            resume=args.resume,
            measure_client_overhead=args.measure_client_overhead,
        ))
    except (checkpoint_mod.ResumeRefused, ResumeWarmupFailed) as e:
        if run_dir is not None:
            _write_partial_simple(
                run_dir, run_id, {"calibration": cal}, args=args,
                model=args.model, endpoint=args.endpoint, title="smart-run",
                reason=str(e), gpu_start=gpu_start,
                server_meta=server_meta, server_meta_field=server_meta_field)
        sys.exit(str(e))
    smart_finished_wall = time.time()
    smart_power_groups = _smart_power_groups(
        doc, smart_started_wall, smart_finished_wall, wall_offset)
    doc.setdefault("run", {})["wall_offset_s"] = wall_offset
    doc["run"].setdefault("model", args.model)
    doc["run"].setdefault("endpoint", args.endpoint)
    doc["run"]["calibration"] = cal
    _attach_client_metadata(doc, args, server_meta)
    doc["server_meta"] = server_meta_field
    if server_meta is not None:
        doc["server_adapter"] = server_meta
    top_k_provenance = _top_k_provenance(args)
    if top_k_provenance is not None:
        doc["request_compatibility"] = top_k_provenance
    for issue in validate_smart_run(doc):
        print(f"warning: schema — {issue}")
    if run_dir is not None:
        md = _simple_run_markdown("smart-run", args.model, args.comment,
                                  "complete", None)
        storage.apply_report_metadata(
            doc, run_id=run_id, comment=args.comment,
            baseline_ref=args.baseline_ref)
        doc["status"] = "complete"
        doc["partial_reason"] = None
        _write_default_run(
            run_dir, run_id, doc, args=args, model=args.model,
            endpoint=args.endpoint, markdown=md, server_meta=server_meta,
            gpu_start=gpu_start, gpu_end=storage.capture_client_gpu_snapshot(gpu_indices=_client_gpu_indices(args)),
            status="complete", power_groups=smart_power_groups)
        _write_csv_sidecars(doc, run_dir, args)
        print(md)
        return
    storage.apply_report_metadata(
        doc, run_id=None, comment=getattr(args, "comment", None),
        baseline_ref=getattr(args, "baseline_ref", None))
    _attach_power(doc, args, smart_power_groups)
    try:
        _write_out_power_log(out, args)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    checkpoint_mod.write_document(out, doc)
    print(f"wrote {out}")
    _write_csv_sidecars(doc, out, args)


def cmd_report_multi(args):
    from . import b4_report
    model = b4_report.build_comparison(list(args.runs))
    if args.html:
        out_path = (Path(args.html_out) if getattr(args, "html_out", None)
                    else (Path(args.out) if args.out else None))
        html_text = _render_timed(
            model, lambda: b4_report.render_comparison_html(model),
            channels=["html"])
        if out_path:
            _atomic_write(out_path, html_text)
            print(f"wrote {out_path}")
        else:
            print(html_text)
        return
    md = _render_timed(
        model, lambda: b4_report.render_comparison_markdown(model),
        channels=["markdown"])
    if args.out:
        _atomic_write(args.out, md)
        print(f"wrote {args.out}")
    else:
        print(md)


def cmd_compare_basalt_bench(args):
    """Side-by-side comparison of BetterBench parity results and native basalt-bench."""
    from . import basalt_compare
    try:
        rep = basalt_compare.compare_files(args.betterbench, args.native)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.exit(f"compare-basalt-bench: {exc}")
    if getattr(args, "json", False):
        text = json.dumps(rep, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    else:
        text = basalt_compare.render_markdown(rep)
    out = getattr(args, "out", None)
    if out:
        _atomic_write(out, text)
        print(f"wrote {out}")
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")


def cmd_compare(args):
    """Offline paired compare of two results.json (per-category decode-tps).
    Note: only valid if both were collected on the same warm box / interleaved —
    for a rigorous comparison use `ab`."""
    if len(args.results) == 0:
        from . import session
        session.start(betterbench_home() / RUNS_SUBDIR)
        return
    if len(args.results) != 2:
        sys.exit(f"expected 2 results files — or none, for the interactive session — got {len(args.results)}")
    A = json.loads(Path(args.results[0]).read_text())
    B = json.loads(Path(args.results[1]).read_text())
    print("# BetterBench compare (offline, per-category decode t/s)\n")
    print("| category | A med | B med | Δ% | 95% CI | verdict |")
    print("|---|--:|--:|--:|---|---|")
    for cat in sorted(set(A.get("single_stream", {})) & set(B.get("single_stream", {}))):
        a = [r["decode_tps"] for r in A["single_stream"][cat] if r.get("decode_tps")]
        b = [r["decode_tps"] for r in B["single_stream"][cat] if r.get("decode_tps")]
        n = min(len(a), len(b))
        if n < 2:
            continue
        pr = paired_compare(a[:n], b[:n], cat, higher_is_better=True)
        import numpy as np
        print(f"| {cat} | {np.median(a):.1f} | {np.median(b):.1f} | {pr.pct_diff:+.2f}% | "
              f"[{pr.ci_low_pct:+.1f}%,{pr.ci_high_pct:+.1f}%] | "
              f"{'SIG' if pr.significant else 'noise'} |")
    print("\n*Cross-file compares are unpaired in time; prefer `betterbench ab` "
          "for interleaved, drift-cancelled comparisons.*")


def _load_cells_input(path: str) -> list:
    """Load cell descriptions for `plan` (read-only)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"plan: cannot read cells: {e}")
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        cells = data.get("cells")
        if isinstance(cells, list):
            return cells
        # Allow a single-cell object.
        if "topic" in data or "load_key" in data or "ab_block" in data or "block" in data:
            return [data]
    sys.exit("plan: input must be a JSON list of cells or an object with a 'cells' list")



def _finalize_peer_run(doc: dict, args, *, run_dir, out, run_id,
                       gpu_start, server_meta, server_meta_field,
                       doc_telemetry, power_groups, status: str,
                       reason: str | None) -> tuple[str, str | None]:
    """Attach power/telemetry/fairness, render full MD+HTML, write artifacts."""
    from . import fairness, server_kv
    doc["server_meta"] = server_meta_field
    if server_meta is not None:
        doc["server_adapter"] = server_meta
    doc["status"] = status
    doc["partial_reason"] = reason
    storage.apply_report_metadata(
        doc, run_id=run_id if run_dir is not None else None,
        comment=getattr(args, "comment", None),
        baseline_ref=getattr(args, "baseline_ref", None))
    _attach_power(doc, args, power_groups)
    if doc_telemetry is not None:
        if run_dir is not None:
            tel_path = run_dir / "telemetry.jsonl"
            tel_label = "telemetry.jsonl"
        else:
            tel_path = Path(out).with_suffix(".telemetry.jsonl")
            tel_label = tel_path.name
        try:
            artifact = server_kv.append_telemetry_jsonl(
                tel_path, doc_telemetry, file_label=tel_label)
            doc_telemetry["artifact"] = artifact
            doc["telemetry_artifact"] = artifact
        except Exception as exc:
            doc_telemetry["artifact"] = {
                "error": f"telemetry.jsonl write failed: {exc}"}
        doc["telemetry"] = doc_telemetry
    if isinstance(doc.get("telemetry"), dict):
        targets = doc.get("targets") if isinstance(doc.get("targets"), list) else []
        first = targets[0] if targets and isinstance(targets[0], dict) else {}
        covered = []
        uncovered = []
        first_endpoint = first.get("endpoint")
        for t in targets:
            if not isinstance(t, dict):
                continue
            tid = t.get("id")
            if first_endpoint is not None and t.get("endpoint") == first_endpoint:
                covered.append(tid)
            else:
                uncovered.append(tid)
        scope = {
            "mode": "single_endpoint",
            "target_id": first.get("id"),
            "endpoint": first_endpoint,
            "target_count": len(targets),
            "covered_target_ids": covered,
            "uncovered_target_ids": uncovered,
            "warning": (("targets[0]-only collector: endpoints of "
                         + ", ".join(str(x) for x in uncovered)
                         + " were not polled") if uncovered else None),
        }
        doc["telemetry"]["collector_scope"] = scope
    fair = fairness.peer_load_fairness(
        doc, power_series=doc.get("power_series"))
    doc["fairness"] = fair
    if isinstance(doc.get("run"), dict):
        doc["run"]["fairness_denominators"] = fair["denominators"]
    md, html_text = _render_reports_timed(
        doc, detail="full", markdown=True, html=True)
    if run_dir is not None:
        _write_default_run(
            run_dir, run_id, doc, args=args, model=str(args.arm),
            endpoint=args.targets, markdown=md, html_text=html_text,
            server_meta=server_meta, gpu_start=gpu_start,
            gpu_end=storage.capture_client_gpu_snapshot(
                gpu_indices=_client_gpu_indices(args)),
            status=status, reason=reason, power_groups=power_groups)
        print(md)
        return md, html_text
    try:
        _write_out_power_log(out, args)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    _atomic_write(out, json.dumps(doc, indent=2))
    print(f"wrote {out}")
    print(md)
    _emit_html(doc, str(out), getattr(args, "html_out", None),
               getattr(args, "no_html", False), detail="full",
               html_text=html_text)
    return md, html_text


def cmd_peer_run(args):
    from .peer_load import normalize_targets, run_peer_load, validate_peer_load
    cfg = Config.load(args.config)
    _apply_client_gpu_pin(args, cfg)
    peer_target_c = int(args.client_count)
    peer_missing_reason = (
        "server metadata not supplied (--server-meta missing); C1-only peer "
        "run (client_count=1) allowed (gate at C=1 trivially satisfied)"
        if peer_target_c == 1 else
        "server metadata missing (--server-meta missing); concurrency gate "
        f"requires max_running >= {peer_target_c}")
    server_meta = _resolve_server_meta(
        args, peer_target_c, "peer-run",
        require_meta=peer_target_c > 1,
        missing_reason=peer_missing_reason)
    server_meta_field = _server_meta_field(
        server_meta, missing_reason=peer_missing_reason)
    _validate_power_log(args)
    key = _api_key(args.api_key)
    try:
        raw_targets = json.loads(Path(args.targets).read_text())
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"peer-run: cannot read targets: {e}")
    try:
        targets = normalize_targets(raw_targets)
    except ValueError as e:
        sys.exit(f"peer-run: {e}")
    run_dir = run_id = gpu_start = None
    if args.out:
        out = _resolve_out(args.out, "peer-run", args.arm, "peer-run.json")
        print(f"output: {out}")
    else:
        run_dir, run_id, gpu_start = _open_default_run(
            args, args.model if hasattr(args, "model") else "peer-run", targets)
        out = run_dir / "report.json"
    update.settle()
    from . import server_kv
    telemetry_provider = None
    doc_telemetry = None
    try:
        first = targets[0] if targets else None
        if first is not None:
            telemetry_provider = server_kv.BasaltTelemetryProvider(
                first["endpoint"], model=first["model"], timeout_s=2.0,
                api_key=key,
                clock_ns=lambda: int(round(time.monotonic() * 1e9)),
                clock_id="monotonic_ns:absolute",
                expected_scope=(getattr(args, "telemetry_scope", None)
                                or f"model:{first['model']}"))
            telemetry_provider.start(int(round(time.monotonic() * 1e9)))
    except Exception as exc:
        print(f"warning: server-kv collector unavailable: {exc}")
        telemetry_provider = None
        doc_telemetry = {
            "schema": server_kv.SCHEMA, "available": False,
            "reason": f"server-kv collector unavailable: {exc}",
            "samples": [], "probes": []}
    peer_started_wall = time.time()
    doc = None
    peer_error = None
    try:
        doc = asyncio.run(run_peer_load(
            targets,
            peer_group=args.peer_group,
            arm=args.arm,
            client_count=args.client_count,
            context=args.context,
            output_tokens=args.output_tokens,
            requests_per_client=args.requests_per_client,
            pair_id=args.pair_id,
            temperature=0.0,
            top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed,
            timeout=cfg.timeout_s,
            api_key=key,
            extra_body=cfg.extra_body() or None,
            server_adapters=args.server_adapter or None,
            log=print,
        ))
    except ValueError as e:
        peer_error = e
    finally:
        if telemetry_provider is not None:
            try:
                telemetry_provider.stop(int(round(time.monotonic() * 1e9)))
                doc_telemetry = telemetry_provider.export_document()
            except Exception as exc:
                doc_telemetry = {
                    "schema": server_kv.SCHEMA, "available": False,
                    "reason": f"telemetry export error: {exc}",
                    "samples": [], "probes": []}
    peer_finished_wall = time.time()
    peer_power_groups = {
        "phases": {"peer_run": {"start": peer_started_wall,
                                "end": peer_finished_wall,
                                "tokens": None, "token_basis": None}},
        "total": {"start": peer_started_wall, "end": peer_finished_wall,
                  "tokens": None, "token_basis": None},
    }
    if peer_error is not None:
        reason = str(peer_error)
        if run_dir is not None or args.out:
            partial = {
                "schema": "peer-load/1",
                "run": {
                    "peer_group": args.peer_group,
                    "arm": args.arm,
                    "pair_id": args.pair_id,
                    "client_count": args.client_count,
                    "stage": str(args.context),
                    "context_tokens": None,
                    "requests_per_client": args.requests_per_client,
                },
                "targets": targets,
                "gpus": [],
                "requests": [],
                "summary": {
                    "request_count": 0, "ok_count": 0, "error_count": 0,
                    "agg_output_tps": None, "common_wall_ms": None,
                    "ttft_ms": {"n": 0, "p95": "not_supplied"},
                },
            }
            _finalize_peer_run(
                partial, args, run_dir=run_dir, out=out, run_id=run_id,
                gpu_start=gpu_start, server_meta=server_meta,
                server_meta_field=server_meta_field,
                doc_telemetry=doc_telemetry, power_groups=peer_power_groups,
                status="partial", reason=reason)
        sys.exit(f"peer-run: {peer_error}")
    for issue in validate_peer_load(doc):
        print(f"warning: peer-load — {issue}")
    _finalize_peer_run(
        doc, args, run_dir=run_dir, out=out, run_id=run_id,
        gpu_start=gpu_start, server_meta=server_meta,
        server_meta_field=server_meta_field, doc_telemetry=doc_telemetry,
        power_groups=peer_power_groups, status="complete", reason=None)

def cmd_power_sidecar(args):
    """1-Hz nvidia-smi UUID power-log producer (external --power-log input)."""
    from . import power_sidecar
    argv = []
    if args.uuids:
        argv += ["--uuids", *args.uuids]
    if args.targets:
        argv += ["--targets", args.targets]
    argv += ["--interval", str(args.interval), "--out", args.out]
    if args.duration is not None:
        argv += ["--duration", str(args.duration)]
    if args.until_file:
        argv += ["--until-file", args.until_file]
    if args.nvidia_smi:
        argv += ["--nvidia-smi", args.nvidia_smi]
    if getattr(args, "query_timeout", None) is not None:
        argv += ["--query-timeout", str(args.query_timeout)]
    if getattr(args, "max_retries", None) is not None:
        argv += ["--max-retries", str(args.max_retries)]
    rc = power_sidecar.main(argv)
    if rc:
        sys.exit(rc)


def _saved_power_groups(doc: dict) -> dict | None:
    """Epoch window groups stored in a run document (no clock-domain guessing)."""
    def _num(value):
        if (isinstance(value, (int, float)) and not isinstance(value, bool)):
            number = float(value)
            return number if math.isfinite(number) else None
        return None

    pe = doc.get("power_energy") if isinstance(doc.get("power_energy"), dict) else {}
    groups: dict = {}
    for group_key in ("stages", "phases"):
        src = pe.get(group_key)
        if isinstance(src, dict) and src:
            groups[group_key] = {
                str(name): {
                    "start": spec.get("start") if isinstance(spec, dict) else None,
                    "end": spec.get("end") if isinstance(spec, dict) else None,
                    "tokens": spec.get("tokens") if isinstance(spec, dict) else None,
                    "token_basis": (spec.get("token_basis")
                                    if isinstance(spec, dict) else None),
                }
                for name, spec in src.items() if isinstance(spec, dict)}
    total = pe.get("total") if isinstance(pe.get("total"), dict) else None
    if total is not None:
        groups["total"] = {
            "start": total.get("start"), "end": total.get("end"),
            "tokens": total.get("tokens"),
            "token_basis": total.get("token_basis")}
    total = groups.get("total")
    if (not isinstance(total, dict)
            or _num(total.get("start")) is None
            or _num(total.get("end")) is None
            or _num(total.get("end")) <= _num(total.get("start"))):
        run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
        offset = _num(run.get("wall_offset_s"))
        relative_domain = _num(run.get("wall_origin_monotonic_s")) is not None
        wall_start = _num(run.get("wall_start")) if relative_domain else None
        wall_end = _num(run.get("wall_end")) if relative_domain else None
        if offset is not None and wall_start is not None and wall_end is not None \
                and wall_end > wall_start:
            total_start = offset + wall_start
            total_end = offset + wall_end
        elif offset is not None and isinstance(doc.get("measurements"), list):
            spans = [(_num(m.get("start_monotonic_ms")),
                      _num(m.get("end_monotonic_ms")))
                     for m in doc["measurements"] if isinstance(m, dict)]
            spans = [(a, b) for a, b in spans if a is not None and b is not None]
            if not spans:
                total_start = total_end = None
            else:
                total_start = offset + min(a for a, _ in spans) / 1000.0
                total_end = offset + max(b for _, b in spans) / 1000.0
        else:
            total_start = total_end = None
        tokens = total.get("tokens") if isinstance(total, dict) else None
        basis = total.get("token_basis") if isinstance(total, dict) else None
        groups["total"] = {"start": total_start, "end": total_end,
                           "tokens": tokens, "token_basis": basis}
        if ("stages" not in groups and offset is not None
                and total_start is not None and total_end is not None):
            groups["stages"] = _smart_power_groups(
                doc, total_start, total_end, offset)["stages"]
    return groups or None


def cmd_power_attach(args):
    """Attach an existing 1-Hz power CSV to a saved run and re-render HTML/MD.

    Repeatable post-run path for evidence folders: reuses the document's own
    epoch windows (never mixes monotonic/epoch domains), fails closed on an
    unreadable power log, and re-renders both reports from the same normalized
    model.  Missing overlap stays null with an honest reason.
    """
    import types
    from . import b4_report, fairness
    src_path = Path(args.results)
    try:
        doc = json.loads(src_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        sys.exit(f"power-attach: cannot read {src_path}: {exc}")
    if not isinstance(doc, dict):
        sys.exit("power-attach: document must be a JSON object")
    log_path = Path(args.power_log)
    try:
        power.read_power_log(log_path)
    except PowerLogError as exc:
        sys.exit(f"--power-log: {exc}")
    out_path = Path(args.out) if getattr(args, "out", None) else src_path
    src_prov_path = b4_report.provenance_path_for(str(src_path))
    prov = b4_report.load_provenance(str(src_path))
    prov_path = None
    if prov is not None:
        prov = dict(prov)
        prov["power_log_path"] = str(log_path)
        if out_path == src_path and src_prov_path is not None:
            prov_path = src_prov_path  # update the exact sidecar we loaded
        elif str(src_prov_path or "").endswith(".json.provenance.json"):
            prov_path = Path(str(out_path) + ".provenance.json")
        else:
            prov_path = out_path.with_suffix(".provenance.json")
        run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
        if not run.get("model") and prov.get("model"):
            doc.setdefault("run", {})["model"] = prov.get("model")
        if not run.get("endpoint") and prov.get("endpoint"):
            doc.setdefault("run", {})["endpoint"] = prov.get("endpoint")
    groups = _saved_power_groups(doc)
    attach_args = types.SimpleNamespace(power_log=str(log_path), note=[])
    _attach_power(doc, attach_args, groups)
    counter_path = getattr(args, "counter_log", None)
    if counter_path:
        from . import power_counter
        cpath = Path(counter_path)
        try:
            cdata = power.read_power_log(cpath)
        except PowerLogError as exc:
            sys.exit(f"--counter-log: {exc}")
        cseries = power_counter.parse_counter_csv(
            cdata.decode("utf-8", "replace"))
        cseries["source_sha256"] = storage.sha256_bytes(cdata)
        cseries["source_bytes"] = len(cdata)
        cenergy: dict = {}
        penergy = doc.get("power_energy") if isinstance(
            doc.get("power_energy"), dict) else {}
        # Cross-check additive only: never overwrites trapezoid energy.
        checks: dict = {}
        if groups:
            for group_name, value in groups.items():
                if group_name == "total":
                    spec = value if isinstance(value, dict) else {}
                    cenergy["total"] = power_counter.energy_windows(
                        cseries, {"total": spec}).get("total", {
                            "energy_j": None,
                            "reason": "total window not supplied"})
                    checks["total"] = power_counter.crosscheck_trapezoid(
                        cenergy.get("total"), penergy.get("total"))
                elif isinstance(value, dict):
                    cenergy[group_name] = power_counter.energy_windows(
                        cseries, value)
                    checks[group_name] = {
                        window: power_counter.crosscheck_trapezoid(
                            (cenergy.get(group_name) or {}).get(window),
                            (penergy.get(group_name) or {}).get(window))
                        for window in value
                    }
        doc["power_counter"] = {
            "series": cseries,
            "energy": cenergy,
            "crosscheck_vs_trapezoid": checks,
        }
        if prov is not None:
            prov["counter_log_path"] = str(cpath)
    if isinstance(doc.get("measurements"), list) or doc.get("schema") == "smart-run/1":
        fairness.attach_fairness(doc, power_series=doc.get("power_series"))
        from . import trajectory as trajectory_mod
        trajectory_mod._honest_useful_rates(doc)
    elif doc.get("schema") == "peer-load/1":
        doc["fairness"] = fairness.peer_load_fairness(
            doc, power_series=doc.get("power_series"))
        if isinstance(doc.get("run"), dict):
            doc["run"]["fairness_denominators"] = doc["fairness"]["denominators"]
    # Render BEFORE writing so the stored document includes the same render
    # metadata as a normal run, and stage every artifact as one atomic bundle.
    md, html_text = _render_reports_timed(
        doc, detail=getattr(args, "report_detail", None) or "full",
        source_path=str(out_path), markdown=True,
        html=not getattr(args, "no_html", False), provenance=prov)
    md_path = out_path.with_suffix(".md")
    items: list[tuple[Path, str]] = [(out_path, json.dumps(doc, indent=2))]
    if prov is not None and prov_path is not None:
        items.append((prov_path, json.dumps(prov, indent=2, ensure_ascii=False)))
    items.append((md_path, md))
    html_path = _html_path(str(out_path), getattr(args, "html_out", None))
    if html_text is not None:
        items.append((html_path, html_text))
    if getattr(args, "csv", False) or getattr(args, "csv_out", None):
        csv_dir = Path(getattr(args, "csv_out", None) or out_path.parent)
        csv_dir.mkdir(parents=True, exist_ok=True)
        for name, text in b4_report.build_csv_sidecars(doc).items():
            items.append((csv_dir / name, text))
    _atomic_write_bundle(items)
    print(f"wrote {out_path}")
    if prov_path is not None:
        print(f"wrote {prov_path}")
    print(f"wrote {md_path}")
    if html_text is not None:
        print(f"wrote {html_path}")
    elif getattr(args, "no_html", False) and html_path.exists():
        print(f"warning: --no-html left stale HTML unchanged: {html_path}")
    print(md)


def cmd_plan(args):
    """Read-only cell planner (BBA-8): no engine/GPU/SSH/systemctl."""
    from .cell_plan import plan_cells
    from datetime import date as _date

    cells = _load_cells_input(args.cells)
    today = None
    if getattr(args, "today", None):
        try:
            today = _date.fromisoformat(args.today)
        except ValueError as e:
            sys.exit(f"plan: --today must be YYYY-MM-DD: {e}")
    plan = plan_cells(cells, today=today)
    text = json.dumps(plan, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    out = getattr(args, "out", None)
    if out:
        _atomic_write(out, text)
        print(out)
    else:
        sys.stdout.write(text)


def main(argv=None):
    p = argparse.ArgumentParser(prog="betterbench",
                                description="Real-world LLM inference benchmark.")
    p.add_argument("--version", action="version", version=f"BetterBench {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-update-check", action="store_true",
                        help="don't check whether a newer BetterBench has been "
                             "released (or set BETTERBENCH_NO_UPDATE_CHECK=1)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="benchmark one endpoint", parents=[common])
    r.add_argument("--endpoint", required=True, help="OpenAI-compatible base, e.g. http://host:8080/v1")
    r.add_argument("--model", required=True)
    r.add_argument("--config"); r.add_argument("--corpus")
    r.add_argument("--categories", nargs="*")
    group = r.add_mutually_exclusive_group()
    group.add_argument("--passes", type=_positive_int, metavar="N", dest="passes",
                       help=f"measured passes per category "
                            f"(default {Config().runs_per_category}, or the config file's value)")
    # --runs is the pre-0.2.2 spelling: same dest, so old command lines keep
    # working, and SUPPRESS keeps it out of --help and the usage line.
    group.add_argument("--runs", type=_positive_int, metavar="N", dest="passes",
                       help=argparse.SUPPRESS)
    group.add_argument("--quick", action="store_true",
                       help=f"short smoke run: {QUICK_PASSES} passes per category "
                            f"after {QUICK_WARMUP} warmup — too few passes for a "
                            f"publishable number, use it to check a setup")
    r.add_argument("--warmup", type=_non_negative_int, metavar="N",
                   help=f"discarded passes per category "
                        f"(default {Config().warmup}; {QUICK_WARMUP} under --quick)")
    r.add_argument("--seed", type=int)
    r.add_argument("--greedy", action="store_true", help="temperature=0 (reproducibility)")
    nonce = r.add_mutually_exclusive_group()
    nonce.add_argument("--unique-nonce", dest="unique_nonce", action="store_true",
                       default=None,
                       help="prepend a unique nonce per request (cold prefix cache)")
    nonce.add_argument("--no-unique-nonce", dest="unique_nonce", action="store_false",
                       default=None,
                       help="keep the exact prompt text without a nonce (e.g. shared reference fixture)")
    r.add_argument("--chat-template-kwargs", type=_json_object, metavar="JSON",
                   help='JSON object merged into the request body as chat_template_kwargs, e.g. \'{"enable_thinking": false}\' (overrides config file)')
    # Phase selection. Naming any phase runs only the phases named, so
    # `--prefill` is the whole command for "just re-measure prompt processing".
    phase = r.add_argument_group(
        "phase selection",
        "By default the decode, prefill and concurrency phases run. Name one "
        "or more to run only those, or pass --with-cache to include the "
        "opt-in prefix-cache sweep alongside the defaults.")
    phase.add_argument("--decode", dest="only", action="append_const", const="decode",
                       help="single-stream (batch = 1) decode only")
    phase.add_argument("--prefill", dest="only", action="append_const", const="prefill",
                       help="prompt-processing (prefill) depth sweep only "
                            "(needs no corpus)")
    phase.add_argument("--concurrency", dest="only", action="append_const",
                       const="concurrency", help="concurrency sweep only")
    phase.add_argument("--cache", dest="only", action="append_const",
                       const="cache", help="multi-turn prefix-cache sweep only "
                       "(needs no corpus; runs the phases named, cache last)")
    r.add_argument("--with-cache", action="store_true",
                   help="also run the multi-turn prefix-cache sweep (runs last)")
    r.add_argument("--no-concurrency", action="store_true", help="skip the concurrency sweep")
    r.add_argument("--no-prefill", action="store_true", help="skip the prompt-processing sweep")
    r.add_argument("--cache-sessions", type=_positive_int, metavar="N",
                   help=f"conversations in the prefix-cache sweep "
                        f"(default {Config().cache_sessions})")
    r.add_argument("--cache-turns", type=_positive_int, metavar="N",
                   help=f"turns per conversation, the cold seed included "
                        f"(default {Config().cache_turns})")
    r.add_argument("--cache-seed-tokens", type=_positive_int, metavar="N",
                   help=f"context the follow-ups replay every turn, in tokens "
                        f"(default {Config().cache_seed_tokens})")
    r.add_argument("--cache-reply-tokens", type=_positive_int, metavar="N",
                   help=f"max_tokens per assistant turn (default {Config().cache_reply_max_tokens}; "
                        f"~512 models agent-length replies instead of quick acks)")
    r.add_argument("--concurrency-multiturn", action="store_true",
                   help="run the concurrency sweep as simultaneous multi-turn "
                        "conversations — one session per level slot — instead "
                        "of single-shot requests")
    r.add_argument("--max-model-len", type=int,
                   help="model context window in tokens; overrides auto-detection. "
                        "Prefill depths that don't fit are skipped instead of erroring.")
    r.add_argument("--prefill-cacheable", action="store_true",
                   help="deliberately send the byte-identical prefill prompt every "
                        "pass, to measure a warm prefix cache. By default each "
                        "prefill pass carries a fresh nonce (even with "
                        "--no-unique-nonce, which only affects the decode corpus).")
    r.add_argument("--api-key", default=None,
                   help="sent as 'Authorization: Bearer KEY' to the endpoint "
                        "(or $BETTERBENCH_API_KEY); used on the wire only, "
                        "never recorded in results.json")
    r.add_argument("--name", default=None,
                   help="label for the default run directory, after the timestamp "
                        "(default: the model name)")
    r.add_argument("--note", action="append", type=_kv, metavar="KEY=VALUE",
                   help='free-form metadata recorded in results.json, e.g. --note image=v0.9.3 --note quant=mxfp4 --note tp=2. Repeatable. These are the details that decide whether two results are comparable at all, and there was no way to record them.')
    r.add_argument("--report-detail", choices=DETAILS, default=None,
                   help="report detail grade: full (all §1–§6 sections, default), "
                        "standard (§3+§4+§6), compact (§4 rows + full-report "
                        "pointer)")
    r.add_argument("--server-meta", default=None, metavar="JSON",
                   help="JSON file with server-adapter fields (host/guest_vm/"
                        "gpu0/driver_cuda/power_limit/pool_params/...) for the "
                        "machine block; missing fields stay 'not supplied'")
    r.add_argument("--engine-log",
                   help="engine log file to parse expert-VRAM hit rate and "
                        "PLE-RowCache fill/hit/miss from; fed into engine_fields "
                        "as source=engine_log (else: not supplied)")
    _sys = r.add_mutually_exclusive_group()
    _sys.add_argument("--system-sampling", dest="system_sampling",
                      action="store_true", default=None,
                      help="sample client system metrics per phase (default on)")
    _sys.add_argument("--no-system-sampling", dest="system_sampling",
                      action="store_false", default=None,
                      help="disable the background system sampler")
    _sys.add_argument("--no-sampler", dest="system_sampling",
                      action="store_false", default=None, help=argparse.SUPPRESS)
    r.add_argument("--system-sample-interval", type=float, default=None,
                   metavar="SEC",
                   help="system sampler poll interval (default 1.0 s)")
    r.add_argument("--sampler-interval", type=float, default=None,
                   metavar="SEC", help=argparse.SUPPRESS)
    r.add_argument("--out", default=None,
                   help="explicit output path; default: a versioned directory "
                        "under $BETTERBENCH_HOME (default ~/.betterbench)/runs/ — "
                        "results.json plus the HTML report, nothing in the cwd")
    r.add_argument("--no-html", action="store_true",
                   help="skip the standalone HTML report (written beside --out by default)")
    r.add_argument("--html-out", help="path for the HTML report (default: --out with .html)")
    r.add_argument("--no-top-k", action="store_true",
                   help="omit top_k from chat-completions payloads for "
                        "openai-responses compatibility; does not replace it "
                        "with an invented value and records the omission")
    r.add_argument("--provider", default=None,
                   help="provider name recorded in env.provider for reports")
    _add_storage_flags(r)
    r.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="render a results.json as markdown", parents=[common])
    rep.add_argument("results"); rep.add_argument("--out")
    rep.add_argument("--report-detail", choices=DETAILS, default=None,
                     help="report detail grade: full | standard | compact "
                          "(default: run config/report_detail, else full)")
    rep.add_argument("--html", action="store_true",
                     help="render the standalone HTML report instead of markdown")
    rep.set_defaults(func=cmd_report)

    repm = sub.add_parser("report-multi",
                          help="render an ABBA/Pareto/watt comparison report "
                               "from stored run JSON/CSV files",
                          parents=[common])
    repm.add_argument("runs", nargs="+",
                      help="run directories or report.json/results.json paths")
    repm.add_argument("--out", default=None,
                      help="output path (Markdown, or HTML with --html)")
    repm.add_argument("--html", action="store_true",
                      help="render the single-file HTML comparison report")
    repm.add_argument("--html-out", default=None,
                      help="output path for --html (overrides --out)")
    repm.set_defaults(func=cmd_report_multi)

    ab = sub.add_parser("ab", help="interleaved paired A/B between two endpoints", parents=[common])
    ab.add_argument("--endpoint-a", required=True); ab.add_argument("--endpoint-b", required=True)
    ab.add_argument("--model", required=True)
    ab.add_argument("--config"); ab.add_argument("--corpus"); ab.add_argument("--categories", nargs="*")
    ab.add_argument("--mde", type=float, default=None,
                    help="target minimum detectable effect %% (default: config, else 1.0)")
    ab.add_argument("--max-pairs", type=int, default=None,
                    help="maximum paired samples (default: config, else 200)")
    ab.add_argument("--seed", type=int)
    ab.add_argument("--sampled", action="store_true", help="keep sampling (default greedy)")
    ab.add_argument("--abba", action="store_true",
                    help="fixed-order ABBA A1/B1/B2/A2 blocks (four raw blocks) "
                         "instead of interleaved paired A/B")
    ab.add_argument("--abba-max-cycles", type=int, default=1, metavar="N",
                    help="BBA-12: run up to N full A1/B1/B2/A2 cycles (1..3, default 1). "
                         "1 keeps current behavior. >1 stops early only when the pre-set "
                         "CI over per-cycle B-A differences is narrow enough.")
    ab.add_argument("--abba-ci-width-pct", type=float, default=None, metavar="PCT",
                    help="BBA-12: CI width threshold in percentage points for early stop "
                         "(default: target_mde_pct). Assumption: audit left threshold open.")
    ab_nonce = ab.add_mutually_exclusive_group()
    ab_nonce.add_argument("--unique-nonce", dest="unique_nonce", action="store_true",
                          default=None,
                          help="prepend a unique nonce per request (cold prefix cache)")
    ab_nonce.add_argument("--no-unique-nonce", dest="unique_nonce", action="store_false",
                          default=None,
                          help="keep the exact prompt text without a nonce (e.g. shared reference fixture)")
    ab.add_argument("--chat-template-kwargs", type=_json_object, metavar="JSON",
                    help='JSON object merged into the request body as chat_template_kwargs (overrides config file)')
    ab.add_argument("--api-key-a", default=None,
                    help="'Authorization: Bearer KEY' for endpoint A "
                         "(or $BETTERBENCH_API_KEY)")
    ab.add_argument("--api-key-b", default=None,
                    help="'Authorization: Bearer KEY' for endpoint B "
                         "(or $BETTERBENCH_API_KEY)")
    ab.add_argument("--name", default=None,
                    help="label for the default run directory, after the timestamp")
    ab.add_argument("--note", action="append", type=_kv, metavar="KEY=VALUE",
                    help="free-form metadata recorded in the A/B JSON (repeatable)")
    ab.add_argument("--out", default=None,
                    help="explicit output path; default: a versioned directory "
                         "under $BETTERBENCH_HOME (default ~/.betterbench)/runs/ "
                         "(ab.json)")
    ab.add_argument("--server-meta", default=None, metavar="JSON",
                    help="server-adapter fields for the fail-closed max-running gate")
    _add_storage_flags(ab)
    ab.set_defaults(func=cmd_ab)

    for command in (r, ab):
        command.add_argument("--reasoning-effort", choices=REASONING_EFFORTS,
                             help="request a reasoning effort for every chat completion "
                                  "(uses the server default unless set here or in --config)")

    sr = sub.add_parser(
        "smart-run",
        help="growing-loop run emitting a smart-run/1 document",
        parents=[common],
    )
    sr.add_argument("--endpoint", required=True,
                    help="OpenAI-compatible base, e.g. http://host:8080/v1")
    sr.add_argument("--model", required=True)
    sr.add_argument("--stages", nargs="+", required=False, default=None,
                    help="ascending context targets, e.g. 1k 4k 16k or token counts "
                         "(required unless --trajectory is used)")
    sr.add_argument("--trajectory", nargs="?", const="general", default=None,
                    metavar="PROFILE",
                    help="run the General/Standard trajectory profile (default: "
                         "config/general-standard.json, profile general-standard); "
                         "requires --server-meta with verified max_running >= CX")
    sr.add_argument("--categories", nargs="+", default=None,
                    help="category order (default: prose conv struct raw)")
    sr.add_argument("--replicates", type=_positive_int, default=1)
    sr.add_argument("--output-tokens", type=_positive_int, default=256)
    sr.add_argument("--profile", default=None,
                    help="BBA-2 profile JSON path (strict smart_profile loader; "
                         "drives timeout gate and identity hash) or a plain "
                         "label recorded in the document")
    sr.add_argument("--request-timeout-s", type=float, default=None,
                    help="contract override for smart_profile.request_timeout_s; "
                         "checked against twice the longest expected TTFT")
    sr.add_argument("--peer-group", default="solo")
    sr.add_argument("--engine-instance-id", default="unknown")
    sr.add_argument("--binary-sha256", default=None,
                    help="engine binary SHA-256 for checkpoint resume gate")
    sr.add_argument("--pack-sha256", default=None,
                    help="model pack SHA-256 for checkpoint resume gate")
    sr.add_argument("--checkpoint", default=None,
                    help="checkpoint measurements.jsonl path "
                         "(default: beside --out)")
    sr.add_argument("--resume", action="store_true",
                    help="resume from checkpoint only when profile hash, model, "
                         "endpoint, binary SHA-256 and pack SHA-256 all match; "
                         "a missing SHA refuses resume")
    sr.add_argument("--measure-client-overhead", action="store_true",
                    help="record client-side overhead timings per request "
                         "(opt-in; without it values stay null). "
                         "response_headers_ms = time to HTTP headers (network + "
                         "parsing + server wait before first chunk); never an "
                         "engine-time sum and never subtracted from TTFT; "
                         "render_ms is measured around report rendering "
                         "(report_meta/measurement); growing per-request "
                         "render_ms stays null with reason; persist_ms only "
                         "with checkpoint")
    sr.add_argument("--calibrate-only", action="store_true",
                    help="run calibration probes and write the estimate only; "
                         "exits before timeout/budget gates and before any "
                         "measured session")
    sr.add_argument("--max-minutes", type=float, default=None,
                    help="fail closed before the session starts when the "
                         "calibrated estimate exceeds this budget; an "
                         "unavailable estimate aborts too")
    sr.add_argument("--config")
    sr.add_argument("--api-key", default=None)
    sr.add_argument("--name", default=None)
    sr.add_argument("--out", default=None,
                    help="explicit output path; default: a versioned directory "
                         "under $BETTERBENCH_HOME/runs/ (smart-run.json)")
    sr.add_argument("--no-html", action="store_true",
                    help="skip the standalone HTML report (Markdown only beside --out)")
    sr.add_argument("--html-out", default=None,
                    help="path for the HTML report (default: --out with .html)")
    sr.add_argument("--csv", action="store_true",
                    help="write additive measurements.csv and rollups.csv "
                         "sidecars from the same normalized run document")
    sr.add_argument("--csv-out", default=None, metavar="DIR",
                    help="directory for --csv sidecars (default: the --out "
                         "or run directory); implies --csv")
    sr.add_argument("--no-top-k", action="store_true",
                    help="omit top_k from chat-completions payloads for "
                         "openai-responses compatibility; does not replace it "
                         "with an invented value and records the omission")
    sr.add_argument("--provider", default=None,
                    help="provider name recorded in run/env for reports")
    sr.add_argument("--server-meta", default=None, metavar="JSON",
                    help="server-adapter fields for the fail-closed max-running gate")
    sr.add_argument("--capability-provider", default=None, metavar="JSON|PATH",
                    help="declarative RAW/spec capability evidence (JSON or file); "
                         "never silently enables RAW without verified evidence")
    sr.add_argument("--spec-control-arm", default=None, metavar="ARM",
                    help="declared matched spec-off control arm id; mismatched "
                         "profile/seed/corpus/config hashes reject the comparison")
    sr.add_argument("--raw-spec-off", action="store_true",
                    help="explicit RAW spec-off claim; fails closed without "
                         "verified engine evidence in --capability-provider")
    sr.add_argument("--admission-policy",
                    choices=("compaction_triggered", "compaction_staggered",
                             "initial", "staggered", "time", "pressure"),
                    default=None,
                    help="trajectory admission policy (default: profile-driven; "
                         "general-standard uses compaction_staggered)")
    sr.add_argument("--admission-fill-ratio", type=float, default=None,
                    metavar="RATIO",
                    help="context fill fraction of effective_trigger_tokens for "
                         "compaction_staggered admission (e.g. 0.25)")
    sr.add_argument("--hold-policy", choices=("hold", "rotate"), default=None,
                    help="trajectory hold/rotation policy (default: hold)")
    sr.add_argument("--synthetic", action="store_true",
                    help="mark this run as synthetic in provenance")
    _sys_sr = sr.add_mutually_exclusive_group()
    _sys_sr.add_argument("--system-sampling", dest="system_sampling",
                         action="store_true", default=None,
                         help="sample client system metrics (default on)")
    _sys_sr.add_argument("--no-system-sampling", dest="system_sampling",
                         action="store_false", default=None,
                         help="disable the background system sampler")
    _sys_sr.add_argument("--no-sampler", dest="system_sampling",
                         action="store_false", default=None,
                         help=argparse.SUPPRESS)
    sr.add_argument("--system-sample-interval", type=float, default=None,
                    metavar="SEC", help="system sampler poll interval (default 1.0 s)")
    _add_storage_flags(sr, has_hash_flags=False)
    sr.set_defaults(func=cmd_smart_run)

    cbb = sub.add_parser(
        "compare-basalt-bench",
        help="side-by-side compare BetterBench parity results with native "
             "basalt-bench JSON (method differences stay labelled)",
        parents=[common])
    cbb.add_argument("--betterbench", required=True,
                     metavar="RESULTS_JSON",
                     help="BetterBench results.json from bb-basalt-bench-parity.")
    cbb.add_argument("--native", required=True, metavar="NATIVE_JSON",
                     help="native basalt-bench JSON output (basalt-bench -o json).")
    cbb.add_argument("--json", action="store_true",
                     help="emit the comparison model as JSON")
    cbb.add_argument("--out", default=None,
                     help="write Markdown/JSON to this path instead of stdout")
    cbb.set_defaults(func=cmd_compare_basalt_bench)

    cmp = sub.add_parser("compare", help="offline compare two results.json", parents=[common])
    cmp.add_argument("results", nargs="*", metavar="RESULT_JSON",
                    help="two results.json to compare in the terminal; with "
                         "none, opens the interactive compare session in a browser")
    cmp.set_defaults(func=cmd_compare)

    plan = sub.add_parser("plan",
                          help="plan cell execution order (read-only, no engine/GPU/SSH/systemctl)",
                          parents=[common])
    plan.add_argument("cells", help="JSON file with cells (list or {\"cells\": [...]})")
    plan.add_argument("--out", default=None,
                      help="write plan JSON to this path (default: stdout)")
    plan.add_argument("--today", default=None,
                      help="override today (YYYY-MM-DD) for buffered_exception expiry checks")
    plan.set_defaults(func=cmd_plan)

    pr = sub.add_parser(
        "peer-run",
        help="peer load driver: barrier + closed-loop clients over weighted targets",
        parents=[common],
    )
    pr.add_argument("--targets", required=True,
                    help="JSON list of targets (endpoint, model, gpu_uuids[], "
                         "slots, optional queue_slots, weight) or {\"targets\": [...]}")
    pr.add_argument("--peer-group", default="solo")
    pr.add_argument("--arm", required=True)
    pr.add_argument("--pair-id", required=True,
                    help="pairing id; scaling requires equal pair_id and stage")
    pr.add_argument("--client-count", type=_positive_int, default=1)
    pr.add_argument("--context", default="1k",
                    help="context target tokens or stage label, e.g. 1k/4k/16k")
    pr.add_argument("--output-tokens", type=_positive_int, default=256)
    pr.add_argument("--requests-per-client", type=_positive_int, default=1)
    pr.add_argument("--server-adapter", action="append", default=None,
                    help="server-adapter/1 JSON file; repeat once per host "
                         "(missing file fields stay empty)")
    pr.add_argument("--config")
    pr.add_argument("--api-key", default=None)
    pr.add_argument("--out", default=None,
                    help="explicit output path; default: a versioned directory "
                         "under $BETTERBENCH_HOME/runs/ (peer-run.json)")
    pr.add_argument("--server-meta", default=None, metavar="JSON",
                    help="server-adapter fields for the fail-closed max-running gate")
    _add_storage_flags(pr)
    pr.set_defaults(func=cmd_peer_run)

    psc = sub.add_parser(
        "power-sidecar",
        help="1-Hz nvidia-smi UUID power CSV producer for --power-log",
        parents=[common],
    )
    psc.add_argument("--uuids", nargs="+", default=None,
                     help="required GPU UUIDs (space- or comma-separated); "
                          "alternative to --targets")
    psc.add_argument("--targets", default=None,
                     help="peer-run targets JSON; derives the gpu_uuids list")
    psc.add_argument("--interval", type=float, default=1.0)
    psc.add_argument("--out", required=True)
    psc.add_argument("--duration", type=float, default=None)
    psc.add_argument("--until-file", default=None)
    psc.add_argument("--nvidia-smi", default=None)
    psc.add_argument("--query-timeout", type=float, default=None, metavar="SEC",
                     help="per-call nvidia-smi timeout (default 6 s)")
    psc.add_argument("--max-retries", type=int, default=2, metavar="N",
                     help="retries for a transient nvidia-smi timeout before "
                          "recording an honest INVALID_POWER_GAP (default 2)")
    psc.set_defaults(func=cmd_power_sidecar)

    pa = sub.add_parser(
        "power-attach",
        help="attach an existing 1-Hz power CSV to a saved run document and "
             "re-render HTML/Markdown from the same normalized model",
        parents=[common],
    )
    pa.add_argument("results", metavar="RUN_JSON",
                    help="saved run document (report.json/smart-run.json)")
    pa.add_argument("--power-log", required=True, metavar="CSV",
                    help="finished 1-Hz power CSV (UUID keyed, UTC-Z)")
    pa.add_argument("--counter-log", default=None, metavar="CSV",
                    help="optional separate NVML cumulative-energy counter CSV "
                         "(header timestamp,uuid,energy_mJ_total); attached "
                         "additively as counter-delta energy, never mixed "
                         "into the 1-Hz trapezoid energy")
    pa.add_argument("--out", default=None, metavar="JSON",
                    help="output JSON path (default: update the input document)")
    pa.add_argument("--html-out", default=None,
                    help="HTML path (default: --out with .html)")
    pa.add_argument("--no-html", action="store_true",
                    help="write JSON and Markdown only")
    pa.add_argument("--csv", action="store_true",
                    help="write additive measurements.csv and rollups.csv "
                         "sidecars from the same normalized run document")
    pa.add_argument("--csv-out", default=None, metavar="DIR",
                    help="directory for --csv sidecars (default: the output "
                         "JSON directory); implies --csv")
    pa.add_argument("--report-detail", choices=DETAILS, default=None,
                    help="report detail grade (default full)")
    pa.set_defaults(func=cmd_power_attach)

    args = p.parse_args(argv)
    args._argv = list(sys.argv[1:] if argv is None else argv)
    # Started before the work, reported after it: on a run that takes hours the
    # answer is long since in, and a notice at the end is the one the user is
    # still looking at.
    update.start(disabled=args.no_update_check)
    # Only an explicit --out pre-creates its directory; the default run
    # directories are created at write time (a run that dies in validation
    # leaves nothing), and report/compare without --out write nothing
    # (a stray `results/x/` in the cwd used to be created for them).
    if getattr(args, "out", None):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    args.func(args)
    notice = update.notice()
    if notice:
        print(notice)


if __name__ == "__main__":
    main()
