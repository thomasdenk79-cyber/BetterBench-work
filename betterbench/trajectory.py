"""Canonical General/Standard trajectory for the single ``smart-run`` runner (B3).

This is a schedule extension of the existing runner primitives, not a second
framework: it calls the same module-level ``growing.stream_chat`` seam, emits
the same ``smart-run/1`` document shape (plus root ``events[]`` /
``measurements[]`` echoes) and reuses the power/report contracts.

Trajectory rules (OWNER CONTRACT @ 555b61a):
* A1 starts at C1 and walks ordered category blocks (prose, struct, conv, raw).
* When the last admitted agent completes its first successful compaction, the
  next agent A{n+1} is admitted immediately while earlier agents keep running
  with their compacted history.
* Every turn is measured; compaction is a charged measured turn itself.
* Missing telemetry/capability stays ``unknown`` + reason; no proxies.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

from . import growing
from .prefill import _filler
from .client import is_context_length_error
from .corpus import load_corpus, nonce as make_nonce
from .smart_schema import new_document, RC_FILL_SENTINEL

TRAJECTORY_SOURCE_VERSION = 2
DEFAULT_BLOCKS = ["prose", "struct", "conv", "raw"]
ADMISSION_POLICIES = ("compaction_triggered", "compaction_staggered",
                      "initial", "staggered", "time", "pressure")
HOLD_POLICIES = ("hold", "rotate")
OUTCOME_VERIFIERS = ("declared_outcome", "outcome_verifier")
VERIFIERS = ("captured_model_text", "none") + OUTCOME_VERIFIERS
_EV_OUTCOME_KEYS = (
    "outcome", "expected_outcome", "declared_outcome", "reference",
    "reference_outcome", "expected", "expected_terms", "target",
    "expected_state", "state", "regex", "match", "match_mode",
    "verifier_id", "source",
)
EVIDENCE_KINDS = ("native_exact", "api_timing")
PROBE_POSITIONS = ("early", "middle", "recent", "tool")
_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORD_RE = re.compile(r"[^a-z0-9]+")
_FACT_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")
_HEX_DIGEST_RE = re.compile(r"[0-9A-Fa-f]{4,}")


def _num(value, default=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    v = float(value)
    return v if math.isfinite(v) else default


def _positive_int(value, default=None):
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value if value > 0 else default


def _json_safe(value):
    """Return a JSON-serializable projection of a config value (skip objects)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))
                if _json_safe(v) is not None}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return None


def _sha256_obj(obj) -> str:
    canonical = json.dumps(_json_safe(obj), sort_keys=True,
                           separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _resolve_corpus_dir(value):
    """Resolve a declared corpus root against cwd or the repository root."""
    if not value:
        return None
    p = Path(value)
    if p.is_absolute() or p.is_dir():
        return p
    alt = _REPO_ROOT / p
    return alt if alt.is_dir() else p


def _load_declared_corpus(corpus_dir, categories):
    """Load declared corpus prompts; missing category is a config error.

    Additive: optional per-prompt outcome metadata (``expected_outcome``,
    ``reference``, ``expected_state``, ``regex``, ...) from JSONL lines is
    attached to the loaded Prompt object so the outcome verifier can check it.
    The prompt id/messages (and therefore corpus_hash) are unchanged.
    """
    if corpus_dir is None:
        return {}
    loaded = load_corpus(corpus_dir, categories=list(categories))
    missing = [c for c in categories if c not in loaded or not loaded[c]]
    if missing:
        raise ValueError(f"missing corpus category in {corpus_dir}: {missing}")
    root = Path(corpus_dir)
    outcome_errors: list[dict] = []
    for cat, prompts in loaded.items():
        if not isinstance(prompts, list):
            continue
        path = root / f"{cat}.jsonl"
        if not path.is_file():
            continue
        by_id = {p.id: p for p in prompts}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            outcome_errors.append({
                "category": cat, "path": str(path),
                "reason": f"corpus outcome metadata read error: {exc}"})
            continue
        for lineno, line in enumerate(lines, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                outcome_errors.append({
                    "category": cat, "path": str(path), "line": lineno,
                    "reason": f"corpus outcome metadata invalid JSON: {exc}"})
                continue
            if not isinstance(obj, dict) or obj.get("id") not in by_id:
                continue
            decl = {k: obj[k] for k in _EV_OUTCOME_KEYS if k in obj}
            if decl:
                try:
                    setattr(by_id[obj["id"]], "outcome", decl)
                except Exception as exc:
                    outcome_errors.append({
                        "category": cat, "path": str(path), "line": lineno,
                        "prompt_id": obj.get("id"),
                        "reason": f"corpus outcome metadata attach error: {exc}"})
    if outcome_errors:
        loaded["__outcome_meta_errors__"] = outcome_errors
    return loaded


def _corpus_hash(corpus: dict) -> str | None:
    if not corpus:
        return None
    payload = {cat: [{"id": p.id, "messages": p.messages}
                     for p in prompts]
               for cat, prompts in sorted(corpus.items())
               if isinstance(prompts, list)
               and all(hasattr(p, "id") and hasattr(p, "messages")
                       for p in prompts)}
    if not payload:
        return None
    return _sha256_obj(payload)


def _normalize_blocks(raw_blocks):
    """Accept category strings or declarative block objects."""
    specs = []
    for entry in raw_blocks:
        if isinstance(entry, str):
            specs.append({"id": entry, "category": entry,
                          "turns_per_block": None, "fixture": None,
                          "weight": None, "mode": None})
        elif isinstance(entry, dict):
            cat = entry.get("category") or entry.get("id")
            if not isinstance(cat, str):
                raise ValueError(f"trajectory block object needs a category: {entry!r}")
            spec = {
                "id": str(entry.get("id") or cat),
                "category": cat,
                "turns_per_block": entry.get("turns_per_block"),
                "fixture": entry.get("fixture"),
                "weight": entry.get("weight"),
                "mode": entry.get("mode"),
            }
            outcome = (entry.get("outcome") or entry.get("expected_outcome")
                       or entry.get("declared_outcome"))
            if outcome is not None:
                spec["outcome"] = outcome
            specs.append(spec)
        else:
            raise ValueError(f"invalid trajectory block: {entry!r}")
    for spec in specs:
        if spec["category"] not in growing.CATEGORY_TASKS:
            raise ValueError(f"unknown trajectory block category: {spec['category']!r}")
        if spec["turns_per_block"] is not None:
            tpb = _positive_int(spec["turns_per_block"], None)
            if tpb is None:
                raise ValueError("block turns_per_block must be a positive integer")
            spec["turns_per_block"] = tpb
    return specs


def _validate_quality_probes(value, turns_per_block):
    """Validate declarative quality_probes (default disabled)."""
    if value is None:
        return {"enabled": False, "probe_turns": [], "positions": [],
                "verifier": "captured_model_text", "redaction": "excerpt_120"}
    if not isinstance(value, dict):
        raise ValueError("quality_probes must be an object")
    enabled = value.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("quality_probes.enabled must be a boolean")
    verifier = value.get("verifier", "captured_model_text")
    if verifier not in VERIFIERS:
        raise ValueError(f"quality_probes.verifier must be one of {list(VERIFIERS)}")
    redaction = value.get("redaction", "excerpt_120")
    positions = [p for p in (value.get("positions") or PROBE_POSITIONS)
                 if p in PROBE_POSITIONS]
    probe_turns = value.get("probe_turns") or []
    if not isinstance(probe_turns, (list, tuple)):
        raise ValueError("quality_probes.probe_turns must be a list")
    cleaned = []
    for t in probe_turns:
        n = _positive_int(t, None)
        if n is None:
            raise ValueError("quality_probes.probe_turns must be positive integers")
        if n > turns_per_block:
            raise ValueError("quality_probes.probe_turns exceeds turns_per_block")
        if n not in cleaned:
            cleaned.append(n)
    if enabled and not cleaned and verifier not in OUTCOME_VERIFIERS:
        raise ValueError("quality_probes.probe_turns required when enabled")
    declared_outcome = value.get("declared_outcome")
    if declared_outcome is not None and not isinstance(declared_outcome, dict):
        raise ValueError("quality_probes.declared_outcome must be an object")
    out = {"enabled": enabled, "probe_turns": sorted(cleaned),
           "positions": positions or list(PROBE_POSITIONS),
           "verifier": verifier, "redaction": redaction}
    if declared_outcome is not None:
        out["declared_outcome"] = declared_outcome
    return out


def load_trajectory_profile(profile):
    """Declarative profile as dict or path; overrides are merged by caller."""
    if profile is None:
        return {}
    if isinstance(profile, dict):
        return dict(profile.get("trajectory", profile))
    text = str(profile)
    p = Path(text)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return dict(data.get("trajectory", data)) if isinstance(data, dict) else {}
    return {"profile": text}


def resolve_trajectory_config(profile=None, overrides: dict | None = None) -> dict:
    """Resolve profile + explicit keyword overrides (kwargs win)."""
    raw = load_trajectory_profile(profile)
    merged = dict(raw)
    if isinstance(overrides, dict):
        merged.update({k: v for k, v in overrides.items() if v is not None})
    aliases = {
        "cx": ("cx", "max_agents", "agents", "max_concurrency"),
        "blocks": ("blocks", "block_categories", "categories", "block_order"),
        "block_increment_tokens": ("block_increment_tokens", "block_tokens",
                                   "block_increment", "increment_tokens",
                                   "block_size_tokens"),
        "initial_context_tokens": ("initial_context_tokens", "start_tokens",
                                   "initial_tokens", "start"),
        "hard_limit_tokens": ("hard_limit_tokens", "hard_limit", "max_context_tokens", "H"),
        "reserve_output_tokens": ("reserve_output_tokens", "max_tokens_reserve", "R"),
        "reserve_summary_tokens": ("reserve_summary_tokens", "summary_reserve_tokens", "S"),
        "requested_trigger_tokens": ("requested_trigger_tokens", "trigger_tokens",
                                     "requested_trigger", "trigger"),
        "compact_to_tokens": ("compact_to_tokens", "compact_to", "target_compact_tokens"),
        "max_cycles_per_agent": ("max_cycles_per_agent", "max_compactions",
                                 "cycles_per_agent", "max_cycles"),
        "max_total_turns": ("max_total_turns", "turn_budget", "total_turn_budget"),
        "max_total_tokens": ("max_total_tokens", "token_budget"),
        "time_budget_s": ("time_budget_s", "budget_s", "max_seconds"),
        "max_running": ("max_running", "server_max_running", "slots"),
        "weights": ("weights", "block_weights", "category_weights"),
        "turns_per_block": ("turns_per_block", "turns_in_block"),
        "corpus_dir": ("corpus_dir", "standard_corpus_dir"),
        "fixture": ("fixture", "corpus_fixture"),
        "quality_probes": ("quality_probes",),
        "admission_policy": ("admission_policy",),
        "hold_policy": ("hold_policy",),
        "admission_stagger_turns": ("admission_stagger_turns",),
        "admission_interval_s": ("admission_interval_s",),
        "admission_pressure_ratio": ("admission_pressure_ratio",),
        "admission_fill_ratio": ("admission_fill_ratio",),
        "capability_provider": ("capability_provider",),
        "spec_control_arm": ("spec_control_arm",),
        "system_sampler": ("system_sampler",),
        "slo": ("slo",),
    }
    out = {}
    overrides = overrides if isinstance(overrides, dict) else {}
    for canon, names in aliases.items():
        for name in names:
            if name in overrides and overrides[name] is not None:
                out[canon] = overrides[name]
                break
        else:
            for name in names:
                if name in merged and merged[name] is not None:
                    out[canon] = merged[name]
                    break
    for name in ("max_running", "server_max_running", "slots"):
        if name in overrides and overrides[name] is None:
            out["max_running"] = None
            break
    else:
        for name in ("max_running", "server_max_running", "slots"):
            if name in merged and merged[name] is None:
                out["max_running"] = None
                break
    # top_k accepts an explicit None as the "omitted" sentinel (--no-top-k);
    # other None overrides keep their historical ignore behavior.
    if "top_k" in overrides:
        out["top_k"] = overrides["top_k"]
    for key, value in merged.items():
        if key not in out:
            out[key] = value
    out["cx"] = _positive_int(out.get("cx"), 3)
    blocks = out.get("blocks") or DEFAULT_BLOCKS
    if isinstance(blocks, str):
        blocks = [b.strip() for b in blocks.split(",") if b.strip()]
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise ValueError("trajectory blocks must be a non-empty list")
    specs = _normalize_blocks(blocks)
    out["block_specs"] = specs
    out["blocks"] = [s["category"] for s in specs]
    # turns_per_block: positive int, default 1 for backward compatibility.
    tpb_raw = out.get("turns_per_block", 1)
    if tpb_raw is not None:
        turns_per_block = _positive_int(tpb_raw, None)
        if turns_per_block is None:
            raise ValueError("turns_per_block must be a positive integer")
    else:
        turns_per_block = 1
    out["turns_per_block"] = turns_per_block
    out["quality_probes"] = _validate_quality_probes(
        out.get("quality_probes"), turns_per_block)
    policy = out.get("admission_policy", "compaction_triggered")
    if policy not in ADMISSION_POLICIES:
        raise ValueError(f"admission_policy must be one of {list(ADMISSION_POLICIES)}")
    out["admission_policy"] = policy
    hold = out.get("hold_policy", "hold")
    if hold not in HOLD_POLICIES:
        raise ValueError(f"hold_policy must be one of {list(HOLD_POLICIES)}")
    out["hold_policy"] = hold
    if policy == "time":
        interval = _num(out.get("admission_interval_s"), None)
        if interval is None or interval <= 0:
            raise ValueError("admission_policy=time requires positive admission_interval_s")
        out["admission_interval_s"] = interval
    if policy == "staggered":
        st = _positive_int(out.get("admission_stagger_turns"), 1)
        out["admission_stagger_turns"] = st
    if policy == "pressure":
        ratio = _num(out.get("admission_pressure_ratio"), 0.8)
        if ratio is None or ratio <= 0 or ratio > 1:
            raise ValueError("admission_pressure_ratio must be in (0, 1]")
        out["admission_pressure_ratio"] = ratio
    if policy == "compaction_staggered":
        ratio = _num(out.get("admission_fill_ratio"), 0.25)
        if ratio is None or ratio <= 0 or ratio > 1:
            raise ValueError("admission_fill_ratio must be in (0, 1]")
        out["admission_fill_ratio"] = ratio
    # Declared corpus/fixture workload; _filler is transport padding only.
    corpus_dir = _resolve_corpus_dir(out.get("corpus_dir"))
    if corpus_dir is not None:
        if not corpus_dir.is_dir():
            raise ValueError(f"corpus_dir not found: {corpus_dir}")
        corpus = _load_declared_corpus(corpus_dir, set(out["blocks"]))
        out["corpus_dir"] = str(corpus_dir)
        out["corpus_hash"] = _corpus_hash(corpus)
        if corpus.get("__outcome_meta_errors__"):
            out["corpus_outcome_metadata_errors"] = list(
                corpus["__outcome_meta_errors__"])
        # Duplicate fixture/weight declarations are a config error.
        seen = set()
        for spec in specs:
            key = (spec["fixture"] or spec["category"], spec["weight"])
            if spec["fixture"] and key in seen and spec["weight"] is not None:
                raise ValueError(f"duplicate declared fixture weight: {spec['fixture']}")
            seen.add(key)
    elif out.get("fixture"):
        raise ValueError("fixture requires a declared corpus_dir")
    for key, default in (
        ("block_increment_tokens", 50000),
        ("initial_context_tokens", 0),
        ("hard_limit_tokens", 262144),
        ("reserve_output_tokens", 1024),
        ("reserve_summary_tokens", 1024),
        ("compact_to_tokens", 16384),
        ("max_cycles_per_agent", 2),
    ):
        val = _positive_int(out.get(key), None)
        if key == "initial_context_tokens":
            if out.get(key) is None:
                val = default
            elif not isinstance(out.get(key), int) or isinstance(out.get(key), bool) or out[key] < 0:
                val = default
        if val is None:
            val = default
        out[key] = int(out[key] if key == "initial_context_tokens" and isinstance(out.get(key), int) and not isinstance(out.get(key), bool) and out[key] >= 0 else val)
    for key in ("max_total_turns", "max_total_tokens"):
        if out.get(key) is not None:
            v = _positive_int(out[key], None)
            if v is None:
                raise ValueError(f"{key} must be a positive integer")
            out[key] = v
    if out.get("time_budget_s") is not None:
        v = _num(out["time_budget_s"])
        if v is None or v <= 0:
            raise ValueError("time_budget_s must be positive")
        out["time_budget_s"] = v
    H = out["hard_limit_tokens"]
    R = out["reserve_output_tokens"]
    S = out["reserve_summary_tokens"]
    requested = _positive_int(out.get("requested_trigger_tokens"), None)
    if requested is None:
        requested = max(1, H - max(R, S))
    out["requested_trigger_tokens"] = requested
    out["effective_trigger_tokens"] = min(requested, H - max(R, S))
    out["compact_to_tokens_requested"] = out["compact_to_tokens"]
    out["compact_to_tokens"] = min(out["compact_to_tokens"],
                                   max(1, out["effective_trigger_tokens"] - 1))
    out["weights"] = out.get("weights") if isinstance(out.get("weights"), dict) else None
    if "slo" in out and out.get("slo") is not None:
        raw_slo = out.get("slo")
        if not isinstance(raw_slo, dict):
            raise ValueError("slo must be an object with ttft_ms/tpot_ms/e2el_ms")
        slo_clean = {}
        for key in ("ttft_ms", "tpot_ms", "e2el_ms"):
            val = raw_slo.get(key)
            if val is None:
                continue
            n = _num(val)
            if n is None or n <= 0:
                raise ValueError(f"slo.{key} must be a positive number or null")
            slo_clean[key] = n
        out["slo"] = slo_clean
    out["seed"] = int(out.get("seed", 0)) if isinstance(out.get("seed", 0), int) else 0
    out["profile_hash"] = _sha256_obj({k: v for k, v in out.items()
                                       if k not in ("clock", "cancel_event",
                                                    "cancel_flag", "system_sampler",
                                                    "profile_hash")})
    return out


def _filler_text(tokens: int, label: str) -> str:
    """Deterministic visible turn content sized in words (no chars/4 estimate)."""
    n = max(1, int(tokens))
    words = [f"{label}-{i % 97}" for i in range(n)]
    return " ".join(words)


def _norm_text(text) -> str:
    """Case/punctuation-tolerant normalization for captured-text verification."""
    if not isinstance(text, str):
        return ""
    return " ".join(_WORD_RE.sub(" ", text.lower()).split())


def _excerpt(text, fact, redaction: str) -> str | None:
    """Short captured excerpt around a fact (never a synthetic placeholder)."""
    if not isinstance(text, str) or not text.strip():
        return None
    limit = 120 if redaction == "excerpt_120" else 240
    flat = " ".join(text.split())
    needle = str(fact)
    idx = flat.lower().find(needle.lower())
    if idx >= 0:
        start = max(0, idx - 30)
        return flat[start:start + limit]
    return flat[:limit]


def _make_probe_facts(qcfg: dict, *, seed: int, agent_id: str, generation: int,
                      cycle: int, block_id: str, turn_in_block: int) -> list[dict]:
    """Deterministic verifiable fact markers injected into a declared PROSE turn."""
    if not qcfg.get("enabled") or not qcfg.get("probe_turns"):
        return []
    positions = list(qcfg["positions"])
    facts = []
    for slot, position in enumerate(positions):
        basis = f"{seed}:{agent_id}:g{generation}:c{cycle}:{block_id}:t{turn_in_block}:{slot}"
        digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()[:8].upper()
        fact = f"FACT-{agent_id}-G{generation}-T{turn_in_block}-{slot}-{digest}"
        facts.append({"probe_id": f"fact-{agent_id.lower()}-{generation}-{turn_in_block}-{slot:02d}",
                      "fact": fact, "position": position})
    return facts


def _inject_facts(prompt: str, facts: list[dict]) -> str:
    """Place fact markers in the declared prompt (never inside _filler padding)."""
    if not facts:
        return prompt
    text = prompt
    lines = []
    for f in facts:
        phrase = f"Remember the exact anchor token {f['fact']} for this session."
        if f["position"] == "early":
            text = phrase + " " + text
        elif f["position"] == "tool":
            lines.append(f"[tool-note: {f['fact']}]")
        else:
            lines.append(phrase)
    if lines:
        marker = "\n".join(lines)
        if any(f["position"] == "recent" for f in facts):
            text = text + "\n" + marker
        else:
            text = marker + "\n" + text
    return text


def _undeclared_fact_tokens(capture: str, facts: list[dict]) -> list[str]:
    """Detect fact-like tokens from the declared marker family that were not injected."""
    declared = {str(f["fact"]).strip().lower() for f in facts}
    stems: set[str] = set()
    digest_len: int | None = None
    for f in facts:
        parts = str(f["fact"]).strip().split("-")
        if len(parts) < 3 or not parts[0].isalpha() or not _HEX_DIGEST_RE.fullmatch(parts[-1]):
            continue
        stems.add(parts[0].lower())
        digest_len = (len(parts[-1]) if digest_len is None
                      else min(digest_len, len(parts[-1])))
    if not stems or digest_len is None:
        return []
    tail_re = re.compile(rf"[0-9A-Fa-f]{{{digest_len}}}")
    extra: list[str] = []
    for token in _FACT_TOKEN_RE.findall(capture):
        parts = token.split("-")
        if (token.lower() in declared or len(parts) < 3
                or parts[0].lower() not in stems
                or not tail_re.fullmatch(parts[-1])):
            continue
        if token not in extra:
            extra.append(token)
    return extra


def _is_outcome_verifier(qcfg: dict) -> bool:
    return qcfg.get("verifier", "captured_model_text") in OUTCOME_VERIFIERS


def _merge_outcome_decl(base, override):
    if not isinstance(override, dict):
        return base
    merged = dict(base) if isinstance(base, dict) else {}
    merged.update(override)
    return merged


def _select_outcome_declaration(qcfg: dict, *, meta: dict | None, spec: dict | None,
                                category: str, block_id: str | None,
                                prompt_id: str | None) -> tuple[dict | None, str | None]:
    """Resolve a declared outcome for one task (never inferred from filler)."""
    meta = meta if isinstance(meta, dict) else {}
    spec = spec if isinstance(spec, dict) else {}
    root = qcfg.get("declared_outcome")
    root = root if isinstance(root, dict) else None
    base = {}
    sources: list[str] = []
    if root:
        default = {k: v for k, v in root.items() if not k.startswith("by_")}
        if any(k in default for k in _EV_OUTCOME_KEYS):
            base = dict(default)
            sources.append("quality_probes.declared_outcome")
        for selector, wanted, label in (
                ("by_prompt_id", prompt_id, "quality_probes.declared_outcome.by_prompt_id"),
                ("by_block_id", block_id, "quality_probes.declared_outcome.by_block_id"),
                ("by_fixture", meta.get("fixture"),
                 "quality_probes.declared_outcome.by_fixture"),
                ("by_category", category,
                 "quality_probes.declared_outcome.by_category")):
            mapping = root.get(selector)
            if (isinstance(mapping, dict) and wanted is not None
                    and isinstance(mapping.get(wanted), dict)):
                base = _merge_outcome_decl(base, mapping[wanted])
                sources.append(label)
    prompt_decl = meta.get("outcome")
    if isinstance(prompt_decl, dict) and prompt_decl:
        if not base:
            return dict(prompt_decl), "corpus.prompt.outcome"
        base = _merge_outcome_decl(base, prompt_decl)
        sources.append("corpus.prompt.outcome")
    spec_decl = spec.get("outcome")
    if isinstance(spec_decl, dict) and spec_decl:
        if not base:
            return dict(spec_decl), "trajectory.block_spec.outcome"
        base = _merge_outcome_decl(base, spec_decl)
        sources.append("trajectory.block_spec.outcome")
    if base:
        return base, " + ".join(dict.fromkeys(sources))
    return None, None


def _extract_json_object(text: str):
    """Find the first decodable JSON object inside captured model text."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        idx = text.find("{", idx)
        if idx < 0:
            return None
        try:
            obj, _end = decoder.raw_decode(text[idx:])
        except ValueError:
            idx += 1
            continue
        if isinstance(obj, dict):
            return obj


def _verify_declared_outcome(qcfg: dict, declaration: dict | None,
                             captured_text, verifier_result=None) -> dict:
    """Check a declared outcome/reference/state on real captured model text.

    Additive P0-1 verifier: never evaluates ``_filler`` and never infers an
    outcome from the prompt category.  A declared verifier result supplied by a
    caller/runtime is accepted only as an explicit record with provenance.
    """
    base = {
        "declared": bool(declaration),
        "status": "unknown",
        "reason": None,
        "basis": None,
        "source": None,
        "declaration_source": None,
        "expected_terms": [],
        "matched_terms": [],
        "missing_terms": [],
        "match": None,
        "state_checked": False,
        "state_matched": None,
        "regex_checked": False,
        "regex_matched": None,
        "observed_excerpt": None,
    }
    if isinstance(verifier_result, dict) and verifier_result:
        source = verifier_result.get("source") or verifier_result.get("verifier_id")
        source = (source.strip() if isinstance(source, str) and source.strip()
                  else "declared_outcome")
        passed = verifier_result.get("passed")
        if passed is None:
            passed = verifier_result.get("verified")
        if passed is None:
            status_text = str(verifier_result.get("status", "")).strip().lower()
            passed = (True if status_text == "passed"
                      else (False if status_text == "failed" else None))
        base.update(source=source, basis="declared_verifier_result",
                    declaration_source="declared_verifier_result")
        if passed is True:
            base.update(status="passed", reason=None)
        elif passed is False:
            base.update(status="failed",
                        reason=str(verifier_result.get("reason")
                                   or "declared verifier result failed"))
        else:
            detail = verifier_result.get("reason")
            reason = "declared verifier result missing pass/fail"
            if isinstance(detail, str) and detail.strip():
                reason += f": {detail}"
            base.update(status="unknown", reason=reason)
        return base
    if not isinstance(declaration, dict) or not declaration:
        base["reason"] = "no declared outcome for task"
        return base
    capture = captured_text if isinstance(captured_text, str) and captured_text.strip() else None
    if capture is None:
        base["reason"] = "no captured model text for declared outcome verification"
        return base
    terms_raw = None
    for key in ("expected_terms", "expected", "reference", "reference_outcome",
                "target"):
        if declaration.get(key) is not None:
            terms_raw = declaration.get(key)
            break
    terms = []
    if isinstance(terms_raw, str):
        terms = [terms_raw] if terms_raw.strip() else []
    elif isinstance(terms_raw, (list, tuple)):
        terms = [str(t) for t in terms_raw if isinstance(t, (str, int, float))
                 and str(t).strip()]
    elif isinstance(terms_raw, dict) and isinstance(terms_raw.get("terms"), list):
        terms = [str(t) for t in terms_raw["terms"] if str(t).strip()]
    match_mode = str(declaration.get("match") or declaration.get("match_mode")
                     or "normalized_contains").strip().lower()
    state_decl = declaration.get("expected_state")
    if state_decl is None:
        state_decl = declaration.get("state")
    if state_decl is not None and not isinstance(state_decl, dict):
        base.update(reason="declared outcome state must be an object")
        return base
    regex_decl = declaration.get("regex")
    regexes = []
    if isinstance(regex_decl, str) and regex_decl:
        regexes = [regex_decl]
    elif isinstance(regex_decl, (list, tuple)):
        regexes = [str(r) for r in regex_decl if isinstance(r, str) and r]
    if not terms and not state_decl and not regexes:
        base["reason"] = "declared outcome has no expected terms/state/regex"
        return base
    base.update(
        expected_terms=terms, match=match_mode,
        source=("declared_outcome" if not declaration.get("verifier_id")
                else str(declaration.get("verifier_id"))),
        basis="captured_model_text")
    norm_capture = _norm_text(capture)
    checked = False
    failed_any = False
    failure_reasons = []
    if terms:
        checked = True
        if match_mode in ("exact", "normalized_exact"):
            norm_terms = [_norm_text(t) for t in terms]
            passed = bool(norm_terms) and norm_capture in norm_terms
            matched = [t for t, nt in zip(terms, norm_terms) if nt == norm_capture]
            missing = [t for t in terms if t not in matched]
        else:
            matched = []
            missing = []
            for term in terms:
                nt = _norm_text(term)
                hit = bool(nt and nt in norm_capture)
                if hit:
                    matched.append(term)
                else:
                    missing.append(term)
            if match_mode in ("any", "any_term", "any_of"):
                passed = bool(matched)
            else:
                passed = not missing
        base["matched_terms"] = matched
        base["missing_terms"] = missing
        if not passed:
            failed_any = True
            failure_reasons.append("declared outcome terms not found in captured text")
    if state_decl:
        checked = True
        base["state_checked"] = True
        observed_state = _extract_json_object(capture)
        if observed_state is None:
            base["state_matched"] = False
            failed_any = True
            failure_reasons.append("declared state check: no JSON object in captured text")
        else:
            mismatch = []
            for key, expected in state_decl.items():
                if key not in observed_state or observed_state.get(key) != expected:
                    mismatch.append(str(key))
            base["state_matched"] = not mismatch
            if mismatch:
                failed_any = True
                failure_reasons.append(
                    "declared state mismatch: " + ", ".join(mismatch))
    if regexes:
        checked = True
        base["regex_checked"] = True
        try:
            flags = 0 if declaration.get("case_sensitive") is True else re.IGNORECASE
            matched_re = [r for r in regexes if re.search(r, capture, flags)]
            base["regex_matched"] = len(matched_re) == len(regexes)
        except re.error as exc:
            base.update(status="unknown",
                        reason=f"declared outcome regex invalid: {exc}")
            return base
        if not base["regex_matched"]:
            failed_any = True
            failure_reasons.append("declared outcome regex not matched")
    excerpt = capture[:240] if len(capture) > 240 else capture
    base["observed_excerpt"] = " ".join(excerpt.split())
    if not checked:
        base["reason"] = "declared outcome produced no checks"
        return base
    if failed_any:
        base.update(status="failed", reason="; ".join(failure_reasons))
    else:
        base.update(status="passed", reason=None)
    return base


def _verify_probe_facts(qcfg: dict, facts: list[dict], captured_text) -> dict:
    """Evaluate injected facts strictly against real captured model text."""
    verifier = qcfg.get("verifier", "captured_model_text")
    capture = captured_text if isinstance(captured_text, str) and captured_text.strip() else None
    default_reason = None
    if verifier == "none":
        default_reason = "quality_probes.verifier is none"
    elif capture is None:
        default_reason = "no captured model text for probe verification"
    extra_facts = _undeclared_fact_tokens(capture, facts) if not default_reason else []
    hallucination_reason = (
        "undeclared fact-like token(s) in captured text: " + ", ".join(extra_facts[:5])
        if extra_facts else None)
    probes = []
    for f in facts:
        observed = None if default_reason else _excerpt(
            capture, f["fact"], qcfg.get("redaction", "excerpt_120"))
        if default_reason:
            status, reason = "unknown", default_reason
        elif hallucination_reason:
            status, reason = "unknown", hallucination_reason
        else:
            norm_capture = _norm_text(capture)
            norm_fact = _norm_text(f["fact"])
            passed = bool(norm_fact and norm_fact in norm_capture)
            status = "passed" if passed else "failed"
            reason = None
        probes.append({
            "probe_id": f["probe_id"],
            "fact": f["fact"],
            "position": f.get("position"),
            "status": status,
            "observed_excerpt": observed,
            "reason": reason,
        })
    passed = sum(1 for p in probes if p["status"] == "passed")
    failed = sum(1 for p in probes if p["status"] == "failed")
    unknown = sum(1 for p in probes if p["status"] == "unknown")
    reasons = sorted({p["reason"] for p in probes if p["reason"]})
    return {
        "probed": len(probes),
        "passed": passed,
        "failed": failed,
        "unknown": unknown,
        "reason": "; ".join(reasons) if reasons else None,
        "probes": probes,
    }


def _quality_measurement_fields(qcfg: dict, retained: dict | None, *,
                                status: str, cancelled: bool = False,
                                refused: bool = False,
                                truncated: bool = False,
                                outcome: dict | None = None,
                                declared_task_key: str | None = None) -> dict:
    """Tri-state quality_verified/useful_turn fields per contract §1.2–§1.3.

    Additive P0-1: when the verifier is ``declared_outcome``/``outcome_verifier``
    the verified state comes from the outcome check on real captured model text
    (or an explicit declared verifier result); ``retained_facts`` stays a
    separate fact-probe diagnostic and never gates the outcome result.
    """
    if _is_outcome_verifier(qcfg):
        outcome = outcome if isinstance(outcome, dict) else None
        reasons = []
        status_out = outcome.get("status") if outcome else None
        if outcome is None:
            reasons.append("declared outcome not evaluated")
        elif status_out == "passed":
            pass
        elif status_out == "failed":
            reasons.append(outcome.get("reason") or "declared outcome failed")
        else:
            reasons.append(outcome.get("reason") or "declared outcome unknown")
        if status != "ok":
            reasons.append(f"turn status {status}")
        if cancelled or refused or truncated:
            reasons.append("cancelled/refused/truncated turn")
        verified = (not reasons and status_out == "passed" and status == "ok"
                    and not (cancelled or refused or truncated))
        source = None
        if verified:
            source = (outcome.get("source") if outcome and outcome.get("source")
                      else "declared_outcome")
        qv = True if verified else (
            False if (status_out == "failed" or status == "error" or refused
                      or truncated or cancelled) else None)
        return {
            "quality_verified": qv,
            "quality_verified_source": source,
            "quality_reason": None if verified else "; ".join(dict.fromkeys(reasons)),
            "retained_facts": retained,
            "outcome_check": outcome,
            "declared_task_key": declared_task_key,
            "useful_turn": bool(verified and status == "ok" and not (
                cancelled or refused or truncated)),
        }
    if retained is None:
        return {
            "quality_verified": None,
            "quality_verified_source": None,
            "quality_reason": "no quality probe declared for turn",
            "retained_facts": None,
            "outcome_check": None,
            "declared_task_key": declared_task_key,
            "useful_turn": False,
        }
    source = "captured_model_text" if qcfg.get("verifier") == "captured_model_text" else None
    reasons = []
    if qcfg.get("verifier") != "captured_model_text":
        reasons.append("no verifier (quality_probes.verifier=none)")
    if retained.get("reason"):
        reasons.append(retained["reason"])
    if retained.get("failed", 0) or retained.get("unknown", 0):
        reasons.append("probe failure or unknown result")
    if status != "ok":
        reasons.append(f"turn status {status}")
    if cancelled or refused or truncated:
        reasons.append("cancelled/refused/truncated turn")
    if retained.get("probed", 0) == 0:
        reasons.append("no probes evaluated")
    verified = (not reasons and retained.get("probed", 0) > 0
                and retained.get("passed") == retained["probed"])
    reason = None if verified else "; ".join(dict.fromkeys(reasons))
    return {
        "quality_verified": True if verified else (False if retained.get("failed", 0)
                                                   or status == "error" or refused
                                                   or truncated or cancelled else None),
        "quality_verified_source": source if verified else None,
        "quality_reason": reason,
        "retained_facts": retained,
        "outcome_check": None,
        "declared_task_key": declared_task_key,
        "useful_turn": bool(verified and status == "ok" and not (
            cancelled or refused or truncated)),
    }


def _declared_prompt_with_meta(corpus: dict, spec: dict, *, block_no: int,
                               turn_in_block: int, seed: int,
                               agent_id: str) -> tuple[str, dict]:
    """Declared workload prompt plus prompt metadata (never filler text)."""
    cat = spec["category"]
    prompts = corpus.get(cat) or []
    fixture = spec.get("fixture")
    chosen = None
    if fixture:
        for p in prompts:
            if fixture.lower() in p.id.lower() or any(
                    fixture.lower() in str(m.get("content", "")).lower()
                    for m in p.messages):
                chosen = p
                break
    if chosen is None and prompts:
        chosen = prompts[(block_no - 1 + turn_in_block - 1) % len(prompts)]
    if chosen is not None:
        text = "\n".join(str(m.get("content", "")) for m in chosen.messages
                         if m.get("role") != "system")
        meta = {"prompt_id": chosen.id, "category": cat,
                "fixture": fixture, "outcome": getattr(chosen, "outcome", None)}
        return text, meta
    # Legacy/minimal profile without declared corpus_dir: the declared category
    # task is the prompt; _filler is only transport padding appended after it.
    return growing.CATEGORY_TASKS[cat], {
        "prompt_id": None, "category": cat, "fixture": fixture, "outcome": None}


def _declared_prompt(corpus: dict, spec: dict, *, block_no: int, turn_in_block: int,
                     seed: int, agent_id: str) -> str:
    """Declared workload prompt from corpus/fixture (or category task fallback)."""
    return _declared_prompt_with_meta(
        corpus, spec, block_no=block_no, turn_in_block=turn_in_block,
        seed=seed, agent_id=agent_id)[0]


class _Recorder:
    def __init__(self, clock):
        self.clock = clock or time.monotonic
        self.origin_s = self.clock()
        self.origin_ns = int(round(self.origin_s * 1e9))
        self.events: list[dict] = []
        self.peak_active_decode = 0
        self.active_decode = 0
        # Events/measurements are recorder-relative seconds/ns.  Server
        # telemetry uses absolute monotonic ns; the two domains MUST carry
        # different clock_id values (CONTRACT-INTERFACE §0 provenance).
        self.clock_id = "monotonic_ns:seam"
        self.abs_clock_id = "monotonic_ns:absolute"

    def now_s(self) -> float:
        return self.clock() - self.origin_s

    def now_ms(self) -> float:
        return max(0.0, (self.clock() - self.origin_s) * 1000.0)

    def now_ns(self) -> int:
        return int(round((self.clock() - self.origin_s) * 1e9))

    def abs_now_ns(self) -> int:
        return int(round(self.clock() * 1e9))

    def telemetry_clock_id(self) -> str:
        """clock_id paired with abs_now_ns(); tests may override clock_id."""
        if self.clock_id == "monotonic_ns:seam":
            return self.abs_clock_id
        return self.clock_id

    def emit(self, event: str, **fields) -> dict:
        rec = {
            "seq": len(self.events),
            "t_ns": self.now_ns(),
            "clock_id": self.clock_id,
            "agent_id": None,
            "session_id": None,
            "generation": None,
            "event": event,
        }
        rec.update(fields)
        self.events.append(rec)
        return rec


def _get(result, name, default=None):
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _result_error(result) -> str:
    err = _get(result, "error")
    return str(err) if err else ""


def _classify_refusal(result) -> str | None:
    """Explicit OOM/refusal signals only; generic context errors are not OOM."""
    code = _get(result, "status_code")
    if code in (429, 503, 507):
        return "oom" if code == 507 else "admission_refusal"
    text = _result_error(result).lower()
    if not text:
        return None
    if ("cuda out of memory" in text or "out of memory" in text
            or "out_of_memory" in text or "basalt_kv_refused_total{reason=oom}" in text
            or re.search(r"\boom\b", text)):
        return "oom"
    if re.search(r"\b507\b", text):
        return "oom"
    if (re.search(r"\b(429|503)\b", text) or any(tok in text for tok in (
            "refus", "overloaded", "too many requests", "basalt_kv_refused"))):
        return "admission_refusal"
    return None


def _is_refusal(result) -> bool:
    """Explicit admission/pressure refusal signals only (never generic text)."""
    return _classify_refusal(result) is not None


def _evidence_consistent(evidence_kind, evidence) -> str | None:
    """Return a reason when declared RAW evidence is missing/inconsistent."""
    if evidence_kind not in EVIDENCE_KINDS:
        return "raw_capability.evidence_kind must be native_exact or api_timing"
    if not isinstance(evidence, dict) or not evidence:
        return "raw_capability.evidence missing"
    if evidence.get("spec_off") is False:
        return "raw_capability evidence contradicts spec-off"
    if evidence_kind == "native_exact":
        argv = evidence.get("argv")
        if not (isinstance(argv, (list, tuple)) and argv
                and any("--spec-off" in str(a) or "spec_off" in str(a) for a in argv)):
            return "native_exact evidence requires argv with --spec-off"
        if not (isinstance(evidence.get("config_digest"), str)
                and evidence["config_digest"].strip()):
            return "native_exact evidence requires config_digest"
        if not ((isinstance(evidence.get("engine_version"), str)
                 and evidence["engine_version"].strip())
                or (isinstance(evidence.get("checkpoint_digest"), str)
                    and evidence["checkpoint_digest"].strip())):
            return "native_exact evidence requires engine_version or checkpoint_digest"
        return None
    # api_timing: distinct from native_exact; no argv claim of native execution.
    if evidence.get("argv"):
        return "api_timing evidence must not carry native_exact argv"
    if not (isinstance(evidence.get("config_digest"), str)
            and evidence["config_digest"].strip()):
        return "api_timing evidence requires config_digest"
    if not any(isinstance(evidence.get(k), str) and evidence[k].strip()
               for k in ("endpoint", "api_baseline", "reference")):
        return "api_timing evidence requires endpoint or api_baseline"
    return None


def _capability(capability_provider, category: str, *,
                spec_control_arm=None, spec_control_match=None) -> dict:
    """Tri-state RAW/spec capability evidence; never inferred from category.

    Declarative ``capability_provider`` objects with ``raw_capability`` require
    ``verified is True`` plus internally consistent ``native_exact`` or
    ``api_timing`` evidence.  Legacy provider dicts (``{"raw": "verified",
    "verified": True}``) keep their historical semantics for T1–T20.
    """
    out = {"state": "unknown", "reason": "capability_provider missing",
           "verified": False, "evidence_kind": None,
           "spec_mode": "unknown", "spec_control_arm": spec_control_arm}
    if capability_provider is None:
        return out
    try:
        raw = capability_provider() if callable(capability_provider) else capability_provider
    except Exception as exc:  # provider failure is unknown, never verified
        out.update(reason=f"capability_provider error: {exc}")
        return out
    if isinstance(raw, str):
        raw = {"raw": raw}
    if not isinstance(raw, dict):
        out.update(reason="capability_provider returned non-object")
        return out
    declarative = ("raw_capability" in raw or "kind" in raw or "endpoint" in raw)
    rc = raw.get("raw_capability") if isinstance(raw.get("raw_capability"), dict) else None
    declared_kind = (rc or {}).get("evidence_kind") or raw.get("evidence_kind")
    if declared_kind in EVIDENCE_KINDS:
        out["evidence_kind"] = declared_kind
    if declarative:
        if rc is None:
            out.update(reason="raw_capability evidence object missing")
        else:
            state = "unknown"
            reason = rc.get("reason") or raw.get("reason")
            verified = rc.get("verified") is True
            if not verified:
                state = ("unsupported" if rc.get("state") == "unsupported"
                         or raw.get("raw") == "unsupported" else "unknown")
                reason = reason or ("raw capability reported unsupported"
                                    if state == "unsupported"
                                    else "raw_capability.verified is not true")
            else:
                bad = _evidence_consistent(declared_kind, rc.get("evidence"))
                if bad:
                    reason = bad
                elif (spec_control_match is not None
                      and spec_control_match.get("matched") is False):
                    reason = f"spec_control_arm rejected: {spec_control_match.get('reason')}"
                else:
                    state = "verified"
                    reason = rc.get("reason")
            out.update(state=state, verified=(state == "verified"), reason=reason)
    else:
        state = None
        reason = raw.get("reason")
        for key in ("raw", "spec_off", "spec_off_state", "state", "raw_spec"):
            val = raw.get(key)
            if isinstance(val, dict):
                state = val.get("state") or val.get("status")
                reason = val.get("reason", reason)
            elif isinstance(val, str) and val.lower() in ("verified", "unsupported", "unknown"):
                state = val.lower()
            if state:
                break
        if state not in ("verified", "unsupported", "unknown"):
            state = "unknown"
            reason = reason or "capability state missing"
        if state == "verified" and raw.get("verified") is not True \
                and raw.get("spec_off_verified") is not True:
            state = "unknown"
            reason = "unverified capability claim (verified=true missing)"
        out.update(state=state, verified=(state == "verified"), reason=reason)
    state = out["state"]
    if category != "raw":
        out["spec_mode"] = "default"
    elif state == "verified":
        out["spec_mode"] = "spec_off_verified"
    elif state == "unsupported":
        out["spec_mode"] = "unsupported"
    else:
        out["spec_mode"] = "unknown"
    out["raw"] = raw
    return out


def _resolve_spec_control_arm(cfg: dict, profile_hash: str, corpus_hash: str | None) -> dict:
    """Validate a matched spec control arm (same profile/seed/corpus/config).

    The arm declaration may live in ``spec_control_arm`` as an object or in
    ``spec_control_arms[arm_id]``; a plain string arm id without a declaration
    is recorded as unmatched (never a verified comparison).
    """
    arm = cfg.get("spec_control_arm")
    if arm is None:
        return {"arm": None, "matched": None, "reason": "spec_control_arm not declared"}
    arm_id = arm.get("id") if isinstance(arm, dict) else str(arm)
    spec = arm if isinstance(arm, dict) else (cfg.get("spec_control_arms") or {}).get(arm_id)
    if not isinstance(spec, dict):
        return {"arm": arm_id, "matched": False,
                "reason": f"spec_control_arm {arm_id!r} has no matched arm declaration"}
    mismatches = []
    for key, actual in (("profile_hash", profile_hash),
                        ("seed", cfg.get("seed")),
                        ("corpus_hash", corpus_hash)):
        expected = spec.get(key)
        if expected is not None and expected != actual:
            mismatches.append(f"{key} mismatch")
    if spec.get("spec_off") is False:
        mismatches.append("arm does not toggle spec-off")
    return {"arm": arm_id, "matched": not mismatches,
            "reason": ("; ".join(mismatches) if mismatches else None),
            "declared": _json_safe(spec)}


def _telemetry_source(provider) -> object:
    """Describe the telemetry provider honestly (no invented sample data)."""
    if provider is None:
        return "not supplied"
    if hasattr(provider, "describe") and callable(provider.describe):
        try:
            desc = provider.describe()
            if isinstance(desc, (str, dict)):
                return desc
        except Exception as exc:
            return f"describe error: {exc}"
    if isinstance(provider, str):
        return provider
    return "provider"


def _telemetry_document(provider) -> dict | None:
    """Export collected samples/probes for the document (timestamp + source).

    Providers such as :class:`betterbench.server_kv.BasaltTelemetryProvider`
    expose ``export_document()``; a simple provider with a ``samples`` list is
    exported as a minimal series so the evidence is still present.
    """
    if provider is None:
        return None
    exporter = getattr(provider, "export_document", None)
    if callable(exporter):
        try:
            doc = exporter()
            if isinstance(doc, dict):
                return doc
        except Exception as exc:
            return {"schema": "server-kv-telemetry/1", "available": False,
                    "reason": f"telemetry export error: {exc}",
                    "samples": [], "probes": []}
    samples = getattr(provider, "samples", None)
    if isinstance(samples, list):
        return {
            "schema": "server-kv-telemetry/1",
            "available": bool(samples),
            "reason": None if samples else "no telemetry samples collected",
            "provider": _telemetry_source(provider),
            "samples": list(samples),
            "probes": [],
        }
    return None


def _observe_telemetry(provider, recorder: _Recorder, max_age_s: float = 5.0) -> dict:
    """Normalize one server telemetry sample; unknown for missing/stale/ambiguous."""
    if provider is None:
        return {"status": "unknown", "reason": "telemetry_provider missing",
                "value": None, "kv_used": None, "kv_capacity": None,
                "kv_free": None, "kv_free_derived": False,
                "kv_free_reason": "telemetry_provider missing",
                "kv_free_source": None,
                "source": None, "unit": None, "scope": None, "t_ns": None,
                "demand_hit_rate": None, "expert_resident_bytes": None}
    try:
        if hasattr(provider, "sample") and callable(provider.sample):
            if getattr(provider, "accepts_clock_id", False):
                tcid = (recorder.telemetry_clock_id()
                        if hasattr(recorder, "telemetry_clock_id")
                        else getattr(recorder, "clock_id", None))
                raw = provider.sample(recorder.abs_now_ns(), clock_id=tcid)
            else:
                raw = provider.sample(recorder.abs_now_ns())
        elif callable(provider):
            raw = provider(recorder.abs_now_ns())
        else:
            raw = provider
    except Exception as exc:
        reason = f"telemetry_provider error: {exc}"
        return {"status": "unknown", "reason": reason,
                "kv_used": None, "kv_capacity": None,
                "kv_free": None, "kv_free_derived": False,
                "kv_free_reason": reason, "kv_free_source": None,
                "source": None, "unit": None, "scope": None, "t_ns": None,
                "demand_hit_rate": None, "expert_resident_bytes": None}
    if not isinstance(raw, dict):
        reason = "telemetry sample is not an object"
        return {"status": "unknown", "reason": reason,
                "kv_used": None, "kv_capacity": None,
                "kv_free": None, "kv_free_derived": False,
                "kv_free_reason": reason, "kv_free_source": None,
                "source": None, "unit": None, "scope": None, "t_ns": None,
                "demand_hit_rate": None, "expert_resident_bytes": None}
    reason = raw.get("reason")
    if raw.get("available") is False or raw.get("stale") is True:
        reason = reason or ("stale telemetry" if raw.get("stale") else "telemetry unavailable")
    used = _num(raw.get("kv_used", raw.get("used",
                  raw.get("kv_used_tokens", raw.get("used_tokens",
                  raw.get("value"))))))
    cap = _num(raw.get("kv_capacity", raw.get("capacity",
                 raw.get("kv_capacity_tokens", raw.get("capacity_tokens")))))
    free = _num(raw.get("kv_free", raw.get("kv_free_tokens", raw.get("free"))))
    free_derived_raw = raw.get("kv_free_derived")
    free_derived = (free_derived_raw
                    if isinstance(free_derived_raw, bool) else False)
    free_reason = raw.get("kv_free_reason")
    free_source = raw.get("kv_free_source")
    source = raw.get("source")
    unit = raw.get("unit")
    scope = raw.get("scope")
    t_ns = raw.get("t_ns", raw.get("timestamp_ns"))
    if isinstance(t_ns, (int, float)) and not isinstance(t_ns, bool):
        t_ns = int(t_ns)
    else:
        t_ns = None
    expert_b = _num(raw.get("expert_resident_bytes", raw.get("expert_resident")))
    unavailable = raw.get("available") is False or raw.get("stale") is True
    if unavailable:
        fallback = ("stale telemetry sample" if raw.get("stale") is True
                    else "telemetry unavailable")
        return {"status": "unknown",
                "reason": reason or fallback,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or reason or fallback,
                "kv_free_source": free_source,
                "source": source, "unit": unit, "scope": scope,
                "t_ns": t_ns, "expert_resident_bytes": expert_b,
                "demand_hit_rate": None,
                "stale": bool(raw.get("stale") is True), "raw": raw}
    if used is None or cap is None or not source or not unit or not scope or t_ns is None:
        missing = [name for name, val in (("value", used), ("capacity", cap),
                   ("source", source), ("unit", unit), ("scope", scope),
                   ("t_ns", t_ns)) if val is None or val == ""]
        why = reason or ("missing telemetry fields: " + ", ".join(missing))
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    if cap <= 0:
        why = reason or "non-positive capacity"
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    # unit/scope mismatch against declared expectation, if supplied
    exp_unit = raw.get("expected_unit")
    exp_scope = raw.get("expected_scope")
    if (exp_unit is not None and exp_unit != unit) or (
            exp_scope is not None and exp_scope != scope):
        why = reason or "unit/scope mismatch"
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    now_ns = recorder.abs_now_ns()
    if abs(now_ns - t_ns) > max_age_s * 1e9:
        why = reason or "stale telemetry sample"
        return {"status": "unknown", "reason": why,
                "value": used, "kv_used": used, "kv_capacity": cap,
                "kv_free": free, "kv_free_derived": free_derived,
                "kv_free_reason": free_reason or why,
                "kv_free_source": free_source,
                "source": source,
                "unit": unit, "scope": scope, "t_ns": t_ns,
                "expert_resident_bytes": expert_b, "demand_hit_rate": None,
                "raw": raw}
    ratio = used / cap  # preserve >1 anomalies, never clamp
    return {"status": "anomaly" if ratio > 1 else "ok",
            "reason": reason, "value": used, "kv_used": used,
            "kv_capacity": cap,
            "kv_free": free, "kv_free_derived": free_derived,
            "kv_free_reason": free_reason, "kv_free_source": free_source,
            "source": source, "unit": unit,
            "scope": scope, "t_ns": t_ns, "ratio": ratio,
            "expert_resident_bytes": expert_b,
            "demand_hit_rate": None, "raw": raw}


def _refusal_signal(raw) -> str | None:
    """Explicit server-side refusal/OOM counters, never inferred from VRAM."""
    if not isinstance(raw, dict):
        return None
    signal = raw.get("refusal_signal")
    if isinstance(signal, str) and signal.strip():
        return signal
    text = " ".join(str(raw.get(k, "")) for k in
                    ("basalt_kv_refused_total", "refusal_reason", "reason"))
    if "basalt_kv_refused_total" in text or "out of memory" in text.lower():
        return "oom" if "oom" in text.lower() else "admission_refusal"
    return None


def _demand_telemetry_fields(raw, *, status: str, reason: str | None) -> dict:
    """Propagate server expert demand hit rate; null + reason when absent/stale."""
    raw = raw if isinstance(raw, dict) else {}
    dem_reason = raw.get("expert_demand_reason")
    if not isinstance(dem_reason, str) or not dem_reason.strip():
        dem_reason = None
    counts = {}
    if status not in ("ok", "anomaly"):
        counts = {"expert_demand_n_known": 0,
                  "expert_demand_n_unknown": 0,
                  "expert_demand_n_eligible": 0}
    else:
        for key in ("expert_demand_n_known", "expert_demand_n_unknown",
                    "expert_demand_n_eligible"):
            counts[key] = growing._valid_int(raw.get(key))
    rate = _num(raw.get("expert_demand_hit_rate"))
    if rate is None:
        rate = _num(raw.get("demand_hit_rate"))
    if status not in ("ok", "anomaly") or rate is None:
        return {
            "demand_hit_rate": None,
            "expert_demand_hit_rate": None,
            "demand_hit_rate_reason": (
                reason or dem_reason or "expert_demand_hit_rate not supplied"),
            "expert_demand_reason": reason or dem_reason,
            **counts,
        }
    return {
        "demand_hit_rate": rate,
        "expert_demand_hit_rate": rate,
        "demand_hit_rate_reason": dem_reason,
        "expert_demand_reason": dem_reason,
        **counts,
    }


def _prefix_cache_telemetry_fields(raw, *, status: str,
                                   reason: str | None) -> dict:
    """Propagate server prefix-cache counters/rate; null + reason when absent."""
    raw = raw if isinstance(raw, dict) else {}
    queries = _num(raw.get("prefix_cache_queries_total"))
    if queries is None:
        queries = _num(raw.get("prefix_cache_queries"))
    hits = _num(raw.get("prefix_cache_hits_total"))
    if hits is None:
        hits = _num(raw.get("prefix_cache_hits"))
    rate = _num(raw.get("prefix_cache_hit_rate"))
    basis = raw.get("prefix_cache_hit_rate_basis")
    if not isinstance(basis, str) or not basis.strip():
        basis = None
    raw_reason = raw.get("prefix_cache_hit_rate_reason")
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raw_reason = None
    out_reason = None
    if status not in ("ok", "anomaly"):
        queries = hits = rate = None
        basis = None
        out_reason = (reason or raw_reason
                      or f"telemetry status {status!r}; prefix-cache telemetry unknown")
    elif rate is None:
        if queries is not None and hits is not None and queries > 0:
            if 0 <= hits <= queries:
                rate = hits / queries
                basis = "derived:cumulative_hits_over_queries"
            else:
                out_reason = ("prefix-cache hits exceed queries (anomaly not clamped)"
                              if hits > queries else "negative prefix-cache counter")
        else:
            out_reason = raw_reason or "prefix_cache counters/rate not supplied"
    if rate is not None:
        out_reason = raw_reason
    return {
        "prefix_cache_queries_total": queries,
        "prefix_cache_hits_total": hits,
        "prefix_cache_hit_rate": rate,
        "prefix_cache_hit_rate_basis": basis if rate is not None else None,
        "prefix_cache_hit_rate_reason": out_reason,
    }


def _prefix_cache_fields(tele: dict | None) -> dict:
    """Extract a pre/post prefix-cache view from one telemetry sample."""
    tele = tele if isinstance(tele, dict) else {}
    rate = _num(tele.get("prefix_cache_hit_rate"))
    queries = _num(tele.get("prefix_cache_queries_total"))
    hits = _num(tele.get("prefix_cache_hits_total"))
    basis = tele.get("prefix_cache_hit_rate_basis")
    reason = tele.get("prefix_cache_hit_rate_reason")
    if rate is None and queries is not None and hits is not None and queries > 0:
        if 0 <= hits <= queries:
            rate = hits / queries
            basis = basis or "derived:cumulative_hits_over_queries"
            reason = None
        else:
            reason = "prefix-cache counters invalid (hits>queries or negative)"
    if rate is None and not reason:
        reason = "prefix_cache counters/rate not supplied"
    return {
        "hit_rate": rate,
        "queries_total": queries,
        "hits_total": hits,
        "basis": basis,
        "reason": reason if rate is None else None,
        "source": tele.get("source"),
        "t_ns": tele.get("t_ns"),
        "clock_id": tele.get("clock_id"),
    }


def _prefix_fields_null(reason: str) -> dict:
    return {
        "prefix_cache_hit_rate_pre": None,
        "prefix_cache_hit_rate_pre_reason": reason,
        "prefix_cache_hit_rate_post": None,
        "prefix_cache_hit_rate_post_reason": reason,
        "prefix_cache_hit_rate_drop": None,
        "prefix_cache_hit_rate_drop_reason": reason,
        "prefix_cache_hit_rate_basis": None,
        "prefix_cache_hit_rate_drop_basis": None,
        "prefix_cache_counter_delta": None,
        "prefix_cache_counter_delta_reason": reason,
        "prefix_cache_counters_pre": None,
        "prefix_cache_counters_post": None,
        "prefix_cache_pre_source": None,
        "prefix_cache_post_source": None,
        "prefix_cache_pre_basis": None,
        "prefix_cache_post_basis": None,
    }


def _prefix_counter_delta(pre: dict, post: dict) -> tuple[dict | None, float | None,
                                                          str | None]:
    """Hit rate from the counter delta between two samples (not lifetime ratio)."""
    pre_q = _num(pre.get("queries_total"))
    pre_h = _num(pre.get("hits_total"))
    post_q = _num(post.get("queries_total"))
    post_h = _num(post.get("hits_total"))
    if pre_q is None or pre_h is None or post_q is None or post_h is None:
        return None, None, "prefix-cache counters unavailable for counter_delta"
    dq = post_q - pre_q
    dh = post_h - pre_h
    if dq < 0 or dh < 0:
        return ({"queries_delta": dq, "hits_delta": dh, "hit_rate": None,
                 "window": "pre_to_post", "reason": "counter reset/wrap (delta<0)"},
                None, "prefix-cache counter reset/wrap (delta<0)")
    if dq == 0:
        return ({"queries_delta": dq, "hits_delta": dh, "hit_rate": None,
                 "window": "pre_to_post", "reason": "zero query delta"},
                None, "zero prefix-cache query delta between pre and post samples")
    if dh > dq:
        return ({"queries_delta": dq, "hits_delta": dh, "hit_rate": None,
                 "window": "pre_to_post",
                 "reason": "hits delta exceeds queries delta"},
                None, "invalid prefix-cache counter delta (hits>queries)")
    rate = dh / dq
    return ({"queries_delta": dq, "hits_delta": dh, "hit_rate": rate,
             "window": ("pre-compaction sample to first post-compaction turn "
                        "sample (spans compaction request only; excludes the "
                        "post-compaction turn request)"),
             "basis": "counter_delta"},
            rate, None)


def _prefix_interval_rate(sample: dict, *, previous: dict | None = None) -> tuple[float | None,
                                                                                  str | None,
                                                                                  str | None]:
    """Rate from a sample: reported gauge, or counter delta from previous sample."""
    rate = _num(sample.get("hit_rate"))
    basis = sample.get("basis")
    derived_cum = (isinstance(basis, str)
                   and basis.startswith("derived:cumulative"))
    if rate is not None and not derived_cum:
        return rate, (basis or "reported_rate"), None
    if isinstance(previous, dict):
        _delta, delta_rate, delta_reason = _prefix_counter_delta(previous, sample)
        if delta_rate is not None:
            return delta_rate, "counter_delta_pre", None
        if derived_cum and rate is not None:
            return None, None, delta_reason
    if rate is not None and derived_cum:
        return None, None, ("cumulative counter ratio is not a pre/post interval "
                            "rate; counter delta baseline unavailable")
    return None, None, (sample.get("reason")
                        or "prefix-cache rate not supplied")


def _finalize_compaction_prefix(entry: dict, *,
                                post_prefix: dict | None = None,
                                post_reason: str | None = None) -> None:
    """Finalize additive pre/post/drop prefix-cache fields on a compaction.

    Disruption uses the counter delta between the pre-compaction sample and
    the first post-compaction turn sample (basis ``counter_delta``), or an
    explicitly reported gauge rate delta.  Cumulative lifetime ratios are
    never presented as pre/post disruption.
    """
    pre = entry.pop("_prefix_cache_pre", None)
    pre = pre if isinstance(pre, dict) else {}
    post = entry.pop("_prefix_cache_post", None)
    entry.pop("_prefix_cache_post_window", None)
    if not isinstance(post, dict):
        post = post_prefix if isinstance(post_prefix, dict) else {}
    previous = pre.get("previous_sample")
    previous = previous if isinstance(previous, dict) else None
    pre_rate, pre_basis, pre_reason = _prefix_interval_rate(
        pre, previous=previous)
    if pre.get("hit_rate") is None and not pre.get("reason") and not pre:
        pre_reason = "no pre-compaction telemetry sample"
    delta_obj, delta_rate, delta_reason = _prefix_counter_delta(pre, post)
    pre_has_counters = (_num(pre.get("queries_total")) is not None
                        and _num(pre.get("hits_total")) is not None)
    post_has_counters = (_num(post.get("queries_total")) is not None
                         and _num(post.get("hits_total")) is not None)
    post_rate = None
    post_basis = None
    post_reason_eff = None
    if pre_has_counters and post_has_counters:
        # Both samples have counters: require a valid monotonic counter delta;
        # cumulative lifetime ratios are never used as disruption.
        if delta_rate is not None:
            post_rate, post_basis, post_reason_eff = (
                delta_rate, "counter_delta", None)
        else:
            post_rate, post_basis, post_reason_eff = None, None, delta_reason
    else:
        post_rate, post_basis, post_reason_eff = _prefix_interval_rate(
            post, previous=None)
        if post_rate is not None:
            post_basis = post_basis or "reported_rate"
        elif not post_reason_eff:
            post_reason_eff = post.get("reason") or (
                post_reason or "no post-compaction telemetry sample")
    if post_rate is None and not post_reason_eff:
        post_reason_eff = post_reason or "no post-compaction telemetry sample"
    drop = None
    drop_basis = None
    drop_reason = None
    if pre_rate is None:
        drop_reason = "pre interval prefix-cache hit rate missing"
        if pre_reason and pre_reason not in drop_reason:
            drop_reason += f" ({pre_reason})"
    elif post_rate is None:
        drop_reason = "post interval prefix-cache hit rate missing"
        if post_reason_eff and post_reason_eff not in drop_reason:
            drop_reason += f" ({post_reason_eff})"
    else:
        drop = pre_rate - post_rate
        drop_basis = ("counter_delta"
                      if post_basis == "counter_delta"
                      else "reported_rate_delta")
    entry.update({
        "prefix_cache_hit_rate_pre": pre_rate,
        "prefix_cache_hit_rate_pre_reason": (None if pre_rate is not None
                                             else (pre_reason or "no pre-compaction telemetry sample")),
        "prefix_cache_hit_rate_post": post_rate,
        "prefix_cache_hit_rate_post_reason": (None if post_rate is not None
                                              else post_reason_eff),
        "prefix_cache_hit_rate_drop": drop,
        "prefix_cache_hit_rate_drop_reason": drop_reason,
        "prefix_cache_hit_rate_basis": drop_basis,
        "prefix_cache_hit_rate_drop_basis": drop_basis,
        "prefix_cache_counter_delta": delta_obj,
        "prefix_cache_counter_delta_reason": (
            delta_reason if delta_obj is None or delta_obj.get("hit_rate") is None
            else None),
        "prefix_cache_counters_pre": ({
            "queries_total": pre.get("queries_total"),
            "hits_total": pre.get("hits_total")}
            if pre.get("queries_total") is not None
            or pre.get("hits_total") is not None else None),
        "prefix_cache_counters_post": ({
            "queries_total": post.get("queries_total"),
            "hits_total": post.get("hits_total")}
            if post.get("queries_total") is not None
            or post.get("hits_total") is not None else None),
        "prefix_cache_pre_source": pre.get("source"),
        "prefix_cache_post_source": post.get("source"),
        "prefix_cache_pre_basis": pre_basis,
        "prefix_cache_post_basis": post_basis,
    })


def _interval_union_length(intervals: list[tuple[float, float]]) -> float:
    cleaned = sorted((float(a), float(b)) for a, b in intervals
                     if math.isfinite(float(a)) and math.isfinite(float(b))
                     and float(b) > float(a))
    total = 0.0
    cur_a = cur_b = None
    for a, b in cleaned:
        if cur_a is None:
            cur_a, cur_b = a, b
        elif a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    if cur_a is not None:
        total += cur_b - cur_a
    return total


def _finalize_run_compactions(sessions: list[dict]) -> None:
    """Finalize prefix-cache fields and compaction critical-path share.

    Critical-path share uses the union of compaction measurement intervals
    ``[start_monotonic_ms, end_monotonic_ms]`` over the session measured wall
    span (max end - min start), never summed overlapping durations.
    """
    for session in sessions or []:
        if not isinstance(session, dict):
            continue
        compactions = session.get("compactions") or []
        measurements = session.get("measurements") or []
        all_intervals: list[tuple[float, float]] = []
        comp_intervals: list[tuple[float, float]] = []
        non_compaction_intervals = 0
        for m in measurements:
            if not isinstance(m, dict):
                continue
            start = _num(m.get("start_monotonic_ms"))
            end = _num(m.get("end_monotonic_ms"))
            if start is None or end is None or end <= start:
                continue
            all_intervals.append((start, end))
            if m.get("kind") == "compaction":
                comp_intervals.append((start, end))
            else:
                non_compaction_intervals += 1
        span_ms = (max(b for _, b in all_intervals)
                   - min(a for a, _ in all_intervals)
                   if all_intervals else None)
        union_comp_ms = _interval_union_length(comp_intervals)
        if (span_ms is not None and span_ms > 0 and union_comp_ms > 0
                and non_compaction_intervals > 0):
            share = union_comp_ms / span_ms
            share_reason = None
        elif not all_intervals:
            share, share_reason = None, (
                "measurement start_monotonic_ms/end_monotonic_ms intervals "
                "not recorded; critical-path share unavailable")
        elif union_comp_ms <= 0:
            share, share_reason = None, (
                "no compaction interval start_monotonic_ms/end_monotonic_ms "
                "measured")
        elif non_compaction_intervals == 0:
            share, share_reason = None, (
                "only compaction measurement intervals recorded; measured "
                "span fallback would be circular (needs non-compaction intervals)")
        else:
            share, share_reason = None, "session measured span is zero"
        for entry in compactions:
            if not isinstance(entry, dict):
                continue
            has_pre = "prefix_cache_hit_rate_pre" in entry
            if not has_pre or "_prefix_cache_pre" in entry or "_prefix_cache_post" in entry:
                _finalize_compaction_prefix(
                    entry,
                    post_reason="no post-compaction turn measured")
            entry.setdefault("compaction_wall_ms",
                             _num(entry.get("compaction_wall_ms")))
            entry["compaction_critical_path_share"] = share
            entry["compaction_critical_path_share_reason"] = share_reason
            entry["compaction_critical_path_share_basis"] = (
                "union(compaction intervals [start_monotonic_ms,"
                "end_monotonic_ms]) / session measured wall span "
                "(max end - min start); never sums overlapping durations")


_TELEMETRY_ADDITIVE_FIELDS = (
    "engine", "engine_metric_map", "requests_running", "requests_queued",
    "requests_swapped", "kv_cache_usage_ratio",
    "prefix_cache_queries_total", "prefix_cache_hits_total",
    "prefix_cache_hit_rate", "prefix_cache_hit_rate_basis",
    "prefix_cache_hit_rate_reason",
    "kv_block_evictions_total", "kv_block_reuses_total",
    "kv_block_lifetime_mean_s", "kv_block_idle_mean_s",
    "kv_block_reuse_gap_mean_s",
    "gpu_framebuffer_used_bytes", "gpu_framebuffer_free_bytes",
    "gpu_framebuffer_reserved_bytes", "gpu_power_w",
    "gpu_energy_mj_total", "gpu_util_pct", "gpu_temp_c",
)
_TELEMETRY_DICT_FIELDS = (
    "field_sources", "metric_types", "field_aggregation", "field_reasons",
)


_observe_telemetry_base = _observe_telemetry


def _observe_telemetry(provider, recorder: _Recorder, max_age_s: float = 5.0) -> dict:
    """Normalize one telemetry sample, attaching explicit refusal signals.

    Propagates all additive normalized provider fields verbatim (null when the
    provider did not emit them; reasons in ``missing``/``field_reasons``).
    """
    out = _observe_telemetry_base(provider, recorder, max_age_s=max_age_s)
    raw = out.get("raw") if isinstance(out.get("raw"), dict) else {}
    stale_or_unavailable = (
        raw.get("stale") is True or raw.get("available") is False
        or out.get("status") not in ("ok", "anomaly"))
    if stale_or_unavailable:
        # A stale/unavailable sample must never expose fresh-looking additive
        # values; null them and record the base reason for every field.
        why = (out.get("reason") or raw.get("reason")
               or "stale or unavailable telemetry sample")
        for key in _TELEMETRY_ADDITIVE_FIELDS:
            out[key] = None
        for key in _TELEMETRY_DICT_FIELDS:
            out[key] = {}
        out["gpu_count"] = None
        out["missing"] = [
            {"field": key, "reason": why}
            for key in _TELEMETRY_ADDITIVE_FIELDS + ("gpu_count",)]
        out["engine_state"] = None
        out["replica_marker"] = None
        out["capacity_trust"] = None
    else:
        # Propagate additive normalized provider fields (never invent values).
        for key in _TELEMETRY_ADDITIVE_FIELDS:
            out[key] = raw.get(key)
        for key in _TELEMETRY_DICT_FIELDS:
            val = raw.get(key)
            out[key] = dict(val) if isinstance(val, dict) else {}
        out["gpu_count"] = raw.get("gpu_count")
        out["missing"] = ([dict(m) for m in raw["missing"]
                           if isinstance(m, dict)]
                          if isinstance(raw.get("missing"), list) else [])
        missing_fields = {str(m.get("field")) for m in out["missing"]
                          if isinstance(m, dict)}
        raw_reasons = raw.get("field_reasons") if isinstance(
            raw.get("field_reasons"), dict) else {}
        for key in _TELEMETRY_ADDITIVE_FIELDS + ("gpu_count",):
            if out.get(key) is None and key not in missing_fields:
                out["missing"].append({
                    "field": key,
                    "reason": raw_reasons.get(key)
                    or "not supplied by telemetry provider"})
                missing_fields.add(key)
        out["engine_state"] = raw.get("engine_state")
        out["replica_marker"] = raw.get("replica_marker")
        out["capacity_trust"] = raw.get("capacity_trust")
    out["status"] = out.get("status", raw.get("status"))
    out["available"] = (raw.get("available")
                        if isinstance(raw.get("available"), bool)
                        else out.get("status") in ("ok", "anomaly"))
    out["validity"] = raw.get("validity", out.get("status"))
    out["refusal_signal"] = _refusal_signal(raw)
    out.update(_demand_telemetry_fields(
        raw, status=out.get("status"), reason=out.get("reason")))
    out.update(_prefix_cache_telemetry_fields(
        raw, status=out.get("status"), reason=out.get("reason")))
    return out


def _plan_for_agent(cfg: dict, agent_index: int) -> list[dict]:
    """Deterministic per-agent block plan (independent of asyncio scheduling)."""
    seed = cfg["seed"]
    rng = random.Random(f"{seed}:A{agent_index}")
    specs = cfg.get("block_specs") or [
        {"id": b, "category": b, "turns_per_block": None,
         "fixture": None, "weight": None, "mode": None} for b in cfg["blocks"]]
    weights = cfg.get("weights")
    cycles = cfg["max_cycles_per_agent"]
    planned_blocks = max(1, cycles * len(specs) + 1)
    plan = []
    for i in range(planned_blocks):
        if isinstance(weights, dict) and weights:
            cats = [b["category"] for b in specs
                    if _num(weights.get(b["category"]), 0) and weights.get(b["category"]) > 0]
            wts = [float(weights[b]) for b in cats]
            category = rng.choices(cats, weights=wts, k=1)[0] if cats else specs[i % len(specs)]["category"]
        else:
            category = specs[i % len(specs)]["category"]
        spec = next(s for s in specs if s["category"] == category)
        plan.append({"index": i, "cycle": i // len(specs) + 1,
                     "block": i + 1, "category": category,
                     "block_id": spec["id"],
                     "fixture": spec.get("fixture"),
                     "mode": spec.get("mode"),
                     "turns_per_block": spec.get("turns_per_block") or cfg["turns_per_block"]})
    return plan


def _valid_gaps(value) -> list[float] | None:
    """Copy measured gap arrays unchanged; None when not supplied."""
    if not isinstance(value, (list, tuple)):
        return None
    out = []
    for x in value:
        num = growing._valid_num(x)
        if num is None:
            return None
        out.append(num)
    return out


def _valid_bool(value) -> bool | None:
    return value if isinstance(value, bool) else None


def _valid_measurement(agent_id: str, session_id: str, ordinal: int, *,
                       generation: int, cycle: int, block: int, turn: int,
                       category: str, stage: str, kind: str, spec_mode: str,
                       target_tokens: int, prev_prompt_tokens: int | None,
                       result, start_ms: float, end_ms: float,
                       active_start: int, peak_active: int,
                       telemetry: dict, output_tokens: int,
                       engine_instance_id: str, engine_state: str,
                       storage_state: str, prefix_state: str,
                       extra_missing: list[str] | None = None,
                       block_id: str | None = None,
                       block_turn: int = 1, block_turns: int = 1,
                       delta_reason: str | None = None,
                       quality: dict | None = None,
                       excluded_from_aggregates: bool = False,
                       spec_control_arm: str | None = None,
                       declared_task_key: str | None = None) -> dict:
    timings = _get(result, "timings")
    timings = dict(timings) if isinstance(timings, dict) else None
    cache_n, prompt_n, prefill_rate = growing._timings_evidence(timings)
    prompt_tokens = growing._valid_int(_get(result, "prompt_tokens"))
    completion_tokens = growing._valid_int(_get(result, "completion_tokens"))
    ttft_ms = growing._valid_num(_get(result, "ttft_ms"))
    wall_ms = growing._valid_num(_get(result, "wall_ms"))
    finish_reason = _get(result, "finish_reason")
    if not isinstance(finish_reason, str) or not finish_reason.strip():
        finish_reason = None
    # delta_context_tokens is null with reason unless both prompt counts are
    # known in the same generation; never fabricated as 0 or raw prompt_tokens.
    delta = None
    if prompt_tokens is None:
        delta_reason = delta_reason or "prompt_tokens not measured"
    elif prev_prompt_tokens is None:
        delta_reason = delta_reason or "previous_prompt_tokens not measured"
    else:
        delta = max(0, prompt_tokens - prev_prompt_tokens)
        delta_reason = None
    # G5: copy client.RunResult latency/chunk/status evidence verbatim.
    ttfa_ms = growing._valid_num(_get(result, "ttfa_ms"))
    update_gaps_ms = _valid_gaps(_get(result, "update_gaps_ms"))
    raw_delivery_gaps_ms = _valid_gaps(_get(result, "raw_delivery_gaps_ms"))
    chunking = _get(result, "chunking")
    chunking = chunking if isinstance(chunking, str) and chunking.strip() else None
    tokens_per_update = growing._valid_num(_get(result, "tokens_per_update"))
    n_chunks = growing._valid_int(_get(result, "n_chunks"))
    decode_wall_ms = growing._valid_num(_get(result, "decode_wall_ms"))
    reasoning_tokens = growing._valid_int(_get(result, "reasoning_tokens"))
    answer_tokens = growing._valid_int(_get(result, "answer_tokens"))
    reasoning_source = _get(result, "reasoning_source")
    reasoning_source = (reasoning_source if isinstance(reasoning_source, str)
                        and reasoning_source.strip() else None)
    terminal_status = _get(result, "terminal_status")
    terminal_status = (terminal_status if isinstance(terminal_status, str)
                       and terminal_status.strip() else None)
    completed = _valid_bool(_get(result, "completed"))
    partial = _valid_bool(_get(result, "partial"))
    missing: list[str] = []
    def need(name, val):
        if val is None:
            missing.append(name)
        return val
    need("prompt_tokens", prompt_tokens)
    need("delta_context_tokens", delta)
    need("cache_n", cache_n)
    need("prompt_n", prompt_n)
    missing.append("max_tokens") if output_tokens is None else None
    need("completion_tokens", completion_tokens)
    need("finish_reason", finish_reason)
    need("ttft_ms", ttft_ms)
    need("wall_ms", wall_ms)
    need("timings", timings)
    if timings is None and "cache_n" not in missing:
        missing.append("cache_n")
    if timings is None and "prompt_n" not in missing:
        missing.append("prompt_n")
    for name, val in (("ttfa_ms", ttfa_ms),
                      ("update_gaps_ms", update_gaps_ms),
                      ("raw_delivery_gaps_ms", raw_delivery_gaps_ms),
                      ("chunking", chunking),
                      ("tokens_per_update", tokens_per_update),
                      ("n_chunks", n_chunks),
                      ("decode_wall_ms", decode_wall_ms),
                      ("reasoning_tokens", reasoning_tokens),
                      ("answer_tokens", answer_tokens),
                      ("reasoning_source", reasoning_source),
                      ("terminal_status", terminal_status),
                      ("completed", completed),
                      ("partial", partial)):
        need(name, val)
    if extra_missing:
        for x in extra_missing:
            if x not in missing:
                missing.append(x)
    missing = sorted(set(missing))
    status = "ok" if _get(result, "ok") else "error"
    # A turn with result.ok=True but empty assistant text must not stay a
    # silent "ok": mark it unknown + empty_response instead of guessing.
    raw_text = _get(result, "text")
    empty_response = bool(_get(result, "ok")) and not (
        isinstance(raw_text, str) and raw_text.strip())
    empty_response_reason = (
        "result.ok=true but assistant text is empty; marked unknown "
        "(no placeholder text)" if empty_response else None)
    if empty_response:
        status = "unknown"
    turn_kind = "productive" if kind == "productive" else "compaction"
    m = {
        "session_id": session_id,
        "agent_id": agent_id,
        "replicate": ordinal,
        "category": category,
        "stage": stage,
        "kind": kind,
        "turn_kind": turn_kind,
        "turn": turn,
        "cycle": cycle,
        "block": block,
        "block_id": block_id or category,
        "block_turn": int(block_turn),
        "block_turns": int(block_turns),
        "generation": generation,
        "spec_mode": spec_mode,
        "spec_control_arm": spec_control_arm,
        "excluded_from_aggregates": bool(excluded_from_aggregates),
        "target_context_tokens": max(1, int(target_tokens)),
        "peer_group": "solo",
        "client_count": max(1, int(active_start or 1)),
        "prompt_tokens": prompt_tokens,
        "previous_prompt_tokens": prev_prompt_tokens,
        "delta_context_tokens": delta,
        "delta_context_tokens_reason": delta_reason,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "max_tokens": output_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "ttft_ms": ttft_ms,
        "ttfa_ms": ttfa_ms,
        "update_gaps_ms": update_gaps_ms,
        "raw_delivery_gaps_ms": raw_delivery_gaps_ms,
        "chunking": chunking,
        "tokens_per_update": tokens_per_update,
        "n_chunks": n_chunks,
        "decode_wall_ms": decode_wall_ms,
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
        "reasoning_source": reasoning_source,
        "terminal_status": terminal_status,
        "completed": completed,
        "partial": partial,
        "wall_ms": wall_ms,
        "timings": timings,
        "start_monotonic_ms": start_ms,
        "end_monotonic_ms": max(start_ms, end_ms),
        "engine_instance_id": engine_instance_id or "unknown",
        "engine_state": engine_state if engine_state in ("first_after_load", "process_warm", "unknown") else "unknown",
        "prefix_state": prefix_state if prefix_state in ("cold", "incremental", "not_reused", "unknown") else "unknown",
        "storage_state": storage_state if storage_state in ("verified_warm", "unverified", "unknown") else "unknown",
        "status": status,
        "empty_response": empty_response,
        "empty_response_reason": empty_response_reason,
        "missing": missing,
        "active_decode_at_start": active_start,
        "peak_active_decode": peak_active,
        "telemetry": telemetry,
        "prompt_id": _get(result, "prompt_id"),
        "declared_task_key": declared_task_key,
    }
    m["useful_turn"] = bool(quality and quality.get("useful_turn") is True)
    if quality:
        m.update(quality)
    # Only list known present fields in missing; helper above handles nullables.
    m["missing"] = [x for x in missing if x in m and m[x] is None]
    return m


async def run_trajectory(endpoint: str, model: str, *,
                         profile=None, **kwargs) -> dict:
    """Run the event-driven General/Standard trajectory (B3).

    Accepts profile (dict/path/label) plus explicit keyword overrides.  Calls
    the same ``growing.stream_chat`` global and emits ``smart-run/1`` with
    root ``events[]`` and ``measurements[]`` echoes.
    """
    trajectory_cfg = kwargs.pop("trajectory", None)
    if isinstance(trajectory_cfg, dict):
        merged = dict(trajectory_cfg)
        merged.update(kwargs)
        kwargs = merged
    cfg = resolve_trajectory_config(profile, kwargs)
    endpoint = endpoint
    model = model
    profile_label = cfg.get("profile") or (
        profile if isinstance(profile, str) else "general-standard")
    output_tokens = _positive_int(cfg.get("output_tokens"), 256) or 256
    temperature = float(cfg.get("temperature", 0.0))
    top_p = float(cfg.get("top_p", 0.95))
    top_k = cfg.get("top_k", 20)
    timeout = float(cfg.get("timeout", 600.0))
    api_key = cfg.get("api_key")
    extra_body = cfg.get("extra_body") if isinstance(cfg.get("extra_body"), dict) else None
    seed = int(cfg.get("seed", 0) or 0)
    clock = cfg.get("clock") if callable(cfg.get("clock")) else None
    recorder = _Recorder(clock)
    system_sampler = cfg.get("system_sampler")
    if system_sampler is not None and hasattr(system_sampler, "start"):
        try:
            system_sampler.set_phase("trajectory")
            if getattr(system_sampler, "_thread", None) is None and not getattr(
                    system_sampler, "_snaps", []):
                system_sampler.start()
        except Exception:
            pass  # sampler must never break a measurement run

    def _system_document() -> dict:
        """Honest client-machine sampler summary; never labelled as server."""
        if system_sampler is None:
            return {"enabled": False, "samples": 0, "fields": {},
                    "per_phase": {}, "gpus": {}, "missing": {},
                    "scope": "client_machine",
                    "missing_reasons": {"system": "SystemSampler not supplied"}}
        try:
            summary = dict(system_sampler.summary())
        except Exception as exc:
            summary = {"enabled": False, "samples": 0, "fields": {},
                       "per_phase": {}, "gpus": {}, "missing": {},
                       "scope": "client_machine"}
            summary["missing_reasons"] = {"system": f"SystemSampler error: {exc}"}
            return summary
        summary.setdefault("scope", "client_machine")
        reasons = {}
        for field, val in (summary.get("fields") or {}).items():
            if isinstance(val, dict) and val.get("value") is None and val.get("reason"):
                reasons[field] = val["reason"]
        for key, val in (summary.get("missing") or {}).items():
            reasons.setdefault(key, str(val))
        if not getattr(system_sampler, "enabled", True):
            reasons["system"] = "system sampling disabled (--no-system-sampling)"
        summary["missing_reasons"] = reasons
        return summary

    capability_provider = cfg.get("capability_provider")
    telemetry_provider = cfg.get("telemetry_provider")
    cancel_event = cfg.get("cancel_event")
    if isinstance(cancel_event, dict):
        pass
    if cancel_event is None:
        cancel_event = asyncio.Event()
    cancellation_flag = cfg.get("cancel_flag") if callable(cfg.get("cancel_flag")) else None
    model_window = _positive_int(cfg.get("model_window_tokens"),
                                 _positive_int(cfg.get("model_max_context"), None))
    H = cfg["hard_limit_tokens"]
    if model_window is not None:
        H = min(H, model_window)
    R = cfg["reserve_output_tokens"]
    S = cfg["reserve_summary_tokens"]
    requested_trigger = cfg["requested_trigger_tokens"]
    effective_trigger = min(requested_trigger, H - max(R, S))
    compact_to_requested = cfg.get("compact_to_tokens_requested",
                                   cfg["compact_to_tokens"])
    compact_to = cfg["compact_to_tokens"]
    if compact_to >= effective_trigger:
        compact_to = max(1, effective_trigger - 1)
    block_inc = cfg["block_increment_tokens"]
    initial_ctx = cfg["initial_context_tokens"]
    cx = cfg["cx"]
    qcfg = cfg["quality_probes"]
    corpus_dir = _resolve_corpus_dir(cfg.get("corpus_dir"))
    corpus = _load_declared_corpus(corpus_dir, set(cfg["blocks"])) if corpus_dir else {}
    corpus_hash = cfg.get("corpus_hash") or _corpus_hash(corpus)
    arm_match = _resolve_spec_control_arm(cfg, cfg["profile_hash"], corpus_hash)
    spec_control_arm = arm_match["arm"] if arm_match["matched"] is not False else None
    admission_policy = cfg["admission_policy"]
    hold_policy = cfg["hold_policy"]

    preflight_issues: list[str] = []
    if H <= max(R, S):
        preflight_issues.append(f"H={H} <= max(R,S)={max(R,S)}")
    if effective_trigger <= compact_to or compact_to <= 0:
        preflight_issues.append(
            f"compact_to={compact_to} must be < effective_trigger={effective_trigger}")
    if initial_ctx >= H:
        preflight_issues.append(f"initial context {initial_ctx} >= H={H}")
    if cancel_event is not None and hasattr(cancel_event, "is_set") and cancel_event.is_set():
        preflight_issues.append("cancelled before start")
    mr = _positive_int(cfg.get("max_running"), None) if not isinstance(
        cfg.get("max_running"), bool) else None
    if mr is None:
        preflight_issues.append(
            "config gate: max_running not supplied/None; refusing to measure")
    elif mr < cx:
        preflight_issues.append(
            f"config gate: max_running={mr} < CX={cx}; refusing to measure")

    cap_full = _capability(capability_provider, "raw",
                           spec_control_arm=spec_control_arm,
                           spec_control_match=arm_match)
    cap = {k: cap_full[k] for k in ("state", "reason", "verified",
                                    "evidence_kind", "spec_mode",
                                    "spec_control_arm")}
    cap["spec_control_arm_match"] = arm_match
    doc = new_document()
    doc["events"] = []
    doc["measurements"] = []
    doc["status"] = "complete"
    doc["partial_reason"] = None
    doc["run"] = {
        "rc_fill": None,
        "profile": profile_label,
        "growing_source_version": growing.GROWING_SOURCE_VERSION,
        "trajectory_source_version": TRAJECTORY_SOURCE_VERSION,
        "schema_version": "smart-run/1",
        "mode": "trajectory",
        "category_templates": growing.category_templates_descriptor(),
        "stages": [{"stage": str(initial_ctx + block_inc),
                    "target_context_tokens": initial_ctx + block_inc}],
        "categories": list(cfg["blocks"]),
        "blocks": list(cfg["blocks"]),
        "block_categories": list(cfg["blocks"]),
        "block_increment_tokens": block_inc,
        "initial_context_tokens": initial_ctx,
        "hard_limit_tokens": H,
        "hard_limit_tokens_requested": cfg["hard_limit_tokens"],
        "model_window_tokens": model_window,
        "reserve_output_tokens": R,
        "reserve_summary_tokens": S,
        "requested_trigger_tokens": requested_trigger,
        "effective_trigger_tokens": effective_trigger,
        "compact_to_tokens": compact_to,
        "compact_to_requested_tokens": compact_to_requested,
        "cx": cx,
        "max_agents": cx,
        "max_running": cfg.get("max_running"),
        "seed": seed,
        "weights": cfg.get("weights"),
        "turns_per_block": cfg["turns_per_block"],
        "block_specs": cfg["block_specs"],
        "corpus_dir": str(corpus_dir) if corpus_dir else None,
        "corpus_hash": corpus_hash,
        "corpus_outcome_metadata_errors": list(
            corpus.get("__outcome_meta_errors__") or []),
        "fixture": cfg.get("fixture"),
        "quality_probes": qcfg,
        "profile_hash": cfg["profile_hash"],
        "profile_overrides": cfg.get("profile_overrides", {}),
        "model": model,
        "endpoint": endpoint,
        "admission_policy": admission_policy,
        "hold_policy": hold_policy,
        "admission_fill_ratio": cfg.get("admission_fill_ratio"),
        "admission_fill_threshold_tokens": (
            cfg["admission_fill_ratio"] * effective_trigger
            if admission_policy == "compaction_staggered" else None),
        "admission_stagger_turns": cfg.get("admission_stagger_turns"),
        "admission_interval_s": cfg.get("admission_interval_s"),
        "admission_pressure_ratio": cfg.get("admission_pressure_ratio"),
        "rotations": [],
        "slo": cfg.get("slo"),
        "stop_policy": {
            "max_cycles_per_agent": cfg["max_cycles_per_agent"],
            "max_total_turns": cfg.get("max_total_turns"),
            "max_total_tokens": cfg.get("max_total_tokens"),
            "time_budget_s": cfg.get("time_budget_s"),
        },
        "block_plan": {},
        "capability_decision": cap,
        "capability": cap,
        "raw_spec_mode": cap["spec_mode"],
        "spec_control_arm": spec_control_arm,
        "spec_control_arm_match": arm_match,
        "telemetry_source": _telemetry_source(telemetry_provider),
        "output_tokens": output_tokens,
        "replicates": 1,
        "peer_group": "solo",
        "client_count": 1,
        "loop_order": (
            "admission_after_first_compaction_fill>blocks_ordered"
            if admission_policy == "compaction_staggered"
            else "admission_on_first_compaction>blocks_ordered"),
        "prefill_rate_columns": {},
        "resumed": False,
        "clock_id": recorder.clock_id,
        "wall_start": recorder.now_s(),
        # Absolute monotonic seconds at the recorder origin.  The CLI uses this
        # to convert recorder-relative measurement timestamps into wall-clock
        # windows for power/energy alignment; it is a clock reference only.
        "wall_origin_monotonic_s": recorder.origin_s,
        "preflight": {"ok": not preflight_issues,
                      "issues": list(preflight_issues)},
    }
    recorder.emit("run_started", run_id=None, model=model, endpoint=endpoint,
                  cx=cx, H=H, R=R, S=S, effective_trigger=effective_trigger,
                  compact_to=compact_to, block_increment=block_inc)
    if preflight_issues:
        doc["status"] = "skipped"
        doc["run"]["status"] = "skipped"
        doc["run"]["preflight"]["reason"] = "; ".join(preflight_issues)
        recorder.emit("admission_stopped", reason="; ".join(preflight_issues))
        recorder.emit("run_ended", status="skipped", reason="; ".join(preflight_issues))
        doc["events"] = recorder.events
        doc["run"]["wall_end"] = recorder.now_s()
        doc["run"]["duration_s"] = max(0.0, recorder.now_s() - doc["run"]["wall_start"])
        tele_doc = _telemetry_document(telemetry_provider)
        if tele_doc is not None:
            doc["telemetry"] = tele_doc
        if system_sampler is not None:
            try:
                system_sampler.stop()
            except Exception:
                pass
        doc["system"] = _system_document()
        from . import fairness
        fairness.attach_fairness(doc)
        _honest_useful_rates(doc)
        return doc

    stop_reason: list[str] = []
    admin_lock = {"closed": False, "reason": None, "class": None,
                  "trigger_event_seq": None}
    sessions: list[dict] = []
    sessions_by_id: dict[str, dict] = {}
    measurements_root: list[dict] = []
    cells_map: dict[tuple[str, str], list[dict]] = {}
    tasks: dict[str, asyncio.Task] = {}
    admitted: list[str] = []
    known_nonces: set[str] = set()
    next_ordinal = 0
    last_admitted_first_compaction_seq: int | None = None
    last_admission_time_s: float = recorder.now_s()
    stats = {"total_turns": 0, "total_tokens": 0}

    def _is_probe_category(category: str) -> bool:
        return category == "prose" or category in corpus

    def _lock_refusal(result, agent_id: str, session_id: str,
                      tele: dict | None = None) -> str:
        """First refusal latches admin_lock; later refusals keep its reason."""
        refusal_class = _classify_refusal(result) or (
            (tele or {}).get("refusal_signal") or "admission_refusal")
        reason = _result_error(result) or f"refusal ({refusal_class})"
        if not admin_lock["closed"]:
            admin_lock["closed"] = True
            admin_lock["reason"] = reason
            admin_lock["class"] = refusal_class
            admin_lock["trigger_event_seq"] = (recorder.events[-1]["seq"]
                                               if recorder.events else None)
        recorder.emit("refusal", agent_id=agent_id, session_id=session_id,
                      reason=reason, refusal_class=refusal_class,
                      first_reason=admin_lock["reason"])
        recorder.emit("admission_stopped", reason="refusal", agent_id=agent_id,
                      refusal_class=refusal_class)
        return reason

    def is_cancelled() -> bool:
        if cancel_event is not None and hasattr(cancel_event, "is_set") and cancel_event.is_set():
            return True
        if cancellation_flag is not None:
            try:
                return bool(cancellation_flag())
            except Exception:
                return False
        return False

    def budget_reason() -> str | None:
        if is_cancelled():
            return "cancelled"
        if admin_lock["closed"]:
            return "admission_closed"
        if cfg.get("max_total_turns") is not None and stats["total_turns"] >= cfg["max_total_turns"]:
            return "turn_budget_exhausted"
        if cfg.get("max_total_tokens") is not None and stats["total_tokens"] >= cfg["max_total_tokens"]:
            return "token_budget_exhausted"
        if cfg.get("time_budget_s") is not None and recorder.now_s() >= cfg["time_budget_s"]:
            return "time_budget_exhausted"
        if stop_reason:
            return stop_reason[0]
        return None

    def end_session(session: dict, reason: str):
        if session.get("_ended"):
            return
        session["_ended"] = True
        session["status"] = "completed" if reason == "completed" else "stopped"
        session["stop_reason"] = reason
        session["generation_final"] = session["_generation"]
        session.pop("_generation", None)
        session.pop("_messages", None)
        if reason == "cancelled" and not any(
                e.get("event") == "cancellation_observed"
                and e.get("session_id") == session["session_id"]
                for e in recorder.events):
            recorder.emit("cancellation_observed",
                          agent_id=session["agent_id"],
                          session_id=session["session_id"])
        recorder.emit("session_ended", agent_id=session["agent_id"],
                      session_id=session["session_id"],
                      generation=session["generation_final"],
                      compactions=len(session.get("compactions") or []),
                      reason=reason)

    def admit_agent(trigger_event: dict | None = None, reason: str | None = None,
                    *, replaced_agent_id: str | None = None,
                    rotation: bool = False):
        nonlocal next_ordinal, last_admission_time_s, last_admitted_first_compaction_seq
        if admin_lock["closed"]:
            return None
        active_count = sum(1 for s in sessions if not s.get("_ended"))
        full = active_count >= cx if rotation else len(admitted) >= cx
        if full:
            recorder.emit("admission_stopped", reason="max_agents_reached",
                          trigger_event_seq=(trigger_event["seq"] if trigger_event else None),
                          trigger_agent_id=(trigger_event.get("agent_id")
                                            if trigger_event else None))
            return None
        next_ordinal += 1
        ordinal = next_ordinal
        agent_id = f"A{ordinal}"
        session_id = f"{agent_id}-session-{seed}"
        nonce = make_nonce(random.Random(f"{seed}:{agent_id}:{recorder.now_ns()}:{ordinal}"))
        while nonce in known_nonces:
            nonce = make_nonce(random.Random(
                f"{seed}:{agent_id}:{recorder.now_ns()}:{ordinal}:{len(known_nonces)}"))
        known_nonces.add(nonce)
        plan = _plan_for_agent(cfg, ordinal)
        sys_text = f"Agent {agent_id} trajectory session."
        seed_msgs = [{"role": "system", "content": sys_text}]
        if initial_ctx > 0:
            seed_chars = max(0, int(round(initial_ctx * 4.0)) - len(sys_text))
            if seed_chars > 0:
                seed_msgs.append({
                    "role": "user",
                    "content": _filler(seed_chars, f"{seed}:{agent_id}:seed"),
                })
        session = {
            "session_id": session_id,
            "agent_id": agent_id,
            "replicate": ordinal,
            "category": "mixed",
            "nonce": nonce,
            "attempt_index": 0,
            "engine_instance_id": cfg.get("engine_instance_id") or "unknown",
            "engine_state": cfg.get("engine_state") or "process_warm",
            "storage_state": cfg.get("storage_state") or "unknown",
            "generation": 0,
            "generation_initial": 0,
            "compactions": [],
            "measurements": [],
            "block_plan": plan,
            "rng_seed": f"{seed}:{agent_id}",
            "status": "active",
            "started_event_seq": None,
            "_generation": 0,
            "_messages": seed_msgs,
            "_context_tokens": max(0, initial_ctx),
            "_chars_per_token": 4.0,
            "_plan_index": 0,
            "_deferred_block": None,
            "_block_cycles": 0,
            "_turn": 0,
            "_last_prompt_tokens": None,
            "_compactions_failed_once": False,
            "_ended": False,
            "_deferred_pending": False,
            "_active_facts": [],
            "_post_tokens_entry": None,
            "_post_tokens_measured": False,
            "_first_compaction_seq": None,
        }
        session["started_event_seq"] = len(recorder.events)
        sessions.append(session)
        sessions_by_id[agent_id] = session
        admitted.append(agent_id)
        doc["run"]["block_plan"][agent_id] = plan
        ev = recorder.emit("session_admitted", agent_id=agent_id,
                           session_id=session_id, generation=0,
                           trigger_event_seq=(trigger_event["seq"] if trigger_event else None),
                           trigger_agent_id=(trigger_event.get("agent_id")
                                             if trigger_event else None),
                           reason=reason, replaced_agent_id=replaced_agent_id,
                           initial_context_tokens=initial_ctx,
                           rng_seed=session["rng_seed"], cx_target=cx)
        last_admission_time_s = recorder.now_s()
        last_admitted_first_compaction_seq = None
        tasks[agent_id] = asyncio.create_task(_agent_loop(session))
        return ev

    def _check_alternative_admission():
        """Explicit admission policies; never a silent timer substitute."""
        nonlocal last_admission_time_s
        if admission_policy == "compaction_triggered" or admin_lock["closed"]:
            return
        if len(admitted) >= cx:
            return
        admit = False
        if admission_policy == "initial":
            admit = True
        elif admission_policy == "staggered":
            admit = stats["total_turns"] >= len(admitted) * cfg["admission_stagger_turns"]
        elif admission_policy == "time":
            admit = (recorder.now_s() - last_admission_time_s
                     >= cfg["admission_interval_s"])
        elif admission_policy == "pressure":
            sample = _observe_telemetry(telemetry_provider, recorder)
            ratio = sample.get("ratio")
            admit = ratio is not None and ratio >= cfg["admission_pressure_ratio"]
        if admit:
            admit_agent(trigger_event=None,
                        reason=f"admission_policy:{admission_policy}")

    def _check_compaction_staggered_admission():
        """Admit next agent only after latest agent compacted, then filled."""
        if admission_policy != "compaction_staggered" or admin_lock["closed"]:
            return
        if len(admitted) >= cx or not admitted:
            return
        latest = sessions_by_id.get(admitted[-1])
        if not isinstance(latest, dict) or latest.get("_ended"):
            return
        if int(latest.get("_generation") or 0) < 1:
            return
        ctx = latest.get("_context_tokens")
        threshold = cfg["admission_fill_ratio"] * effective_trigger
        if not isinstance(ctx, (int, float)) or isinstance(ctx, bool):
            return
        if float(ctx) < threshold:
            return
        seq = latest.get("_first_compaction_seq")
        trigger_ev = None
        if isinstance(seq, int) and 0 <= seq < len(recorder.events):
            trigger_ev = recorder.events[seq]
        admit_agent(
            trigger_event=trigger_ev,
            reason=(f"fill_after_first_compaction:ratio="
                    f"{cfg['admission_fill_ratio']:g}"))

    def _maybe_rotate(ended: dict):
        """Rotate a retired agent only after the last admitted first compaction."""
        if (hold_policy != "rotate" or admin_lock["closed"]
                or ended.get("stop_reason") != "completed"):
            return
        active = [s for s in sessions if not s.get("_ended")]
        if len(active) >= cx:
            return
        # Capture before admit_agent() resets last_admitted_first_compaction_seq.
        trigger_seq = last_admitted_first_compaction_seq
        events = recorder.events
        valid_trigger = (trigger_seq is not None
                         and 0 <= trigger_seq < len(events)
                         and events[trigger_seq]["event"] == "compaction_succeeded")
        if not valid_trigger:
            recorder.emit("rotation_rejected", agent_id=ended["agent_id"],
                          reason="rotation before last-admitted agent's first compaction")
            return
        trigger_ev = {"seq": trigger_seq,
                      "agent_id": admitted[-1] if admitted else None}
        ev = admit_agent(trigger_event=trigger_ev, reason="rotation",
                         replaced_agent_id=ended["agent_id"], rotation=True)
        if ev is not None:
            rotation = {"retired_agent_id": ended["agent_id"],
                        "replacement_agent_id": ev["agent_id"],
                        "session_id": ev["session_id"],
                        "nonce": sessions_by_id[ev["agent_id"]]["nonce"],
                        "trigger_event_seq": trigger_seq,
                        "trigger_agent_id": trigger_ev["agent_id"],
                        "event_seq": ev["seq"]}
            doc["run"]["rotations"].append(rotation)
            recorder.emit("rotation", **rotation)

    # end_session calls _maybe_rotate; defined after admit_agent.
    _end_session_base = end_session

    def end_session(session: dict, reason: str):
        _end_session_base(session, reason)
        if session.get("_ended"):
            _maybe_rotate(session)

    async def _compact_and_maybe_admit(session: dict, *, per_turn_inc: int) -> bool:
        """Compact before a turn that would cross trigger/H; admit on first."""
        if session.get("_deferred_pending"):
            # Let the single deferred productive turn run before any new
            # compaction attempt (new history after success, old after failure).
            return False
        agent_id = session["agent_id"]
        ctx = session["_context_tokens"]
        need_compact = (ctx >= effective_trigger or ctx + per_turn_inc > H)
        if not need_compact:
            return False
        if session["_compactions_failed_once"]:
            end_session(session, "compaction_failed_no_progress")
            return False
        compact_turn = session["_turn"] + 1
        ok = await _do_compaction(session, compact_turn)
        if not ok:
            if session.get("_ended"):
                return False
            session["_compactions_failed_once"] = True
            # Retry the deferred productive turn exactly once against old
            # history; any subsequent compaction attempt ends the session.
            session["_deferred_pending"] = True
            return False
        session["_compactions_failed_once"] = False
        # Only the first successful compaction of the most recently admitted
        # agent opens the next admission.
        nonlocal last_admitted_first_compaction_seq
        if session["_generation"] == 1 and session.get("_first_compaction_seq") is None:
            session["_first_compaction_seq"] = recorder.events[-1]["seq"]
        if session["_generation"] == 1 and admitted and agent_id == admitted[-1]:
            last_admitted_first_compaction_seq = recorder.events[-1]["seq"]
            if admission_policy == "compaction_triggered":
                if len(admitted) < cx:
                    admit_agent(trigger_event=recorder.events[-1],
                                reason="first_compaction_of_last_admitted")
                else:
                    recorder.emit("admission_stopped",
                                  reason="max_agents_reached",
                                  trigger_event_seq=recorder.events[-1]["seq"],
                                  trigger_agent_id=agent_id)
        session["_deferred_pending"] = True
        return True

    async def _agent_loop(session: dict) -> None:
        agent_id = session["agent_id"]
        session_id = session["session_id"]
        ordinal = session["replicate"]
        try:
            while True:
                reason = budget_reason()
                if reason:
                    end_session(session, reason)
                    return
                if (session["_generation"] >= cfg["max_cycles_per_agent"]
                        and not session.get("_deferred_pending")):
                    end_session(session, "completed")
                    return
                plan = session["block_plan"]
                deferred = session.get("_deferred_block")
                if deferred is None:
                    if session["_plan_index"] >= len(plan):
                        session["_block_cycles"] += 1
                        if session["_block_cycles"] >= cfg["max_cycles_per_agent"]:
                            end_session(session, "completed")
                            return
                        # Extend plan deterministically if cycles need more blocks.
                        plan = _plan_for_agent(
                            dict(cfg, max_cycles_per_agent=session["_generation"] + 2),
                            ordinal)
                        session["block_plan"] = plan
                        session["_plan_index"] = 0
                    resume_turn = 1
                else:
                    # Re-enter the interrupted plan item at the next undone turn.
                    session["_plan_index"] = deferred["plan_index"]
                    resume_turn = deferred["completed_turns"] + 1
                    session["_deferred_block"] = None
                item = plan[session["_plan_index"]]
                category = item["category"]
                block_id = item["block_id"]
                cycle = item["cycle"]
                block_no = item["block"]
                tpb = item.get("turns_per_block") or cfg["turns_per_block"]
                # Trigger compaction BEFORE sending a block that would cross
                # the effective trigger (candidate crosses -> compact/defer).
                # On deferred resumption the inner check handles per-turn growth.
                if deferred is None and await _compact_and_maybe_admit(
                        session, per_turn_inc=block_inc):
                    reason = budget_reason()
                    if reason:
                        end_session(session, reason)
                        return
                if session.get("_ended"):
                    return
                # Repeated real turns per block with actual history growth.
                block_interrupted = False
                for turn_in_block in range(resume_turn, tpb + 1):
                    reason = budget_reason()
                    if reason:
                        end_session(session, reason)
                        return
                    if await _compact_and_maybe_admit(
                            session, per_turn_inc=max(1, int(round(block_inc / tpb)))):
                        # Deferred block resumes from the outer loop with fresh
                        # compacted history; no compaction skipped mid-block.
                        session["_deferred_block"] = {
                            "plan_index": session["_plan_index"],
                            "completed_turns": turn_in_block - 1,
                        }
                        block_interrupted = True
                        break
                    if session.get("_ended"):
                        return
                    turn_no = session["_turn"] + 1
                    session["_turn"] = turn_no
                    stats["total_turns"] += 1
                    ctx_before = session["_context_tokens"]
                    frac = turn_in_block / tpb
                    min_target = max(1, ctx_before + int(round(block_inc * frac)))
                    messages = list(session["_messages"])
                    prefix = f"[{agent_id} c{cycle} b{block_no} {category} t{turn_in_block}] "
                    existing_chars = growing._content_chars(messages)
                    declared, prompt_meta = _declared_prompt_with_meta(
                        corpus, item, block_no=block_no,
                        turn_in_block=turn_in_block, seed=seed, agent_id=agent_id)
                    probe_turn = bool(
                        qcfg["enabled"] and turn_in_block in qcfg["probe_turns"]
                        and _is_probe_category(category))
                    new_facts = (_make_probe_facts(
                        qcfg, seed=seed, agent_id=agent_id,
                        generation=session["_generation"], cycle=cycle,
                        block_id=block_id, turn_in_block=turn_in_block)
                        if probe_turn else [])
                    retained_prior = list(session["_active_facts"])
                    if probe_turn:
                        declared = _inject_facts(declared, new_facts)
                        if retained_prior:
                            recall = ("Recall the exact anchor tokens from earlier "
                                      "in this session, one per line:")
                            declared = "\n".join([
                                declared, recall,
                                "; ".join(f["probe_id"] for f in retained_prior)])
                    # Target never falls below the declared prompt's own size;
                    # otherwise a valid declared turn would look off-target.
                    declared_chars = len(prefix) + len(declared) + 1
                    floor_tokens = int(math.ceil(
                        (existing_chars + declared_chars) / session["_chars_per_token"]))
                    target_tokens = max(min_target, floor_tokens)
                    target_chars = int(round(target_tokens * session["_chars_per_token"]))
                    need_chars = max(0, target_chars - existing_chars - declared_chars)
                    filler = (_filler(need_chars,
                                      f"{seed}:{agent_id}:{cycle}:{block_no}:{turn_no}")
                              if need_chars > 0 else "")
                    # Declared corpus/prompt first; _filler is transport padding only.
                    user_text = prefix + declared + (("\n" + filler) if filler else "")
                    messages.append({"role": "user", "content": user_text})
                    prompt_id = (f"{agent_id}-{category}-c{cycle}-b{block_no}"
                                 f"-t{turn_no}")
                    outcome_declaration, outcome_declaration_source = (
                        _select_outcome_declaration(
                            qcfg, meta=prompt_meta, spec=item,
                            category=category, block_id=block_id,
                            prompt_id=prompt_meta.get("prompt_id")))
                    # Only a task with an actual outcome declaration gets a
                    # pass^k key; no synthesized key for every productive turn.
                    declared_task_key = (
                        f"{category}|{block_id}|c{cycle}|t{turn_in_block}"
                        + (f"|f{item.get('fixture')}" if item.get("fixture") else "")
                        if outcome_declaration is not None else None)
                    capability = _capability(capability_provider, category,
                                             spec_control_arm=spec_control_arm,
                                             spec_control_match=arm_match)
                    spec_mode = capability["spec_mode"]
                    excluded = spec_mode == "unsupported" and category == "raw"
                    if is_cancelled():
                        end_session(session, "cancelled")
                        return
                    result, tele, meas = await _measured_call(
                        session, messages, prompt_id=prompt_id, category=category,
                        kind="productive", target_tokens=target_tokens,
                        cycle=cycle, block=block_no, turn=turn_no,
                        block_id=block_id, block_turn=turn_in_block,
                        block_turns=tpb, spec_mode=spec_mode,
                        quality_requested=probe_turn,
                        probe_facts=(new_facts + retained_prior) if probe_turn else None,
                        excluded_from_aggregates=excluded,
                        spec_control_arm=spec_control_arm,
                        output_tokens=output_tokens,
                        temperature=temperature, top_p=top_p, top_k=top_k,
                        timeout=timeout, api_key=api_key, extra_body=extra_body,
                        seed=seed, endpoint=endpoint, model=model,
                        outcome_declaration=outcome_declaration,
                        outcome_declaration_source=outcome_declaration_source,
                        declared_task_key=declared_task_key)
                    if _is_refusal(result) or tele.get("refusal_signal"):
                        if _is_refusal(result) or (not bool(_get(result, "ok"))):
                            _lock_refusal(result, agent_id, session_id, tele)
                            end_session(session, "refusal")
                            return
                    ok = bool(_get(result, "ok"))
                    if not ok:
                        err = _result_error(result)
                        if is_context_length_error(err) or "context" in err.lower():
                            end_session(session, "context_limit")
                        else:
                            end_session(session, "error")
                        return
                    # commit history and use server-reported token usage postflight
                    ans = _get(result, "text")
                    if not isinstance(ans, str):
                        ans = ""
                    session["_messages"] = messages + [{"role": "assistant", "content": ans}]
                    pt = growing._valid_int(_get(result, "prompt_tokens"))
                    ct = growing._valid_int(_get(result, "completion_tokens"))
                    post_entry = session.get("_post_tokens_entry")
                    if post_entry is not None:
                        # Measure post-compaction context from real next-turn usage.
                        if pt is not None:
                            post_entry["post_tokens"] = pt
                            post_entry["post_tokens_source"] = "measured"
                            post_entry["post_tokens_reason"] = None
                            post_entry["discarded_tokens"] = max(
                                0, post_entry["pre_tokens"] - pt)
                            session["_post_tokens_measured"] = True
                        else:
                            post_entry["post_tokens"] = compact_to
                            post_entry["post_tokens_source"] = "configured_target"
                            post_entry["post_tokens_reason"] = (
                                "post-compaction prompt count not measured")
                            post_entry["discarded_tokens"] = None
                        _finalize_compaction_prefix(post_entry)
                        session["_post_tokens_entry"] = None
                    if pt is not None and pt > 0:
                        rendered_chars = growing._content_chars(messages)
                        observed = rendered_chars / pt
                        if 0.5 <= observed <= 20.0:
                            session["_chars_per_token"] = observed
                        session["_context_tokens"] = pt + (ct or 0)
                    else:
                        session["_context_tokens"] = ctx_before + max(
                            1, int(round(block_inc / tpb)))
                    session["_last_prompt_tokens"] = pt
                    session["_deferred_pending"] = False
                    if meas.get("context_off_target"):
                        recorder.emit("context_off_target", agent_id=agent_id,
                                      session_id=session_id, prompt_id=prompt_id,
                                      target_tokens=target_tokens, prompt_tokens=pt)
                    if not meas.get("postflight_headroom_ok", True):
                        recorder.emit("postflight_headroom_violation",
                                      agent_id=agent_id, session_id=session_id,
                                      prompt_id=prompt_id, prompt_tokens=pt,
                                      completion_tokens=ct, hard_limit=H)
                        end_session(session, "postflight_headroom_violation")
                        return
                    stats["total_tokens"] += (ct or 0)
                    _check_alternative_admission()
                    _check_compaction_staggered_admission()
                    # Retain only facts verified against real captured text.
                    retained_obj = meas.get("retained_facts")
                    if qcfg["enabled"] and retained_obj:
                        passed_ids = {p["probe_id"] for p in retained_obj["probes"]
                                      if p["status"] == "passed"}
                        session["_active_facts"] = [
                            f for f in (new_facts + retained_prior)
                            if f["probe_id"] in passed_ids][-12:]
                    if is_cancelled():
                        end_session(session, "cancelled")
                        return
                if block_interrupted:
                    continue
                # Advance only after the block's last declared turn completes.
                session["_plan_index"] += 1
                if session["_generation"] >= cfg["max_cycles_per_agent"]:
                    end_session(session, "completed")
                    return
        except asyncio.CancelledError:
            recorder.emit("cancellation_observed", agent_id=agent_id,
                          session_id=session_id)
            end_session(session, "cancelled")
            raise
        except Exception as exc:
            recorder.emit("session_error", agent_id=agent_id,
                          session_id=session_id, error=f"{type(exc).__name__}: {exc}")
            end_session(session, "error")

    async def _measured_call(session: dict, messages: list[dict], *,
                             prompt_id: str, category: str, kind: str,
                             target_tokens: int, cycle: int, block: int,
                             turn: int, spec_mode: str, output_tokens: int,
                             temperature: float, top_p: float, top_k,
                             timeout: float, api_key, extra_body, seed: int,
                             endpoint: str, model: str,
                             block_id: str | None = None,
                             block_turn: int = 1, block_turns: int = 1,
                             quality_requested: bool = False,
                             probe_facts: list[dict] | None = None,
                             excluded_from_aggregates: bool = False,
                             spec_control_arm: str | None = None,
                             outcome_declaration: dict | None = None,
                             outcome_declaration_source: str | None = None,
                             declared_task_key: str | None = None):
        agent_id = session["agent_id"]
        session_id = session["session_id"]
        gen = session["_generation"]
        recorder.active_decode += 1
        peak = max(recorder.peak_active_decode, recorder.active_decode)
        recorder.peak_active_decode = peak
        active_start = recorder.active_decode
        recorder.emit("turn_started", agent_id=agent_id,
                      session_id=session_id, generation=gen,
                      turn=turn, cycle=cycle, block=block,
                      category=category, kind=kind, prompt_id=prompt_id,
                      spec_mode=spec_mode, active_decode=recorder.active_decode)
        start_ms = recorder.now_ms()
        tele = _observe_telemetry(telemetry_provider, recorder)
        # Track the previous telemetry prefix-cache sample per session so a
        # pre-compaction interval rate can be derived from counter deltas.
        prev_prefix_sample = session.get("_last_prefix_sample")
        session["_last_prefix_prev_sample"] = prev_prefix_sample
        session["_last_prefix_sample"] = _prefix_cache_fields(tele)
        try:
            result = await growing.stream_chat(
                endpoint, model, messages,
                max_tokens=output_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k,
                seed=seed, timeout=timeout, api_key=api_key,
                category=category, prompt_id=prompt_id,
                extra_body=extra_body, capture_text=True)
        except asyncio.CancelledError:
            recorder.active_decode -= 1
            raise
        except Exception as exc:
            recorder.active_decode -= 1
            class _Err:
                ok = False
                error = f"{type(exc).__name__}: {exc}"
                timings = None
                prompt_tokens = None
                completion_tokens = None
                ttft_ms = None
                wall_ms = None
                finish_reason = None
                text = ""
            result = _Err()
            result.prompt_id = prompt_id
        end_ms = recorder.now_ms()
        recorder.active_decode = max(0, recorder.active_decode - 1)
        actual_pt = growing._valid_int(_get(result, "prompt_tokens"))
        actual_ct = growing._valid_int(_get(result, "completion_tokens"))
        context_off_target = bool(
            actual_pt is not None and target_tokens > 0
            and abs(actual_pt - target_tokens) / target_tokens
            > growing._CONTEXT_OFF_TARGET_LIMIT)
        postflight_headroom_ok = bool(
            actual_pt is None
            or (actual_pt <= H and actual_pt + (actual_ct or 0) <= H))
        prefix_state = "cold" if gen == 0 and kind == "productive" and turn == 1 else (
            "incremental" if gen > 0 or kind == "productive" else "unknown")
        # Delta across a compaction generation is null with an explicit reason;
        # previous_prompt_tokens only applies within the same generation.
        delta_reason = None
        if session.get("_post_tokens_entry") is not None:
            delta_reason = "post-compaction prompt count not measured"
        quality = None
        is_outcome = _is_outcome_verifier(qcfg)
        outcome_mode = bool(qcfg.get("enabled") and is_outcome
                            and kind == "productive")
        if (quality_requested and probe_facts is not None) or outcome_mode:
            truncated = (_get(result, "finish_reason") == "length"
                         or _get(result, "terminal_status") == "length")
            retained = None
            if probe_facts is not None:
                try:
                    retained = _verify_probe_facts(
                        qcfg, probe_facts, _get(result, "text"))
                except Exception as exc:  # probe exception is unknown, never auto-true
                    retained = {"probed": len(probe_facts), "passed": 0, "failed": 0,
                                "unknown": len(probe_facts),
                                "reason": f"probe verification error: {exc}",
                                "probes": [{"probe_id": f["probe_id"],
                                            "fact": f["fact"],
                                            "position": f.get("position"),
                                            "status": "unknown",
                                            "observed_excerpt": None,
                                            "reason": f"probe verification error: {exc}"}
                                           for f in probe_facts]}
            outcome = None
            if outcome_mode:
                declared_verifier_result = None
                for key in ("verifier_result", "declared_verifier_result",
                            "outcome_verifier", "declared_verifier"):
                    cand = _get(result, key)
                    if isinstance(cand, dict) and cand:
                        declared_verifier_result = cand
                        break
                try:
                    outcome = _verify_declared_outcome(
                        qcfg, outcome_declaration, _get(result, "text"),
                        verifier_result=declared_verifier_result)
                except Exception as exc:
                    outcome = {"declared": bool(outcome_declaration),
                               "status": "unknown",
                               "reason": f"declared outcome verification error: {exc}",
                               "basis": None, "source": None,
                               "declaration_source": outcome_declaration_source}
                if outcome is not None:
                    outcome["declaration_source"] = (
                        outcome.get("declaration_source")
                        or outcome_declaration_source)
            quality = _quality_measurement_fields(
                qcfg, retained,
                status=("ok" if _get(result, "ok") else "error"),
                cancelled=is_cancelled(), refused=_is_refusal(result),
                truncated=truncated, outcome=outcome,
                declared_task_key=declared_task_key)
        elif quality_requested:
            quality = _quality_measurement_fields(
                qcfg, None, status=("ok" if _get(result, "ok") else "error"),
                declared_task_key=declared_task_key)
        measurement = _valid_measurement(
            agent_id, session_id, session["replicate"], generation=gen,
            cycle=cycle, block=block, turn=turn, category=category,
            stage=category if kind == "productive" else "compaction",
            kind=kind, spec_mode=spec_mode, target_tokens=target_tokens,
            prev_prompt_tokens=(None if delta_reason else session["_last_prompt_tokens"]),
            result=result, start_ms=start_ms, end_ms=end_ms,
            active_start=active_start, peak_active=peak, telemetry=tele,
            output_tokens=output_tokens if kind == "productive" else target_tokens,
            engine_instance_id=session["engine_instance_id"],
            engine_state=session["engine_state"],
            storage_state=session["storage_state"],
            prefix_state=prefix_state,
            extra_missing=(["prompt_tokens"] if _get(result, "prompt_tokens") is None else []),
            block_id=block_id, block_turn=block_turn, block_turns=block_turns,
            delta_reason=delta_reason, quality=quality,
            excluded_from_aggregates=excluded_from_aggregates,
            spec_control_arm=spec_control_arm,
            declared_task_key=declared_task_key)
        # P0-4: first post-compaction turn captures the server prefix-cache
        # state seen at the start of that turn for pre/post/drop accounting.
        post_entry = session.get("_post_tokens_entry")
        if (kind == "productive" and isinstance(post_entry, dict)
                and "prefix_cache_hit_rate_pre" not in post_entry):
            post_entry["_prefix_cache_post"] = _prefix_cache_fields(tele)
            post_entry["_prefix_cache_post_window"] = (
                "first post-compaction turn sample (spans compaction request "
                "only; excludes post-compaction turn request)")
        measurement["prompt_id"] = prompt_id
        measurement["category"] = category
        measurement["context_off_target"] = context_off_target
        measurement["postflight_headroom_ok"] = postflight_headroom_ok
        session["measurements"].append(measurement)
        measurements_root.append(measurement)
        if not excluded_from_aggregates:
            cells_map.setdefault((category, measurement["stage"]), []).append(measurement)
        else:
            measurement["excluded_reason"] = (
                "raw capability unsupported; excluded from aggregates")
        recorder.emit("turn_completed", agent_id=agent_id,
                      session_id=session_id, generation=gen,
                      turn=turn, cycle=cycle, block=block,
                      category=category, kind=kind, prompt_id=prompt_id,
                      status=measurement["status"],
                      prompt_tokens=measurement["prompt_tokens"],
                      completion_tokens=measurement["completion_tokens"],
                      wall_ms=measurement["wall_ms"],
                      context_off_target=context_off_target,
                      postflight_headroom_ok=postflight_headroom_ok,
                      active_decode=recorder.active_decode,
                      peak_active_decode=peak,
                      telemetry_status=tele.get("status"),
                      telemetry_reason=tele.get("reason"))
        return result, tele, measurement

    async def _do_compaction(session: dict, turn_no: int) -> bool:
        agent_id = session["agent_id"]
        session_id = session["session_id"]
        gen_before = session["_generation"]
        session["_turn"] = turn_no  # compaction consumes a monotonic turn ordinal
        pre_tokens = session["_context_tokens"]
        pre_history = list(session["_messages"])
        summary_request = ("Summarize the conversation into a compact working "
                           f"context of about {compact_to} tokens.")
        if qcfg["enabled"] and session["_active_facts"]:
            summary_request += (" Preserve every exact anchor token from the "
                                "conversation in the summary.")
        compact_messages = pre_history + [{"role": "user", "content": summary_request}]
        prompt_id = f"{agent_id}-compact-{len(session['compactions']) + 1}-g{gen_before}"
        recorder.emit("compaction_started", agent_id=agent_id,
                      session_id=session_id, generation=gen_before,
                      turn=turn_no, pre_tokens=pre_tokens, prompt_id=prompt_id)
        if is_cancelled():
            cancelled_entry = {
                "turn": turn_no,
                "generation_before": gen_before, "generation_after": gen_before,
                "pre_tokens": pre_tokens, "post_tokens": None,
                "post_tokens_source": "unknown",
                "post_tokens_reason": "compaction cancelled",
                "compact_to": compact_to, "discarded_tokens": None,
                "summary_input_tokens": None,
                "summary_output_tokens": None,
                "status": "skipped", "reason": "cancelled",
                "prompt_id": prompt_id,
                "compaction_wall_ms": None}
            cancelled_entry.update(_prefix_fields_null("compaction cancelled"))
            session["compactions"].append(cancelled_entry)
            ev = recorder.emit("compaction_skipped", agent_id=agent_id,
                               session_id=session_id, generation=gen_before,
                               turn=turn_no, reason="cancelled",
                               prompt_id=prompt_id, pre_tokens=pre_tokens)
            cancelled_entry["event_seq"] = ev["seq"]
            end_session(session, "cancelled")
            return False
        result, tele, meas = await _measured_call(
            session, compact_messages, prompt_id=prompt_id,
            category="compaction", kind="compaction",
            target_tokens=max(1, pre_tokens), cycle=0, block=0,
            turn=turn_no, spec_mode="default", output_tokens=compact_to,
            temperature=temperature, top_p=top_p, top_k=top_k,
            timeout=timeout, api_key=api_key, extra_body=extra_body,
            seed=seed, endpoint=endpoint, model=model)
        summary = _get(result, "text")
        ok = (bool(_get(result, "ok")) and not _is_refusal(result)
              and isinstance(summary, str) and bool(summary.strip()))
        if not ok:
            reason = _result_error(result) or (
                "empty summary from model" if _get(result, "ok")
                else "compaction failed")
            failed_entry = {
                "turn": turn_no,
                "generation_before": gen_before,
                "generation_after": gen_before,
                "pre_tokens": pre_tokens, "post_tokens": None,
                "post_tokens_source": "unknown",
                "post_tokens_reason": "compaction failed",
                "compact_to": compact_to, "discarded_tokens": None,
                "summary_input_tokens": growing._valid_int(_get(result, "prompt_tokens")),
                "summary_output_tokens": growing._valid_int(_get(result, "completion_tokens")),
                "status": "failed", "reason": reason,
                "prompt_id": prompt_id,
                "compaction_wall_ms": meas.get("wall_ms")}
            failed_entry.update(_prefix_fields_null("compaction failed"))
            session["compactions"].append(failed_entry)
            ev = recorder.emit("compaction_failed", agent_id=agent_id,
                               session_id=session_id, generation=gen_before,
                               turn=turn_no, reason=reason, prompt_id=prompt_id,
                               pre_tokens=pre_tokens)
            failed_entry["event_seq"] = ev["seq"]
            if _is_refusal(result):
                _lock_refusal(result, agent_id, session_id, tele)
            return False
        if not isinstance(summary, str) or not summary.strip():
            raise RuntimeError("compaction summary validated empty after ok")
        retained = None
        if qcfg["enabled"] and session["_active_facts"]:
            retained = _verify_probe_facts(qcfg, session["_active_facts"], summary)
            passed_ids = {p["probe_id"] for p in retained["probes"]
                          if p["status"] == "passed"}
            session["_active_facts"] = [
                f for f in session["_active_facts"] if f["probe_id"] in passed_ids]
        system_msgs = [m for m in pre_history if m.get("role") == "system"]
        session["_messages"] = system_msgs + [{
            "role": "user",
            "content": f"[compact g{gen_before + 1}] {summary}",
        }]
        # Post-compaction context is measured from the next turn's real prompt
        # tokens; compact_to is only a configured target until then.
        session["_context_tokens"] = compact_to
        session["_last_prompt_tokens"] = None
        session["_post_tokens_measured"] = False
        session["_generation"] = gen_before + 1
        session["generation"] = session["_generation"]
        entry = {
            "turn": turn_no,
            "generation_before": gen_before,
            "generation_after": session["_generation"],
            "pre_tokens": pre_tokens,
            "post_tokens": None,
            "post_tokens_source": "unknown",
            "post_tokens_reason": "post-compaction prompt count not measured",
            "compact_to": compact_to,
            "discarded_tokens": None,
            "summary_input_tokens": growing._valid_int(_get(result, "prompt_tokens")),
            "summary_output_tokens": growing._valid_int(_get(result, "completion_tokens")),
            "status": "succeeded",
            "reason": None,
            "prompt_id": prompt_id,
            "compaction_wall_ms": meas.get("wall_ms"),
            "_prefix_cache_pre": {
                **_prefix_cache_fields(tele),
                "previous_sample": session.get("_last_prefix_prev_sample"),
            },
        }
        if retained is not None:
            entry["retained_facts"] = retained
        session["compactions"].append(entry)
        session["_post_tokens_entry"] = entry
        ev = recorder.emit("compaction_succeeded", agent_id=agent_id,
                           session_id=session_id,
                           generation_before=gen_before,
                           generation=session["_generation"],
                           turn=turn_no,
                           pre_tokens=pre_tokens, post_tokens=None,
                           post_tokens_source="unknown",
                           post_tokens_reason="post-compaction prompt count not measured",
                           discarded_tokens=None,
                           prompt_id=prompt_id)
        entry["event_seq"] = ev["seq"]
        return True

    # --- run orchestration -------------------------------------------------
    try:
        admit_agent(trigger_event=None, reason="start")
        while tasks:
            _check_alternative_admission()
            _check_compaction_staggered_admission()
            reason = budget_reason()
            if reason:
                if not stop_reason:
                    stop_reason.append(reason)
                # Cooperative stop: agents finish their current measured turn
                # and observe the cancel/admission boundary themselves; never
                # abort a running stream_chat task mid-request.
            done, _ = await asyncio.wait(set(tasks.values()),
                                         return_when=asyncio.FIRST_COMPLETED)
            for sid, t in list(tasks.items()):
                if t in done:
                    try:
                        t.result()
                    except asyncio.CancelledError:
                        pass
                    tasks.pop(sid, None)
            if not tasks:
                break
    except asyncio.CancelledError:
        recorder.emit("cancellation_observed", agent_id=None, session_id=None)
        admin_lock["closed"] = True
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        doc["status"] = "partial"
        doc["partial_reason"] = "cancelled"

    for session in sessions:
        if not session.get("_ended"):
            end_session(session, "cancelled" if is_cancelled() else "completed")
    if is_cancelled() or any(s.get("stop_reason") == "cancelled" for s in sessions):
        doc["status"] = "partial"
        doc["partial_reason"] = doc.get("partial_reason") or "cancelled"
    if doc.get("status") == "complete" and any(
            s.get("stop_reason") == "postflight_headroom_violation" for s in sessions):
        doc["status"] = "partial"
        doc["partial_reason"] = "postflight_headroom_violation"
    # root measurements echo in chronological start order
    measurements_root.sort(key=lambda m: (m.get("start_monotonic_ms") or 0,
                                          m.get("session_id") or ""))
    doc["sessions"] = sessions
    doc["measurements"] = measurements_root
    doc["events"] = recorder.events
    # minimal valid cells per (category, stage) matching measurements
    cells = []
    for (cat, stage), ms in cells_map.items():
        first = ms[0]
        cells.append({
            "category": cat,
            "stage": stage,
            "target_context_tokens": first["target_context_tokens"],
            "replicate_count": len(ms),
            "rc_fill": RC_FILL_SENTINEL,
            "prefix_state": first.get("prefix_state", "unknown"),
            "status": "pass" if all(m.get("status") == "ok" for m in ms) else "incomplete",
        })
    doc["cells"] = cells
    final_reason = stop_reason[0] if stop_reason else (
        "refusal" if admin_lock["closed"] else "completed")
    if admin_lock["closed"]:
        recorder.emit("admission_stopped", reason="refusal",
                      reason_detail=admin_lock["reason"])
    recorder.emit("run_ended", status=doc.get("status", "complete"),
                  reason=final_reason, events=len(recorder.events),
                  measurements=len(measurements_root),
                  active_decode_peak=recorder.peak_active_decode)
    doc["events"] = recorder.events
    doc["run"]["wall_end"] = recorder.now_s()
    doc["run"]["duration_s"] = max(0.0, doc["run"]["wall_end"] - doc["run"]["wall_start"])
    doc["run"]["peak_active_decode"] = recorder.peak_active_decode
    doc["run"]["stop_reason"] = final_reason
    doc["run"]["event_count"] = len(recorder.events)
    doc["run"]["admitted_agents"] = list(admitted)
    doc["excluded_measurements"] = [
        {"prompt_id": m.get("prompt_id"), "spec_mode": m.get("spec_mode"),
         "reason": m.get("excluded_reason")}
        for m in measurements_root if m.get("excluded_from_aggregates")]
    if admin_lock["closed"]:
        doc["status"] = "partial"
        doc["partial_reason"] = f"refusal: {admin_lock['reason']}"
        doc["run"]["refusal_class"] = admin_lock["class"]
    tele_doc = _telemetry_document(telemetry_provider)
    if tele_doc is not None:
        doc["telemetry"] = tele_doc
    if system_sampler is not None:
        try:
            system_sampler.stop()
        except Exception:
            pass
    doc["system"] = _system_document()
    _finalize_run_compactions(sessions)
    from . import fairness
    fairness.attach_fairness(doc)
    _honest_useful_rates(doc)
    return doc


def _honest_useful_rates(doc: dict, fair: dict | None = None) -> None:
    """Contract §1.3: null useful rate with reason when unverified or no wall."""
    if fair is None:
        fair = doc.get("fairness")
    if not isinstance(fair, dict):
        return
    use = ((fair.get("provenance") or {}).get("usefulness") or {})
    counts = use.get("quality_verified_counts") or {}
    n_useful = fair.get("useful_completions_total") or 0
    reason = None
    existing_reason = fair.get("useful_completions_per_s_reason")
    if fair.get("wall_s") is None:
        reason = "wall_s not measured"
    elif n_useful <= 0:
        if existing_reason:
            reason = existing_reason
        elif counts.get("true_with_source", 0) == 0:
            reason = ("no verified useful turns (quality_verified true with "
                      "source count=0)")
        else:
            reason = "no useful completions (N_useful=0)"
    else:
        reason = None
    fair["useful_completions_per_s"] = (None if reason
                                        else fair.get("useful_completions_per_s"))
    if reason is not None or existing_reason is None:
        fair["useful_completions_per_s_reason"] = reason


def summarize_trajectory(doc: dict) -> dict:
    """Matched wall-clock reductions + P0-5 fairness summary (honest gaps).

    Aggregate throughput uses the shared wall clock (run_started to run_ended),
    never the sum of per-turn durations.  Compaction/summary tokens are kept
    separate from productive output tokens; ``useful_completions_per_s`` is a
    completions/s rate from verified useful turns, while the old token rate
    lives under the honest name ``productive_output_tokens_per_s``.  Server
    KV/expert residency stays unknown when telemetry samples are unknown.
    """
    from . import fairness
    run = doc.get("run") or {}
    measurements = doc.get("measurements") or []
    if not measurements:
        for s in doc.get("sessions") or []:
            measurements.extend(s.get("measurements") or [])
    included = [m for m in measurements
                if isinstance(m, dict) and not m.get("excluded_from_aggregates")]
    fair = fairness.fairness_summary(
        doc, power_series=doc.get("power_series"))
    _honest_useful_rates(doc, fair)
    honest_rate = fair.get("useful_completions_per_s")
    honest_reason = fair.get("useful_completions_per_s_reason")
    if honest_rate is None and honest_reason is None:
        honest_reason = "fairness summary unavailable"

    events, _ = fairness._events_measurements(doc)
    sessions = doc.get("sessions") or []

    def _rollup(ms: list[dict]) -> dict:
        """Group the same normalized measurement list (no summed wall time)."""
        prod = [m for m in ms if m.get("kind") == "productive"]
        comp = [m for m in ms if m.get("kind") == "compaction"]
        useful = sum(1 for m in prod if fairness.usefulness_of(
            m, events, sessions, doc)[0] == fairness.VERIFIED)
        prod_tokens = sum(m.get("completion_tokens") or 0 for m in prod)
        comp_tokens = sum(m.get("completion_tokens") or 0 for m in comp)
        return {
            "turns": len(ms),
            "productive_turns": len(prod),
            "compaction_turns": len(comp),
            "useful_completions_total": useful,
            "productive_completion_tokens": prod_tokens,
            "compaction_summary_tokens": comp_tokens,
            "mean_prompt_tokens": (
                sum(m["prompt_tokens"] for m in prod
                    if isinstance(m.get("prompt_tokens"), int))
                / max(1, sum(1 for m in prod
                             if isinstance(m.get("prompt_tokens"), int)))
                if any(isinstance(m.get("prompt_tokens"), int) for m in prod)
                else None),
        }

    by_block: dict[str, list[dict]] = {}
    by_category: dict[str, list[dict]] = {}
    by_c: dict[str, list[dict]] = {}
    for m in included:
        bkey = f"{m.get('agent_id')}:b{m.get('block')}:{m.get('block_id')}"
        by_block.setdefault(bkey, []).append(m)
        by_category.setdefault(str(m.get("category")), []).append(m)
        ckey = f"C{m.get('client_count') or 1}"
        by_c.setdefault(ckey, []).append(m)
    unknown_kv = sum(1 for m in measurements
                     if (m.get("telemetry") or {}).get("status") == "unknown")
    wall_s = fair.get("wall_s")
    out = {
        "wall_s": wall_s,
        "productive_turns": fair.get("productive_turns"),
        "compaction_turns": fair.get("compaction_turns"),
        "productive_completion_tokens": fair.get("productive_completion_tokens"),
        "compaction_summary_tokens": fair.get("compaction_summary_tokens"),
        "useful_completions_per_s": honest_rate,
        "productive_output_tokens_per_s": fair.get(
            "productive_output_tokens_per_s"),
        "all_tokens_per_s": (
            (fair.get("productive_completion_tokens", 0)
             + fair.get("compaction_summary_tokens", 0)) / wall_s
            if wall_s else None),
        "all_tokens_per_s_reason": (None if wall_s
                                    else "wall_s missing or zero"),
        "useful_completions_per_s_reason": honest_reason,
        "per_agent": fair.get("per_agent"),
        "per_block": {k: _rollup(v) for k, v in sorted(by_block.items())},
        "per_request": {"n": len(included),
                        "by_prompt_id": {str(m.get("prompt_id")): {
                            "agent_id": m.get("agent_id"),
                            "turn": m.get("turn"),
                            "kind": m.get("kind"),
                            "prompt_tokens": m.get("prompt_tokens"),
                            "completion_tokens": m.get("completion_tokens"),
                            "wall_ms": m.get("wall_ms"),
                            "quality_verified": m.get("quality_verified"),
                            "useful_turn": m.get("useful_turn")}
                            for m in included if m.get("prompt_id") is not None}},
        "per_category": {k: _rollup(v) for k, v in sorted(by_category.items())},
        "per_c": {k: _rollup(v) for k, v in sorted(by_c.items())},
        "excluded_measurements": len(measurements) - len(included),
        "telemetry_unknown_turns": unknown_kv,
        "server_kv_status": ("unknown" if unknown_kv == len(measurements) and measurements
                             else ("partial" if unknown_kv else "reported")),
        "server_kv_reason": ("no valid telemetry samples" if unknown_kv else None),
    }
    out.update(fair)
    out["useful_completions_per_s"] = honest_rate
    out["useful_completions_per_s_reason"] = honest_reason
    return out
