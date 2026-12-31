"""Run configuration. Defaults live here; a JSON file and CLI flags override."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .metrics import validate_conf

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass
class Config:
    # sampling
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int | None = 20
    seed: int | None = None          # set (with greedy) for repeatability mode
    greedy: bool = False             # temperature=0 override for tight A/B
    # explicit renderer/thinking request controls: merged into the request
    # body as `chat_template_kwargs` (e.g. {"enable_thinking": false});
    # None keeps the server's default body unchanged
    chat_template_kwargs: dict | None = None

    # single-stream
    warmup: int = 3                  # discarded runs per category
    runs_per_category: int = 20      # measured runs per category
    unique_nonce: bool = True        # defeat prefix cache (honest prefill)
    category_order: list[str] | None = None  # optional fixture execution order
    run_single_stream: bool = True

    # concurrency sweep
    # Stops at 8: past it the sweep costs a level's worth of time to answer a
    # question few people are asking of a single box. Add 16, 32, ... in a
    # --config file when the deployment actually runs that deep.
    concurrency_levels: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    concurrency_requests: int = 48   # completed requests per level
    run_concurrency: bool = True
    # Stufe A auto-scaling: when enabled, ``concurrency_levels`` is the base
    # sweep (conventionally [1, 2, 4]) and ``concurrency_scale_levels``
    # (conventionally [8, 12]) are tried only while scaling stays good.
    # After each completed level the scaling efficiency
    # ``aggregate_tps(level) / aggregate_tps(1)`` is compared against
    # ``concurrency_scale_min_efficiency``; below the threshold the sweep
    # stops instead of running the next level.  A level-1 baseline is
    # required, otherwise auto-scaling is inert.  Disabled by default so
    # existing configs keep running exactly ``concurrency_levels``.
    auto_concurrency_scale: bool = False
    concurrency_scale_levels: list[int] = field(default_factory=lambda: [8, 12])
    concurrency_scale_min_efficiency: float = 0.80

    # prompt-processing (prefill) sweep — depth in tokens, tiny decode
    run_prefill: bool = True
    prefill_depths: list[int] = field(default_factory=lambda: [2000, 8000, 16000, 32000, 64000])
    prefill_runs: int = 8
    prefill_warmup: int = 2
    prefill_max_tokens: int = 16     # keep decode tiny so TTFT is dominated by prefill
    prefill_ctx_margin: int = 256    # headroom (chat template/system tokens) when ctx-checking
    # Deliberate exception: send the byte-identical prefill prompt every pass,
    # to measure a warm prefix cache on purpose. Default False: the sweep is a
    # prompt-processing measurement and stays honest even with --no-unique-nonce,
    # which only decorates the decode corpus.
    prefill_cacheable: bool = False

    # multi-turn prefix-cache sweep (opt-in: it deliberately warms the cache,
    # and runs last so the nonce'd phases cannot inherit its prefixes)
    run_cache: bool = False
    cache_sessions: int = 4          # conversations, each on its own fresh long context
    cache_turns: int = 8             # turns per conversation (turn 1 is the cold seed)
    cache_seed_tokens: int = 4096    # context depth the follow-ups replay every turn
    cache_reply_max_tokens: int = 128  # tiny keeps turns cheap; ~512 models agent-length replies

    # run the concurrency sweep as simultaneous multi-turn conversations
    # (one session per level slot) instead of single-shot requests
    concurrency_multiturn: bool = False

    # context window: override the model's max context; if None it is auto-detected
    # from GET /v1/models (max_model_len). Depths that don't fit are skipped, not run.
    max_model_len: int | None = None

    # combined-score category weights (must cover the categories you run)
    weights: dict[str, float] = field(default_factory=lambda: {
        "code": 0.30, "reasoning": 0.20, "prose": 0.15, "json": 0.15,
        "file_edit": 0.10, "summarization": 0.10,
    })

    # repeatability / A/B
    conf: float = 0.95
    target_mde_pct: float = 1.0      # minimum detectable effect goal
    ab_max_pairs: int = 200          # ceiling for sequential run-to-confidence
    ab_min_pairs: int = 12
    # ABBA (``betterbench ab --abba``): exactly four blocks A1/B1/B2/A2, each
    # block one pass over the whole corpus, repeated ``abba_repetitions`` times
    # per block.  Order is fixed; interleaved paired A/B is untouched.
    abba_repetitions: int = 1
    # BBA-12: blockwise ABBA extension. 1 = current behavior (one cycle, no CI).
    # 2..3 = run up to N full A1/B1/B2/A2 cycles, stopping early only when the
    # pre-set t-confidence interval over per-cycle B-A differences is narrow enough.
    abba_max_cycles: int = 1
    # CI width threshold (percentage points) for abba_max_cycles > 1.
    # None => use target_mde_pct. MDE-Annahme (nicht hergeleitete Schranke): target_mde_pct
    # ist die kleinste operativ relevante Effektgroesse; CI breiter als MDE gilt als "unklar".
    # Annahme, Audit liess Schwelle offen.
    abba_ci_width_pct: float | None = None

    # misc
    timeout_s: float = 600.0
    reasoning_effort: str | None = None  # omit the field to keep the server default
    # Report detail (unified Stufe A + DS105): full = §1–§6 + native tables,
    # standard = §3+§4+§6, compact = §4 core rows only. Default is full (Owner
    # report pattern); standard/compact are explicit reductions.
    report_detail: str = "full"          # full | standard | compact
    # Client-machine system sampler (load/cpu/mem/swap/arc/io per phase).
    # Unified default: on, poll interval 1.0 s (Glimmer review: 0.5 s was the
    # old Stufe-A default; 1.0 s matches DS105/hardening and cuts sampler cost).
    system_sampling: bool = True         # client system sampler during the run
    system_sample_interval_s: float = 1.0  # poll interval (>= 0.1 s)
    # Optional client-local GPU pin for provenance snapshots (nvidia-smi
    # index). None = all client GPUs, honestly labelled "ungepinnt".
    client_gpu_indices: list[int] | None = None

    def effective_temp(self) -> float:
        return 0.0 if self.greedy else self.temperature

    def extra_body(self) -> dict | None:
        if self.chat_template_kwargs is None:
            return None
        if not isinstance(self.chat_template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be a JSON object or null")
        return {"chat_template_kwargs": dict(self.chat_template_kwargs)}

    def as_dict(self) -> dict:
        return asdict(self)

    def __post_init__(self) -> None:
        validate_conf(self.conf)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if path:
            data = json.loads(Path(path).read_text())
            for k, v in data.items():
                if not hasattr(cfg, k):
                    continue
                if k == "chat_template_kwargs" and v is not None and not isinstance(v, dict):
                    raise ValueError("chat_template_kwargs must be a JSON object or null")
                setattr(cfg, k, v)
            validate_conf(cfg.conf)
        return cfg
