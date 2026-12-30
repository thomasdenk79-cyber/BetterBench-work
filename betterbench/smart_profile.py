"""Smart-run tier profiles (BBA-2).

Profiles fix scope and output length before a smart-run measurement. They are
validated strictly (unknown keys and missing rationale are errors) and loaded
by this module — ``Config.load()`` is intentionally not changed because
existing configs depend on it.

The ple_io field declares the intended serve-side PLE-IO mode for the profile.
It controls the serve PLE mode only; the loader/read IO path is a separate
fact and must be proven independently (BBA-9 ``loader_path_violation`` must not
be dropped because ``ple_io`` says ``direct``). Per audit §2.3 (buffered
discipline), buffered is only for buffered-topic measurements; compact/standard/
full are solo reference profiles, so they default to "direct" (explicit
non-buffered serve mode). "ram" is also a valid non-buffered mode; the value
is a profile declaration, not an engine command line.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_PLE_IO = ("buffered", "direct", "ram")
REQUIRED_KEYS = (
    "stages",
    "output_tokens",
    "output_rationale",
    "categories",
    "replicates_min",
    "replicates_max",
    "request_timeout_s",
    "ple_io",
)


@dataclass(frozen=True)
class SmartProfile:
    stages: tuple[int, ...]
    output_tokens: int
    output_rationale: str
    categories: tuple[str, ...]
    replicates_min: int
    replicates_max: int
    request_timeout_s: float
    ple_io: str
    name: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "stages": list(self.stages),
            "output_tokens": self.output_tokens,
            "output_rationale": self.output_rationale,
            "categories": list(self.categories),
            "replicates_min": self.replicates_min,
            "replicates_max": self.replicates_max,
            "request_timeout_s": self.request_timeout_s,
            "ple_io": self.ple_io,
        }


def validate_profile(data: Any, *, source: str = "<profile>") -> list[str]:
    """Return a list of issues; empty list means the profile is valid."""
    issues: list[str] = []
    if not isinstance(data, dict):
        return [f"{source}: profile must be a JSON object, got {type(data).__name__}"]

    present = set(data.keys())
    required = set(REQUIRED_KEYS)
    for key in REQUIRED_KEYS:
        if key not in data:
            issues.append(f"{source}: missing required key: {key}")
    for key in sorted(present - required):
        issues.append(f"{source}: unknown key: {key}")

    # Validate only fields that are present; missing-key issues are already reported.
    if "stages" in data:
        issues.extend(_validate_stages(data["stages"], source))
    if "output_tokens" in data:
        issues.extend(_validate_positive_int("output_tokens", data["output_tokens"], source))
    if "output_rationale" in data:
        issues.extend(_validate_rationale(data["output_rationale"], source))
    if "categories" in data:
        issues.extend(_validate_categories(data["categories"], source))
    if "replicates_min" in data:
        issues.extend(_validate_positive_int("replicates_min", data["replicates_min"], source))
    if "replicates_max" in data:
        issues.extend(_validate_positive_int("replicates_max", data["replicates_max"], source))
    if "replicates_min" in data and "replicates_max" in data:
        rmin = data["replicates_min"]
        rmax = data["replicates_max"]
        if isinstance(rmin, int) and isinstance(rmax, int) and not isinstance(rmin, bool) and not isinstance(rmax, bool):
            if rmin > rmax:
                issues.append(
                    f"{source}: replicates_min ({rmin}) must be <= replicates_max ({rmax})")
    if "request_timeout_s" in data:
        # Uncalibrated assumption values (compact/standard/full: 600/900/1200 s)
        # were set before BBA-5 calibration; BBA-5 will enforce
        # request_timeout_s >= 2x longest expected TTFT (audit BBA-5, 80/74 tok/s
        # assumptions). Do not retune values here without BBA-5 evidence.
        issues.extend(_validate_positive_number("request_timeout_s", data["request_timeout_s"], source))
    if "ple_io" in data:
        issues.extend(_validate_ple_io(data["ple_io"], source))
    return issues


def _validate_stages(value: Any, source: str) -> list[str]:
    if not isinstance(value, list) or not value:
        return [f"{source}: stages must be a non-empty list of positive integers"]
    issues: list[str] = []
    for i, item in enumerate(value):
        if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
            issues.append(f"{source}: stages[{i}] must be a positive integer, got {item!r}")
    ints = [item for item in value if isinstance(item, int) and not isinstance(item, bool)]
    if len(ints) == len(value) and ints != sorted(ints):
        issues.append(f"{source}: stages must be strictly ascending, got {value!r}")
    if len(ints) == len(value) and len(set(ints)) != len(ints):
        issues.append(f"{source}: stages must not contain duplicates, got {value!r}")
    return issues


def _validate_positive_int(name: str, value: Any, source: str) -> list[str]:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        return [f"{source}: {name} must be a positive integer, got {value!r}"]
    return []


def _validate_positive_number(name: str, value: Any, source: str) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return [f"{source}: {name} must be a positive number, got {value!r}"]
    return []


def _validate_rationale(value: Any, source: str) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return [f"{source}: output_rationale must be a non-empty string"]
    return []


def _validate_categories(value: Any, source: str) -> list[str]:
    if not isinstance(value, list) or not value:
        return [f"{source}: categories must be a non-empty list of strings"]
    issues: list[str] = []
    for i, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            issues.append(f"{source}: categories[{i}] must be a non-empty string, got {item!r}")
    return issues


def _validate_ple_io(value: Any, source: str) -> list[str]:
    if not isinstance(value, str) or value not in ALLOWED_PLE_IO:
        allowed = ", ".join(ALLOWED_PLE_IO)
        return [f"{source}: ple_io must be one of ({allowed}), got {value!r}"]
    return []


def load_profile_data(data: Any, *, source: str = "<profile>", name: str = "") -> SmartProfile:
    """Validate mapping data and return a SmartProfile, or raise ValueError."""
    issues = validate_profile(data, source=source)
    if issues:
        raise ValueError("invalid smart profile:\n" + "\n".join(f"- {i}" for i in issues))
    return SmartProfile(
        stages=tuple(data["stages"]),
        output_tokens=data["output_tokens"],
        output_rationale=data["output_rationale"].strip(),
        categories=tuple(data["categories"]),
        replicates_min=data["replicates_min"],
        replicates_max=data["replicates_max"],
        request_timeout_s=float(data["request_timeout_s"]),
        ple_io=data["ple_io"],
        name=name,
    )


def load_profile(path: str | Path) -> SmartProfile:
    """Load and strictly validate a smart-run profile JSON file."""
    p = Path(path)
    data = json.loads(p.read_text())
    return load_profile_data(data, source=str(p), name=p.stem)
