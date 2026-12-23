#!/usr/bin/env python3
"""InferRSI Executable Frozen Harness.

Enforces disciplined, reproducible recursive self-improvement loops for AFD:
  1. Frozen Task Spec (JSON or YAML; zero external dependencies required via
     stdlib YAML subset parser, with transparent PyYAML support if installed).
  2. PreFlightContractChecker: fail-fast validation of mandatory environment and
     launch contracts before allocating accelerator time.
  3. 3-State Evaluation Oracle (`PASS`, `FAIL`, `INCONCLUSIVE`):
       - Hard Quality Oracle veto (any smoke/accuracy failure -> `FAIL`).
       - Never zero-fill missing/null/NaN metrics (`INCONCLUSIVE`).
       - Non-zero error rate -> `FAIL`.
       - Exact paired AB/BA non-parametric sign-test CI (`paired_sign_test_ci`).
  4. Append-only JSONL `ExperimentLedger` with mandatory `revisit_when`
     condition on every rejected, inconclusive, or tradeoff experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import yaml as _pyyaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _pyyaml = None


# ---------------------------------------------------------------------------
# Minimal Stdlib YAML Subset Parser (Zero External Pip Dependencies)
# ---------------------------------------------------------------------------


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_inline_csv(inner: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    for ch in inner:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            return json.loads(s)
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in _split_inline_csv(inner)]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for pair in _split_inline_csv(inner):
            if ":" not in pair:
                raise ValueError(f"Malformed inline YAML mapping item: {pair!r}")
            k, v = pair.split(":", 1)
            out[str(_parse_yaml_scalar(k))] = _parse_yaml_scalar(v)
        return out
    try:
        return int(s)
    except ValueError:
        pass
    try:
        val = float(s)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    return s


def _split_yaml_key_val(text: str) -> tuple[str, str]:
    in_single = False
    in_double = False
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(text) or text[idx + 1].isspace():
                return text[:idx].strip(), text[idx + 1 :].strip()
    raise ValueError(f"Expected 'key: value' in YAML line: {text!r}")


def parse_yaml_subset(text: str) -> Any:
    """Parse a clean subset of YAML (mappings, sequences, inline collections, scalars)
    using only Python stdlib so the harness runs with zero pip dependencies.
    """
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(stripped)

    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        if cleaned.strip() in ("---", "..."):
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    if not lines:
        return {}

    def _parse_block(index: int, min_indent: int) -> tuple[Any, int]:
        indent, content = lines[index]
        if content.startswith("- ") or content == "-":
            items: list[Any] = []
            while index < len(lines):
                cur_indent, cur_text = lines[index]
                if cur_indent < min_indent:
                    break
                if cur_indent != indent or not (cur_text.startswith("- ") or cur_text == "-"):
                    break
                rest = cur_text[1:].strip()
                if not rest:
                    index += 1
                    if index < len(lines) and lines[index][0] > cur_indent:
                        val, index = _parse_block(index, lines[index][0])
                        items.append(val)
                    else:
                        items.append(None)
                else:
                    # Check if inline mapping item on same line: `- key: val`
                    is_inline_map = False
                    if not (rest.startswith('"') or rest.startswith("'") or rest.startswith("[") or rest.startswith("{")):
                        try:
                            k_str, v_str = _split_yaml_key_val(rest)
                            is_inline_map = True
                        except ValueError:
                            is_inline_map = False
                    if is_inline_map:
                        item_map: dict[str, Any] = {}
                        key = str(_parse_yaml_scalar(k_str))
                        index += 1
                        if v_str:
                            item_map[key] = _parse_yaml_scalar(v_str)
                        elif index < len(lines) and lines[index][0] > cur_indent + 2:
                            item_map[key], index = _parse_block(index, lines[index][0])
                        else:
                            item_map[key] = None
                        # Consume continuation keys belonging to this list-item mapping
                        if index < len(lines) and lines[index][0] > cur_indent:
                            child_indent = lines[index][0]
                            if not (lines[index][1].startswith("- ") or lines[index][1] == "-"):
                                extra, index = _parse_block(index, child_indent)
                                if isinstance(extra, dict):
                                    item_map.update(extra)
                        items.append(item_map)
                    else:
                        items.append(_parse_yaml_scalar(rest))
                        index += 1
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(lines):
            cur_indent, cur_text = lines[index]
            if cur_indent < min_indent:
                break
            if cur_indent != indent:
                break
            if cur_text.startswith("- ") or cur_text == "-":
                break
            k_str, v_str = _split_yaml_key_val(cur_text)
            key = str(_parse_yaml_scalar(k_str))
            index += 1
            if v_str:
                mapping[key] = _parse_yaml_scalar(v_str)
            else:
                if index < len(lines) and lines[index][0] > cur_indent:
                    val, index = _parse_block(index, lines[index][0])
                    mapping[key] = val
                else:
                    mapping[key] = None
        return mapping, index

    parsed, _ = _parse_block(0, lines[0][0])
    return parsed


# ---------------------------------------------------------------------------
# Frozen Task Spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """Immutable frozen evaluation specification for an RSI optimization task."""

    task_id: str
    description: str
    primary_metric: str
    higher_is_better: bool = True
    min_improvement_pct: float = 1.0
    max_regression_pct: float = 0.0
    max_error_rate: float = 0.0
    alpha: float = 0.05
    min_paired_trials: int = 6
    required_metrics: tuple[str, ...] = ()
    quality_oracle: Mapping[str, Any] = field(default_factory=dict)
    guardrails: Mapping[str, Any] = field(default_factory=dict)
    preflight_contracts: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)
    spec_hash: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskSpec":
        if not isinstance(data, Mapping):
            raise ValueError("TaskSpec payload must be a mapping")
        task_id = str(data.get("task_id", "")).strip()
        if not task_id:
            raise ValueError("TaskSpec requires a non-empty 'task_id'")
        primary_metric = str(data.get("primary_metric", "")).strip()
        if not primary_metric:
            raise ValueError("TaskSpec requires a non-empty 'primary_metric'")

        direction = str(data.get("direction", "higher_is_better")).strip().lower()
        if direction in ("higher_is_better", "maximize", "max", "up"):
            higher_is_better = True
        elif direction in ("lower_is_better", "minimize", "min", "down"):
            higher_is_better = False
        else:
            raise ValueError(f"Unsupported metric direction: {direction!r}")

        req_metrics = tuple(str(m) for m in data.get("required_metrics", ()) or ())
        if primary_metric not in req_metrics:
            req_metrics = (primary_metric,) + req_metrics

        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        spec_hash = hashlib.sha256(canonical).hexdigest()

        return cls(
            task_id=task_id,
            description=str(data.get("description", "")),
            primary_metric=primary_metric,
            higher_is_better=higher_is_better,
            min_improvement_pct=float(data.get("min_improvement_pct", 1.0)),
            max_regression_pct=float(data.get("max_regression_pct", 0.0)),
            max_error_rate=float(data.get("max_error_rate", 0.0)),
            alpha=float(data.get("alpha", 0.05)),
            min_paired_trials=int(data.get("min_paired_trials", 6)),
            required_metrics=req_metrics,
            quality_oracle=dict(data.get("quality_oracle", {}) or {}),
            guardrails=dict(data.get("guardrails", {}) or {}),
            preflight_contracts=dict(data.get("preflight_contracts", {}) or {}),
            raw=dict(data),
            spec_hash=spec_hash,
        )


def load_task_spec(path: str | Path, *, force_stdlib_yaml: bool = False) -> TaskSpec:
    """Load a frozen JSON or YAML task spec from disk."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    elif _pyyaml is not None and not force_stdlib_yaml:
        data = _pyyaml.safe_load(text)
    else:
        data = parse_yaml_subset(text)
    if not isinstance(data, Mapping):
        raise ValueError(f"Task spec in {p} must deserialize to a mapping")
    return TaskSpec.from_dict(data)


# ---------------------------------------------------------------------------
# PreFlightContractChecker (Fail-Fast Before Any Accelerator Run)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractViolation:
    """Single actionable pre-flight environment/launch contract failure."""

    contract: str
    env_var: str
    expected: str
    actual: str | None
    remediation: str


@dataclass(frozen=True)
class PreFlightReport:
    """Aggregate result of pre-flight contract verification."""

    ok: bool
    violations: tuple[ContractViolation, ...]
    checked_contracts: tuple[str, ...]

    def format_error(self) -> str:
        lines = [
            f"Pre-flight contract check FAILED ({len(self.violations)} violation(s) "
            f"across {len(self.checked_contracts)} contract(s)):"
        ]
        for v in self.violations:
            lines.append(
                f"  - [{v.contract}] {v.env_var}: expected={v.expected!r}, "
                f"actual={v.actual!r}. Remediation: {v.remediation}"
            )
        return "\n".join(lines)


class PreFlightContractError(RuntimeError):
    """Raised when mandatory runtime/launch environment contracts are violated."""

    def __init__(self, report: PreFlightReport) -> None:
        self.report = report
        super().__init__(report.format_error())


class PreFlightContractChecker:
    """Validates mandatory launch and environment contracts before running trials.

    Built-in AFD contracts:
      - `pd_mode`: requires `ENABLE_MOONCAKE_KV=1`
      - `disaggregated_kv_disabled`: requires `ENABLE_DFKV=0`
      - `nvls_workaround`: requires `NCCL_NVLS_ENABLE=0` (and any extra flags
        declared under `nvls_required_comm_flags`)
    Plus declarative `required_env` and `forbidden_env` maps from the TaskSpec.
    """

    DEFAULT_NVLS_COMM_FLAGS: Mapping[str, str] = {
        "NCCL_NVLS_ENABLE": "0",
    }

    def check(
        self,
        env: Mapping[str, str] | None = None,
        *,
        contracts: Mapping[str, Any] | None = None,
        spec: TaskSpec | None = None,
    ) -> PreFlightReport:
        env_map = dict(os.environ) if env is None else {str(k): str(v) for k, v in env.items()}
        cfg: dict[str, Any] = {}
        if spec is not None:
            cfg.update(spec.preflight_contracts)
        if contracts is not None:
            cfg.update(contracts)

        violations: list[ContractViolation] = []
        checked: list[str] = []

        # 1. pd_mode -> requires ENABLE_MOONCAKE_KV=1
        if bool(cfg.get("pd_mode", False)):
            checked.append("pd_mode")
            actual = env_map.get("ENABLE_MOONCAKE_KV")
            if actual != "1":
                violations.append(
                    ContractViolation(
                        contract="pd_mode",
                        env_var="ENABLE_MOONCAKE_KV",
                        expected="1",
                        actual=actual,
                        remediation=(
                            "Export ENABLE_MOONCAKE_KV=1 before launching prefill-decode "
                            "disaggregated serving to prevent silent KV transfer fallback."
                        ),
                    )
                )

        # 2. disaggregated_kv_disabled -> requires ENABLE_DFKV=0
        if bool(cfg.get("disaggregated_kv_disabled", False)):
            checked.append("disaggregated_kv_disabled")
            actual = env_map.get("ENABLE_DFKV")
            if actual != "0":
                violations.append(
                    ContractViolation(
                        contract="disaggregated_kv_disabled",
                        env_var="ENABLE_DFKV",
                        expected="0",
                        actual=actual,
                        remediation=(
                            "Export ENABLE_DFKV=0 when running with disaggregated KV cache disabled "
                            "to ensure clean baseline isolation."
                        ),
                    )
                )

        # 3. nvls_workaround -> checks required communication flags
        if bool(cfg.get("nvls_workaround", False)):
            checked.append("nvls_workaround")
            comm_flags = dict(self.DEFAULT_NVLS_COMM_FLAGS)
            extra_flags = cfg.get("nvls_required_comm_flags")
            if isinstance(extra_flags, Mapping):
                for k, v in extra_flags.items():
                    comm_flags[str(k)] = str(v)
            for var, expected in sorted(comm_flags.items()):
                actual = env_map.get(var)
                if actual != expected:
                    violations.append(
                        ContractViolation(
                            contract="nvls_workaround",
                            env_var=var,
                            expected=expected,
                            actual=actual,
                            remediation=(
                                f"Export {var}={expected} as required by the collective "
                                "communication workaround contract."
                            ),
                        )
                    )

        # 4. Generic spec-driven required_env
        req_env = cfg.get("required_env")
        if isinstance(req_env, Mapping) and req_env:
            checked.append("required_env")
            for var, expected in sorted(req_env.items()):
                exp_str = str(expected)
                actual = env_map.get(str(var))
                if actual != exp_str:
                    violations.append(
                        ContractViolation(
                            contract="required_env",
                            env_var=str(var),
                            expected=exp_str,
                            actual=actual,
                            remediation=f"Set {var}={exp_str} in the launch environment.",
                        )
                    )

        # 5. Generic spec-driven forbidden_env
        forb_env = cfg.get("forbidden_env")
        if isinstance(forb_env, Sequence) and not isinstance(forb_env, (str, bytes)) and forb_env:
            checked.append("forbidden_env")
            for var in forb_env:
                var_s = str(var)
                if var_s in env_map and env_map[var_s] != "":
                    violations.append(
                        ContractViolation(
                            contract="forbidden_env",
                            env_var=var_s,
                            expected="<unset>",
                            actual=env_map[var_s],
                            remediation=f"Unset {var_s} before launching the benchmark run.",
                        )
                    )

        return PreFlightReport(
            ok=len(violations) == 0,
            violations=tuple(violations),
            checked_contracts=tuple(checked),
        )

    def check_or_raise(
        self,
        env: Mapping[str, str] | None = None,
        *,
        contracts: Mapping[str, Any] | None = None,
        spec: TaskSpec | None = None,
    ) -> PreFlightReport:
        report = self.check(env=env, contracts=contracts, spec=spec)
        if not report.ok:
            raise PreFlightContractError(report)
        return report


# ---------------------------------------------------------------------------
# 3-State Verdict & Paired AB/BA Non-Parametric Sign-Test CI
# ---------------------------------------------------------------------------


class Verdict(str, Enum):
    """3-state evaluation outcome."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class SignTestResult:
    """Exact paired AB/BA non-parametric sign-test and median CI result."""

    n_pairs: int
    wins: int
    losses: int
    ties: int
    median_effect_pct: float | None
    ci_low_pct: float | None
    ci_high_pct: float | None
    ci_coverage: float | None
    p_value_two_sided: float | None
    threshold_pct: float
    within_noise: bool
    verdict: Verdict
    reason: str


def _is_valid_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def paired_sign_test_ci(
    baseline_samples: Sequence[float | None],
    candidate_samples: Sequence[float | None],
    *,
    higher_is_better: bool = True,
    threshold_pct: float = 0.0,
    alpha: float = 0.05,
    min_pairs: int = 6,
) -> SignTestResult:
    """Exact paired AB/BA non-parametric sign test and order-statistic median CI.

    Each pair `(b_i, c_i)` is converted to a signed relative improvement percentage
    (positive = candidate improved over baseline):
      - `higher_is_better=True`:  `(c_i - b_i) / abs(b_i) * 100`
      - `higher_is_better=False`: `(b_i - c_i) / abs(b_i) * 100`

    Confidence interval construction:
      Let `d_(1) <= ... <= d_(n)` be the sorted paired effects. Under `Binomial(n, 0.5)`,
      choose the largest `k >= 0` with `P(X <= k) = sum_{j=0..k} C(n, j) / 2^n <= alpha / 2`.
      The exact `(1 - 2 * P(X <= k))` confidence interval for the median paired effect is
      `[d_(k+1), d_(n-k)]` (0-indexed: `[sorted_d[k], sorted_d[n - 1 - k]]`).

    Decision rule:
      - If data is missing/NaN, lengths mismatch, or `n < min_pairs` (or no exact
        `(1 - alpha)` CI exists): `Verdict.INCONCLUSIVE` (`within_noise=True`).
      - If `ci_low_pct > threshold_pct`: candidate reliably exceeds threshold -> `Verdict.PASS`.
      - If `ci_high_pct < 0.0` (strict regression below zero): `Verdict.FAIL`.
      - Otherwise (CI crosses `threshold_pct` or `[0, threshold_pct]`): `Verdict.INCONCLUSIVE`
        with `within_noise=True`.
    """
    if len(baseline_samples) != len(candidate_samples):
        return SignTestResult(
            n_pairs=0,
            wins=0,
            losses=0,
            ties=0,
            median_effect_pct=None,
            ci_low_pct=None,
            ci_high_pct=None,
            ci_coverage=None,
            p_value_two_sided=None,
            threshold_pct=threshold_pct,
            within_noise=True,
            verdict=Verdict.INCONCLUSIVE,
            reason="mismatched_pair_lengths",
        )

    n = len(baseline_samples)
    if n == 0:
        return SignTestResult(
            n_pairs=0,
            wins=0,
            losses=0,
            ties=0,
            median_effect_pct=None,
            ci_low_pct=None,
            ci_high_pct=None,
            ci_coverage=None,
            p_value_two_sided=None,
            threshold_pct=threshold_pct,
            within_noise=True,
            verdict=Verdict.INCONCLUSIVE,
            reason="empty_pairs",
        )

    effects: list[float] = []
    for idx, (b, c) in enumerate(zip(baseline_samples, candidate_samples)):
        if not _is_valid_number(b) or not _is_valid_number(c):
            return SignTestResult(
                n_pairs=n,
                wins=0,
                losses=0,
                ties=0,
                median_effect_pct=None,
                ci_low_pct=None,
                ci_high_pct=None,
                ci_coverage=None,
                p_value_two_sided=None,
                threshold_pct=threshold_pct,
                within_noise=True,
                verdict=Verdict.INCONCLUSIVE,
                reason=f"missing_or_invalid_sample_at_index_{idx}",
            )
        bf = float(b)  # type: ignore[arg-type]
        cf = float(c)  # type: ignore[arg-type]
        if bf == 0.0:
            return SignTestResult(
                n_pairs=n,
                wins=0,
                losses=0,
                ties=0,
                median_effect_pct=None,
                ci_low_pct=None,
                ci_high_pct=None,
                ci_coverage=None,
                p_value_two_sided=None,
                threshold_pct=threshold_pct,
                within_noise=True,
                verdict=Verdict.INCONCLUSIVE,
                reason=f"zero_baseline_at_index_{idx}",
            )
        eff = ((cf - bf) / abs(bf) * 100.0) if higher_is_better else ((bf - cf) / abs(bf) * 100.0)
        effects.append(eff)

    wins = sum(1 for e in effects if e > threshold_pct)
    losses = sum(1 for e in effects if e < threshold_pct)
    ties = n - wins - losses
    sorted_e = sorted(effects)
    median_eff = float(statistics.median(sorted_e))

    # Exact two-sided sign-test p-value on non-tied pairs around threshold_pct.
    n_eff = wins + losses
    if n_eff == 0:
        p_two_sided = 1.0
    else:
        tail_k = min(wins, losses)
        tail_prob = sum(math.comb(n_eff, j) for j in range(0, tail_k + 1)) / (2.0**n_eff)
        p_two_sided = min(1.0, 2.0 * tail_prob)

    if n < min_pairs:
        return SignTestResult(
            n_pairs=n,
            wins=wins,
            losses=losses,
            ties=ties,
            median_effect_pct=median_eff,
            ci_low_pct=None,
            ci_high_pct=None,
            ci_coverage=None,
            p_value_two_sided=p_two_sided,
            threshold_pct=threshold_pct,
            within_noise=True,
            verdict=Verdict.INCONCLUSIVE,
            reason=f"insufficient_pairs(n={n}<min_pairs={min_pairs})",
        )

    # Exact order-statistic confidence interval for median under Binomial(n, 0.5).
    denom = float(2**n)
    half_alpha = alpha / 2.0
    cum = 0.0
    chosen_k: int | None = None
    chosen_tail = 0.0
    for k in range(0, n // 2):
        cum += math.comb(n, k) / denom
        if cum <= half_alpha:
            chosen_k = k
            chosen_tail = cum
        else:
            break

    if chosen_k is None:
        return SignTestResult(
            n_pairs=n,
            wins=wins,
            losses=losses,
            ties=ties,
            median_effect_pct=median_eff,
            ci_low_pct=None,
            ci_high_pct=None,
            ci_coverage=None,
            p_value_two_sided=p_two_sided,
            threshold_pct=threshold_pct,
            within_noise=True,
            verdict=Verdict.INCONCLUSIVE,
            reason=f"insufficient_power_for_alpha({alpha})",
        )

    ci_low = sorted_e[chosen_k]
    ci_high = sorted_e[n - 1 - chosen_k]
    coverage = 1.0 - 2.0 * chosen_tail

    if ci_low > threshold_pct:
        return SignTestResult(
            n_pairs=n,
            wins=wins,
            losses=losses,
            ties=ties,
            median_effect_pct=median_eff,
            ci_low_pct=ci_low,
            ci_high_pct=ci_high,
            ci_coverage=coverage,
            p_value_two_sided=p_two_sided,
            threshold_pct=threshold_pct,
            within_noise=False,
            verdict=Verdict.PASS,
            reason="significant_improvement",
        )

    if ci_high < 0.0:
        return SignTestResult(
            n_pairs=n,
            wins=wins,
            losses=losses,
            ties=ties,
            median_effect_pct=median_eff,
            ci_low_pct=ci_low,
            ci_high_pct=ci_high,
            ci_coverage=coverage,
            p_value_two_sided=p_two_sided,
            threshold_pct=threshold_pct,
            within_noise=False,
            verdict=Verdict.FAIL,
            reason="significant_regression",
        )

    return SignTestResult(
        n_pairs=n,
        wins=wins,
        losses=losses,
        ties=ties,
        median_effect_pct=median_eff,
        ci_low_pct=ci_low,
        ci_high_pct=ci_high,
        ci_coverage=coverage,
        p_value_two_sided=p_two_sided,
        threshold_pct=threshold_pct,
        within_noise=True,
        verdict=Verdict.INCONCLUSIVE,
        reason="within_noise",
    )


@dataclass(frozen=True)
class EvaluationResult:
    """Structured output of `evaluate_candidate`."""

    verdict: Verdict
    reason: str
    primary_metric: str
    baseline_value: float | None
    candidate_value: float | None
    delta_pct: float | None
    improvement_pct: float | None
    quality_passed: bool | None
    sign_test: SignTestResult | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


def _check_quality_oracle(
    candidate: Mapping[str, Any], spec: TaskSpec
) -> tuple[bool | None, str]:
    """Evaluate hard quality oracle gates.

    Returns:
      - `(False, reason)` -> Hard Quality Oracle veto -> immediate `Verdict.FAIL`
      - `(None, reason)` -> Quality check missing/unreported -> `Verdict.INCONCLUSIVE`
      - `(True, "ok")` -> All quality gates passed
    """
    bool_gates = ("quality_pass", "smoke_passed", "accuracy_passed", "correctness_ok")
    seen_any = False
    for gate in bool_gates:
        if gate in candidate:
            val = candidate[gate]
            if val is None:
                return None, f"missing_quality_gate:{gate}"
            seen_any = True
            if not bool(val):
                return False, f"quality_oracle_veto:{gate}=False"

    quality_checks = candidate.get("quality_checks")
    if isinstance(quality_checks, Mapping) and quality_checks:
        seen_any = True
        for name, ok in sorted(quality_checks.items()):
            if ok is None:
                return None, f"missing_quality_check:{name}"
            if not bool(ok):
                return False, f"quality_oracle_veto:{name}=False"

    min_acc = spec.quality_oracle.get("min_accuracy")
    if min_acc is not None:
        acc_key = str(spec.quality_oracle.get("accuracy_metric", "accuracy"))
        acc_val = candidate.get(acc_key)
        if not _is_valid_number(acc_val):
            return None, f"missing_quality_metric:{acc_key}"
        seen_any = True
        if float(acc_val) < float(min_acc):  # type: ignore[arg-type]
            return (
                False,
                f"quality_oracle_veto:{acc_key}={acc_val}<min_accuracy={min_acc}",
            )

    req_gates = spec.quality_oracle.get("required_gates", ()) or ()
    for gate in req_gates:
        gate_s = str(gate)
        val = None
        if isinstance(quality_checks, Mapping) and gate_s in quality_checks:
            val = quality_checks[gate_s]
        elif gate_s in candidate:
            val = candidate[gate_s]
        if val is None:
            return None, f"missing_required_quality_gate:{gate_s}"
        seen_any = True
        if not bool(val):
            return False, f"quality_oracle_veto:{gate_s}=False"

    if not seen_any and bool(spec.quality_oracle.get("require_explicit_pass", True)):
        return None, "missing_quality_oracle"

    return True, "ok"


def evaluate_candidate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    spec: TaskSpec,
) -> EvaluationResult:
    """Evaluate a candidate run against baseline under a frozen `TaskSpec`.

    Precedence:
      1. Hard Quality Oracle veto -> `FAIL` regardless of any speedup.
      2. Non-zero `error_rate` (above `spec.max_error_rate`) -> `FAIL`.
      3. Missing / null / NaN required metrics or quality status -> `INCONCLUSIVE`
         (NEVER zero-fills missing data).
      4. Secondary guardrails (if declared in `spec.guardrails`) -> `FAIL` on breach.
      5. Paired AB/BA sign-test CI (if paired samples are present) -> `PASS` /
         `FAIL` / `INCONCLUSIVE` (`within_noise`).
      6. Point-estimate improvement vs `spec.min_improvement_pct` -> `PASS` /
         `FAIL` / `INCONCLUSIVE` (`within_noise`).
    """
    metric = spec.primary_metric

    # 1. Hard Quality Oracle check first — quality veto ALWAYS yields FAIL.
    quality_ok, quality_reason = _check_quality_oracle(candidate, spec)
    if quality_ok is False:
        return EvaluationResult(
            verdict=Verdict.FAIL,
            reason=quality_reason,
            primary_metric=metric,
            baseline_value=float(baseline[metric]) if _is_valid_number(baseline.get(metric)) else None,
            candidate_value=float(candidate[metric]) if _is_valid_number(candidate.get(metric)) else None,
            delta_pct=None,
            improvement_pct=None,
            quality_passed=False,
        )

    # 2. Error rate check (fail on error_rate > max_error_rate; inconclusive if explicitly null).
    if "error_rate" in candidate:
        err = candidate.get("error_rate")
        if not _is_valid_number(err):
            return EvaluationResult(
                verdict=Verdict.INCONCLUSIVE,
                reason="missing_or_invalid_metric:error_rate",
                primary_metric=metric,
                baseline_value=None,
                candidate_value=None,
                delta_pct=None,
                improvement_pct=None,
                quality_passed=quality_ok,
            )
        if float(err) > spec.max_error_rate:  # type: ignore[arg-type]
            return EvaluationResult(
                verdict=Verdict.FAIL,
                reason=f"error_rate_exceeded:{float(err):.6g}>{spec.max_error_rate:.6g}",
                primary_metric=metric,
                baseline_value=float(baseline[metric]) if _is_valid_number(baseline.get(metric)) else None,
                candidate_value=float(candidate[metric]) if _is_valid_number(candidate.get(metric)) else None,
                delta_pct=None,
                improvement_pct=None,
                quality_passed=quality_ok,
            )

    if quality_ok is None:
        return EvaluationResult(
            verdict=Verdict.INCONCLUSIVE,
            reason=quality_reason,
            primary_metric=metric,
            baseline_value=float(baseline[metric]) if _is_valid_number(baseline.get(metric)) else None,
            candidate_value=float(candidate[metric]) if _is_valid_number(candidate.get(metric)) else None,
            delta_pct=None,
            improvement_pct=None,
            quality_passed=None,
        )

    # 3. Validate all required metrics exist and are finite (NEVER zero-fill).
    for req in spec.required_metrics:
        if not _is_valid_number(baseline.get(req)):
            return EvaluationResult(
                verdict=Verdict.INCONCLUSIVE,
                reason=f"missing_or_invalid_baseline_metric:{req}",
                primary_metric=metric,
                baseline_value=None,
                candidate_value=float(candidate[metric]) if _is_valid_number(candidate.get(metric)) else None,
                delta_pct=None,
                improvement_pct=None,
                quality_passed=True,
            )
        if not _is_valid_number(candidate.get(req)):
            return EvaluationResult(
                verdict=Verdict.INCONCLUSIVE,
                reason=f"missing_or_invalid_candidate_metric:{req}",
                primary_metric=metric,
                baseline_value=float(baseline[metric]),
                candidate_value=None,
                delta_pct=None,
                improvement_pct=None,
                quality_passed=True,
            )

    base_val = float(baseline[metric])
    cand_val = float(candidate[metric])
    if base_val == 0.0:
        return EvaluationResult(
            verdict=Verdict.INCONCLUSIVE,
            reason=f"zero_baseline_metric:{metric}",
            primary_metric=metric,
            baseline_value=base_val,
            candidate_value=cand_val,
            delta_pct=None,
            improvement_pct=None,
            quality_passed=True,
        )

    delta_pct = (cand_val - base_val) / abs(base_val) * 100.0
    improvement_pct = delta_pct if spec.higher_is_better else -delta_pct

    # 4. Optional secondary guardrails (e.g., max p99 latency regression).
    for g_metric, g_rule in spec.guardrails.items():
        if not isinstance(g_rule, Mapping):
            continue
        b_g = baseline.get(g_metric)
        c_g = candidate.get(g_metric)
        if not _is_valid_number(b_g) or not _is_valid_number(c_g):
            return EvaluationResult(
                verdict=Verdict.INCONCLUSIVE,
                reason=f"missing_or_invalid_guardrail_metric:{g_metric}",
                primary_metric=metric,
                baseline_value=base_val,
                candidate_value=cand_val,
                delta_pct=delta_pct,
                improvement_pct=improvement_pct,
                quality_passed=True,
            )
        b_gf = float(b_g)  # type: ignore[arg-type]
        c_gf = float(c_g)  # type: ignore[arg-type]
        if "max_value" in g_rule and c_gf > float(g_rule["max_value"]):
            return EvaluationResult(
                verdict=Verdict.FAIL,
                reason=f"guardrail_breached:{g_metric}={c_gf}>max_value={g_rule['max_value']}",
                primary_metric=metric,
                baseline_value=base_val,
                candidate_value=cand_val,
                delta_pct=delta_pct,
                improvement_pct=improvement_pct,
                quality_passed=True,
            )
        if "max_regression_pct" in g_rule and b_gf != 0.0:
            g_dir = str(g_rule.get("direction", "lower_is_better")).lower()
            raw_chg = (c_gf - b_gf) / abs(b_gf) * 100.0
            reg_pct = raw_chg if g_dir in ("lower_is_better", "minimize", "min") else -raw_chg
            if reg_pct > float(g_rule["max_regression_pct"]):
                return EvaluationResult(
                    verdict=Verdict.FAIL,
                    reason=(
                        f"guardrail_regression:{g_metric}_regressed_{reg_pct:.2f}%"
                        f">limit_{float(g_rule['max_regression_pct']):.2f}%"
                    ),
                    primary_metric=metric,
                    baseline_value=base_val,
                    candidate_value=cand_val,
                    delta_pct=delta_pct,
                    improvement_pct=improvement_pct,
                    quality_passed=True,
                )

    # 5. Paired AB/BA statistical sign-test CI when paired samples are supplied.
    b_samples = baseline.get("paired_samples") or baseline.get(f"{metric}_samples")
    c_samples = candidate.get("paired_samples") or candidate.get(f"{metric}_samples")
    if b_samples is not None or c_samples is not None:
        if b_samples is None or c_samples is None:
            return EvaluationResult(
                verdict=Verdict.INCONCLUSIVE,
                reason="missing_paired_samples_on_one_side",
                primary_metric=metric,
                baseline_value=base_val,
                candidate_value=cand_val,
                delta_pct=delta_pct,
                improvement_pct=improvement_pct,
                quality_passed=True,
            )
        st = paired_sign_test_ci(
            b_samples,
            c_samples,
            higher_is_better=spec.higher_is_better,
            threshold_pct=spec.min_improvement_pct,
            alpha=spec.alpha,
            min_pairs=spec.min_paired_trials,
        )
        return EvaluationResult(
            verdict=st.verdict,
            reason=st.reason,
            primary_metric=metric,
            baseline_value=base_val,
            candidate_value=cand_val,
            delta_pct=delta_pct,
            improvement_pct=improvement_pct,
            quality_passed=True,
            sign_test=st,
        )

    # 6. Point-estimate decision rule when paired samples are not supplied.
    if improvement_pct >= spec.min_improvement_pct:
        return EvaluationResult(
            verdict=Verdict.PASS,
            reason="meets_improvement_threshold",
            primary_metric=metric,
            baseline_value=base_val,
            candidate_value=cand_val,
            delta_pct=delta_pct,
            improvement_pct=improvement_pct,
            quality_passed=True,
        )
    if improvement_pct < -abs(spec.max_regression_pct):
        return EvaluationResult(
            verdict=Verdict.FAIL,
            reason=f"performance_regression:{improvement_pct:.2f}%",
            primary_metric=metric,
            baseline_value=base_val,
            candidate_value=cand_val,
            delta_pct=delta_pct,
            improvement_pct=improvement_pct,
            quality_passed=True,
        )
    return EvaluationResult(
        verdict=Verdict.INCONCLUSIVE,
        reason="within_noise",
        primary_metric=metric,
        baseline_value=base_val,
        candidate_value=cand_val,
        delta_pct=delta_pct,
        improvement_pct=improvement_pct,
        quality_passed=True,
    )


# ---------------------------------------------------------------------------
# Append-Only JSONL Experiment Ledger
# ---------------------------------------------------------------------------


def compute_env_fingerprint(
    env: Mapping[str, str] | None = None,
    *,
    prefixes: tuple[str, ...] = ("XMESH_", "ENABLE_", "NCCL_", "VLLM_", "AFD_"),
) -> dict[str, Any]:
    """Build a deterministic fingerprint of relevant runtime environment flags."""
    src = os.environ if env is None else env
    captured = {
        str(k): str(v)
        for k, v in sorted(src.items())
        if any(str(k).startswith(p) for p in prefixes)
    }
    digest = hashlib.sha256(
        json.dumps(captured, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"sha256": digest, "vars": captured}


def _default_git_sha(cwd: str | Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable experiment record persisted in append-only JSONL."""

    exp_id: str
    parent_id: str | None
    verdict: Verdict
    metrics: Mapping[str, Any]
    delta_pct: float | None
    git_sha: str
    env_fingerprint: Mapping[str, Any] | str
    revisit_when: str | None = None
    is_tradeoff: bool = False
    hypothesis: str = ""
    spec_hash: str = ""
    reason: str = ""
    timestamp_utc: str = ""

    def __post_init__(self) -> None:
        if not self.exp_id.strip():
            raise ValueError("LedgerEntry requires a non-empty exp_id")
        needs_revisit = self.verdict in (Verdict.FAIL, Verdict.INCONCLUSIVE) or self.is_tradeoff
        if needs_revisit and not (self.revisit_when and self.revisit_when.strip()):
            raise ValueError(
                f"LedgerEntry {self.exp_id!r} with verdict={self.verdict.value} "
                f"(is_tradeoff={self.is_tradeoff}) MUST specify a non-empty 'revisit_when' condition"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "parent_id": self.parent_id,
            "verdict": self.verdict.value,
            "metrics": dict(self.metrics),
            "delta_pct": self.delta_pct,
            "git_sha": self.git_sha,
            "env_fingerprint": (
                dict(self.env_fingerprint)
                if isinstance(self.env_fingerprint, Mapping)
                else str(self.env_fingerprint)
            ),
            "revisit_when": self.revisit_when,
            "is_tradeoff": self.is_tradeoff,
            "hypothesis": self.hypothesis,
            "spec_hash": self.spec_hash,
            "reason": self.reason,
            "timestamp_utc": self.timestamp_utc
            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LedgerEntry":
        return cls(
            exp_id=str(raw["exp_id"]),
            parent_id=raw.get("parent_id"),
            verdict=Verdict(str(raw["verdict"])),
            metrics=dict(raw.get("metrics", {}) or {}),
            delta_pct=raw.get("delta_pct"),
            git_sha=str(raw.get("git_sha", "unknown")),
            env_fingerprint=raw.get("env_fingerprint", ""),
            revisit_when=raw.get("revisit_when"),
            is_tradeoff=bool(raw.get("is_tradeoff", False)),
            hypothesis=str(raw.get("hypothesis", "")),
            spec_hash=str(raw.get("spec_hash", "")),
            reason=str(raw.get("reason", "")),
            timestamp_utc=str(raw.get("timestamp_utc", "")),
        )


class ExperimentLedger:
    """Append-only JSONL ledger for RSI experiments with `revisit_when` indexing."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, entry: LedgerEntry) -> LedgerEntry:
        """Append a single `LedgerEntry` to the JSONL ledger (never mutates prior lines)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = entry.to_dict()
        line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
        return LedgerEntry.from_dict(record)

    def record(
        self,
        *,
        exp_id: str,
        parent_id: str | None,
        verdict: Verdict,
        metrics: Mapping[str, Any],
        delta_pct: float | None,
        git_sha: str | None = None,
        env_fingerprint: Mapping[str, Any] | str | None = None,
        revisit_when: str | None = None,
        is_tradeoff: bool = False,
        hypothesis: str = "",
        spec_hash: str = "",
        reason: str = "",
    ) -> LedgerEntry:
        entry = LedgerEntry(
            exp_id=exp_id,
            parent_id=parent_id,
            verdict=verdict,
            metrics=metrics,
            delta_pct=delta_pct,
            git_sha=git_sha if git_sha is not None else _default_git_sha(),
            env_fingerprint=(
                env_fingerprint if env_fingerprint is not None else compute_env_fingerprint()
            ),
            revisit_when=revisit_when,
            is_tradeoff=is_tradeoff,
            hypothesis=hypothesis,
            spec_hash=spec_hash,
            reason=reason,
        )
        return self.append(entry)

    def read_all(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        entries: list[LedgerEntry] = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    entries.append(LedgerEntry.from_dict(json.loads(s)))
                except Exception as exc:
                    raise ValueError(f"Corrupt ledger line {line_no} in {self.path}: {exc}") from exc
        return entries

    def find_revisit_candidates(
        self,
        *,
        keyword: str | None = None,
        verdict: Verdict | None = None,
    ) -> list[LedgerEntry]:
        """Retrieve entries carrying a `revisit_when` trigger condition."""
        out: list[LedgerEntry] = []
        kw = keyword.lower().strip() if keyword else None
        for entry in self.read_all():
            if not entry.revisit_when:
                continue
            if verdict is not None and entry.verdict != verdict:
                continue
            if kw is not None and kw not in entry.revisit_when.lower():
                continue
            out.append(entry)
        return out

    def lineage(self, exp_id: str) -> list[LedgerEntry]:
        """Return ordered ancestor chain from root experiment to `exp_id`."""
        by_id = {e.exp_id: e for e in self.read_all()}
        chain: list[LedgerEntry] = []
        cur = exp_id
        seen: set[str] = set()
        while cur in by_id and cur not in seen:
            seen.add(cur)
            entry = by_id[cur]
            chain.append(entry)
            if entry.parent_id is None:
                break
            cur = entry.parent_id
        chain.reverse()
        return chain


# ---------------------------------------------------------------------------
# Lightweight CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InferRSI Frozen Evaluation Harness")
    parser.add_argument("--spec", required=True, help="Path to frozen JSON/YAML task spec")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run PreFlightContractChecker against current environment",
    )
    parser.add_argument("--baseline-json", help="Path to baseline metrics JSON")
    parser.add_argument("--candidate-json", help="Path to candidate metrics JSON")
    args = parser.parse_args(argv)

    spec = load_task_spec(args.spec)
    if args.preflight:
        checker = PreFlightContractChecker()
        report = checker.check(spec=spec)
        if not report.ok:
            print(report.format_error())
            return 2
        print(f"Pre-flight OK ({len(report.checked_contracts)} contract(s) verified).")

    if args.baseline_json and args.candidate_json:
        base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
        res = evaluate_candidate(base, cand, spec)
        print(
            json.dumps(
                {
                    "verdict": res.verdict.value,
                    "reason": res.reason,
                    "primary_metric": res.primary_metric,
                    "delta_pct": res.delta_pct,
                    "improvement_pct": res.improvement_pct,
                    "quality_passed": res.quality_passed,
                },
                indent=2,
            )
        )
        return 0 if res.verdict == Verdict.PASS else 1

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
