#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Adaptive MTP Speculative Decoding Controller for Cross-Vendor AFD (Round 11).

Solves Bottleneck #2 (cross-vendor IB speculative draft breakeven inversion at high
concurrency and wasted IB round-trips on low-confidence drafts):
  1. Concurrency-adaptive draft depth (`num_running_reqs` -> draft steps):
     Default policy via `ADAPTIVE_MTP_THRESHOLDS="48:3,128:1,9999:0"`:
       - <= 48 reqs  -> 3 draft steps (MTP-4)
       - 49..128     -> 1 draft step  (MTP-2)
       - > 128       -> 0 draft steps (MTP-1, skip cross-vendor draft rounds)
  2. Confidence-based early stopping after each draft step:
     If `mean_max_prob < ADAPTIVE_MTP_CONF_THRESHOLD` (default `0.35`), truncates
     remaining draft steps instead of sending doomed draft tokens across 75 IB layers.
  3. Zero-impact gating: only active when `ENABLE_ADAPTIVE_MTP=1` (default `0`).
"""

from __future__ import annotations

import inspect
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

DEFAULT_THRESHOLDS_SPEC = "48:3,128:1,9999:0"
DEFAULT_CONF_THRESHOLD = 0.35


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def parse_adaptive_mtp_thresholds(spec: str | None) -> list[tuple[int, int]]:
    """Parse `"48:3,128:1,9999:0"` into sorted `(max_running_reqs, draft_steps)` rules."""
    raw = (spec or "").strip() or DEFAULT_THRESHOLDS_SPEC
    rules: list[tuple[int, int]] = []
    for item in raw.split(","):
        part = item.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid ADAPTIVE_MTP_THRESHOLDS entry {part!r}; expected 'max_reqs:steps'")
        k_str, v_str = part.split(":", 1)
        max_reqs = int(k_str.strip())
        steps = max(0, int(v_str.strip()))
        rules.append((max_reqs, steps))
    if not rules:
        raise ValueError(f"Empty ADAPTIVE_MTP_THRESHOLDS spec: {spec!r}")
    rules.sort(key=lambda pair: pair[0])
    return rules


@dataclass
class AdaptiveMTPConfig:
    enabled: bool = False
    thresholds_spec: str = DEFAULT_THRESHOLDS_SPEC
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    log_interval: int = 200

    @classmethod
    def from_env(cls) -> "AdaptiveMTPConfig":
        enabled = _is_truthy(os.environ.get("ENABLE_ADAPTIVE_MTP", "0"))
        spec = os.environ.get("ADAPTIVE_MTP_THRESHOLDS", DEFAULT_THRESHOLDS_SPEC).strip() or DEFAULT_THRESHOLDS_SPEC
        try:
            conf_thresh = float(os.environ.get("ADAPTIVE_MTP_CONF_THRESHOLD", str(DEFAULT_CONF_THRESHOLD)))
        except ValueError:
            conf_thresh = DEFAULT_CONF_THRESHOLD
        try:
            log_iv = max(0, int(os.environ.get("ADAPTIVE_MTP_LOG_INTERVAL", "200")))
        except ValueError:
            log_iv = 200
        return cls(
            enabled=enabled,
            thresholds_spec=spec,
            conf_threshold=conf_thresh,
            log_interval=log_iv,
        )


def compute_mean_max_prob(logits_or_probs: Any, *, is_probs: bool = False) -> float:
    """Compute batch mean of max token probability from logits or probability tensor/array.

    For logits `[..., V]`, computes `exp(max(x) - logsumexp(x))` to avoid materializing
    a large `[..., V]` softmax temporary on GPU.
    """
    if logits_or_probs is None:
        return 1.0
    if HAS_TORCH and isinstance(logits_or_probs, torch.Tensor):
        if logits_or_probs.numel() == 0:
            return 1.0
        t = logits_or_probs.detach().float()
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if is_probs:
            max_p = t.amax(dim=-1)
        else:
            max_logit = t.amax(dim=-1)
            lse = torch.logsumexp(t, dim=-1)
            max_p = torch.exp(max_logit - lse)
        return float(max_p.mean().item())

    arr = np.asarray(logits_or_probs, dtype=np.float32)
    if arr.size == 0:
        return 1.0
    if arr.ndim == 1:
        arr = arr[None, :]
    if is_probs:
        max_p = np.max(arr, axis=-1)
    else:
        max_l = np.max(arr, axis=-1, keepdims=True)
        shifted = arr - max_l
        sum_exp = np.sum(np.exp(shifted), axis=-1)
        max_p = 1.0 / np.maximum(sum_exp, 1e-12)
    return float(np.mean(max_p))


@dataclass
class AdaptiveMTPController:
    """Dynamic draft-depth selector and confidence early-stop controller for MTP."""

    config: AdaptiveMTPConfig = field(default_factory=AdaptiveMTPConfig.from_env)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.thresholds: list[tuple[int, int]] = parse_adaptive_mtp_thresholds(self.config.thresholds_spec)
        self.conf_threshold: float = float(self.config.conf_threshold)

        # Telemetry counters
        self.draft_steps_histogram: dict[int, int] = {}
        self.early_stops_confidence: int = 0
        self.early_stops_concurrency: int = 0
        self.saved_spec_tokens_est: int = 0
        self.total_proposals: int = 0
        self.last_mean_max_prob: float = 1.0
        self.last_planned_steps: int = 0
        self.last_executed_steps: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def choose_num_draft_steps(
        self,
        num_running_reqs: int,
        *,
        max_steps: int | None = None,
    ) -> int:
        """Return target draft steps for `num_running_reqs` without recording telemetry."""
        n_reqs = max(0, int(num_running_reqs))
        chosen = self.thresholds[-1][1]
        for max_reqs, steps in self.thresholds:
            if n_reqs <= max_reqs:
                chosen = steps
                break
        if max_steps is not None:
            chosen = min(chosen, max(0, int(max_steps)))
        return max(0, int(chosen))

    def begin_proposal(
        self,
        num_running_reqs: int,
        *,
        max_steps: int,
    ) -> int:
        """Decide planned draft steps for this step and update concurrency-reduction stats."""
        base_steps = max(0, int(max_steps))
        n_reqs = max(0, int(num_running_reqs))
        if not self.enabled:
            with self._lock:
                self.total_proposals += 1
                self.last_planned_steps = base_steps
            return base_steps

        planned = self.choose_num_draft_steps(n_reqs, max_steps=base_steps)
        with self._lock:
            self.total_proposals += 1
            self.last_planned_steps = planned
            if planned < base_steps:
                self.early_stops_concurrency += 1
                self.saved_spec_tokens_est += (base_steps - planned) * max(1, n_reqs)
        return planned

    def should_stop_on_prob(
        self,
        mean_max_prob: float,
        *,
        step_idx: int,
        planned_steps: int,
        num_reqs: int = 1,
    ) -> bool:
        """Check precomputed `mean_max_prob` against `conf_threshold` and record early stop."""
        prob = float(mean_max_prob)
        with self._lock:
            self.last_mean_max_prob = prob
        if not self.enabled or self.conf_threshold <= 0.0:
            return False
        remaining = int(planned_steps) - (int(step_idx) + 1)
        if remaining <= 0:
            return False
        if prob < self.conf_threshold:
            with self._lock:
                self.early_stops_confidence += 1
                self.saved_spec_tokens_est += remaining * max(1, int(num_reqs))
            return True
        return False

    def should_early_stop(
        self,
        logits_or_probs: Any,
        *,
        step_idx: int,
        planned_steps: int,
        num_reqs: int = 1,
        is_probs: bool = False,
    ) -> tuple[bool, float]:
        """Evaluate draft confidence from logits/probs after `step_idx` and decide early stop."""
        if not self.enabled or self.conf_threshold <= 0.0:
            return False, 1.0
        remaining = int(planned_steps) - (int(step_idx) + 1)
        if remaining <= 0:
            return False, 1.0
        mean_p = compute_mean_max_prob(logits_or_probs, is_probs=is_probs)
        stop = self.should_stop_on_prob(
            mean_p,
            step_idx=step_idx,
            planned_steps=planned_steps,
            num_reqs=num_reqs,
        )
        return stop, mean_p

    def record_executed_steps(self, executed_steps: int) -> None:
        """Record actual executed draft steps for this proposal."""
        steps = max(0, int(executed_steps))
        with self._lock:
            self.last_executed_steps = steps
            self.draft_steps_histogram[steps] = self.draft_steps_histogram.get(steps, 0) + 1

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "thresholds": list(self.thresholds),
                "conf_threshold": self.conf_threshold,
                "total_proposals": self.total_proposals,
                "draft_steps_histogram": dict(sorted(self.draft_steps_histogram.items())),
                "early_stops_confidence": self.early_stops_confidence,
                "early_stops_concurrency": self.early_stops_concurrency,
                "saved_spec_tokens_est": self.saved_spec_tokens_est,
                "last_mean_max_prob": self.last_mean_max_prob,
                "last_planned_steps": self.last_planned_steps,
                "last_executed_steps": self.last_executed_steps,
            }

    def reset_stats(self) -> None:
        with self._lock:
            self.draft_steps_histogram.clear()
            self.early_stops_confidence = 0
            self.early_stops_concurrency = 0
            self.saved_spec_tokens_est = 0
            self.total_proposals = 0
            self.last_mean_max_prob = 1.0
            self.last_planned_steps = 0
            self.last_executed_steps = 0


_GLOBAL_CONTROLLER: AdaptiveMTPController | None = None
_GLOBAL_LOCK = threading.Lock()


def get_global_adaptive_mtp_controller(*, refresh_from_env: bool = False) -> AdaptiveMTPController:
    global _GLOBAL_CONTROLLER
    with _GLOBAL_LOCK:
        if _GLOBAL_CONTROLLER is None or refresh_from_env:
            _GLOBAL_CONTROLLER = AdaptiveMTPController(AdaptiveMTPConfig.from_env())
        return _GLOBAL_CONTROLLER


def is_hip_or_cuda_graph_capturing() -> bool:
    """Return True if a CUDA/HIP Graph capture is currently active on the stream."""
    if not (HAS_TORCH and hasattr(torch, "cuda")):
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return False


def _extract_num_running_reqs(args: Sequence[Any], kwargs: dict[str, Any], spec_obj: Any = None) -> int:
    for key in ("num_reqs", "num_running_reqs", "batch_size"):
        if key in kwargs and kwargs[key] is not None:
            return int(kwargs[key])
    if "input_batch" in kwargs and kwargs["input_batch"] is not None:
        ib = kwargs["input_batch"]
        for attr in ("num_reqs", "req_ids"):
            v = getattr(ib, attr, None)
            if isinstance(v, int):
                return v
            if hasattr(v, "__len__"):
                return len(v)
    for a in args:
        if isinstance(a, int):
            return a
        if hasattr(a, "num_reqs") and isinstance(getattr(a, "num_reqs"), int):
            return int(getattr(a, "num_reqs"))
        if hasattr(a, "req_ids") and hasattr(getattr(a, "req_ids"), "__len__"):
            return len(getattr(a, "req_ids"))
    if spec_obj is not None:
        ib = getattr(spec_obj, "input_batch", None)
        if ib is not None and hasattr(ib, "num_reqs"):
            return int(getattr(ib, "num_reqs"))
    return 1


def patch_speculator_class(spec_cls: Any, controller: AdaptiveMTPController | None = None) -> bool:
    """Install non-invasive Adaptive MTP hook on a vLLM Speculator class (`propose` & multi-step).

    Safe with HIPGraph/CUDAGraph capture:
      - Never alters `num_speculative_steps` or calls `.item()` while stream capturing.
      - Outside capture, adapts `num_speculative_steps` per concurrency threshold and
        supports per-step confidence early stopping when draft logits/probs are exposed.
    """
    if spec_cls is None:
        return False
    marker = "_xmesh_adaptive_mtp_patched"
    if getattr(spec_cls, marker, False):
        return True

    ctrl = controller or get_global_adaptive_mtp_controller()

    orig_multi_step = getattr(spec_cls, "_multi_step_decode", None)
    orig_run_fused = getattr(spec_cls, "_run_fused_multi_step_decode", None)
    orig_propose = getattr(spec_cls, "propose", None)

    if not any(callable(fn) for fn in (orig_multi_step, orig_run_fused, orig_propose)):
        return False

    if callable(orig_run_fused):
        def _adaptive_run_fused_multi_step_decode(
            self,
            num_reqs: int,
            skip_attn: bool,
            batch_desc: Any,
            num_tokens_across_dp: Any,
            seq_lens_cpu_upper_bound: Any,
            num_speculative_steps: int,
        ) -> Any:
            if not ctrl.enabled or is_hip_or_cuda_graph_capturing():
                return orig_run_fused(
                    self,
                    num_reqs,
                    skip_attn,
                    batch_desc,
                    num_tokens_across_dp,
                    seq_lens_cpu_upper_bound,
                    num_speculative_steps,
                )
            from_propose = bool(getattr(self, "_xmesh_adaptive_step_active", False))
            planned = (
                int(num_speculative_steps)
                if from_propose
                else ctrl.begin_proposal(num_reqs, max_steps=int(num_speculative_steps))
            )
            if planned <= 0:
                ctrl.record_executed_steps(0)
                if from_propose:
                    setattr(self, "_xmesh_adaptive_recorded", True)
                return None
            # When concurrency reduces steps below full captured steps, run eager/non-fused
            # step count so we never touch full-K fused graph or waste IB round-trips.
            if planned < int(num_speculative_steps) and callable(orig_multi_step):
                try:
                    import dataclasses

                    cg_none = getattr(getattr(batch_desc, "cg_mode", None), "__class__", None)
                    none_val = getattr(cg_none, "NONE", None) if cg_none is not None else None
                    desc = (
                        dataclasses.replace(batch_desc, cg_mode=none_val)
                        if (none_val is not None and dataclasses.is_dataclass(batch_desc))
                        else batch_desc
                    )
                except Exception:
                    desc = batch_desc
                return _adaptive_multi_step_decode(
                    self,
                    num_reqs,
                    skip_attn,
                    desc,
                    num_tokens_across_dp,
                    seq_lens_cpu_upper_bound,
                    planned,
                    _already_begun=True,
                )
            setattr(self, "_xmesh_adaptive_step_active", True)
            if not from_propose:
                setattr(self, "_xmesh_adaptive_recorded", False)
            try:
                out = orig_run_fused(
                    self,
                    num_reqs,
                    skip_attn,
                    batch_desc,
                    num_tokens_across_dp,
                    seq_lens_cpu_upper_bound,
                    planned,
                )
            finally:
                already_rec = bool(getattr(self, "_xmesh_adaptive_recorded", False))
                if not from_propose:
                    setattr(self, "_xmesh_adaptive_step_active", False)
                    setattr(self, "_xmesh_adaptive_recorded", False)
            if not already_rec:
                ctrl.record_executed_steps(planned)
                if from_propose:
                    setattr(self, "_xmesh_adaptive_recorded", True)
            return out

        spec_cls._run_fused_multi_step_decode = _adaptive_run_fused_multi_step_decode

    if callable(orig_multi_step):
        def _adaptive_multi_step_decode(
            self,
            num_reqs: int,
            skip_attn: bool,
            batch_desc: Any,
            num_tokens_across_dp: Any,
            seq_lens_cpu_upper_bound: Any,
            num_speculative_steps: int,
            *,
            _already_begun: bool = False,
        ) -> Any:
            if not ctrl.enabled or is_hip_or_cuda_graph_capturing():
                return orig_multi_step(
                    self,
                    num_reqs,
                    skip_attn,
                    batch_desc,
                    num_tokens_across_dp,
                    seq_lens_cpu_upper_bound,
                    num_speculative_steps,
                )
            nested_from_fused = bool(getattr(self, "_xmesh_adaptive_step_active", False))
            planned = (
                int(num_speculative_steps)
                if (_already_begun or nested_from_fused)
                else ctrl.begin_proposal(num_reqs, max_steps=int(num_speculative_steps))
            )
            if planned <= 0:
                ctrl.record_executed_steps(0)
                if nested_from_fused:
                    setattr(self, "_xmesh_adaptive_recorded", True)
                return None

            # If confidence early-stopping is enabled and speculator exposes single-step
            # logits buffer or step hook, run step-by-step via orig_multi_step(..., 1)
            # only when `conf_threshold > 0` and `_supports_stepwise_adaptive` is not False,
            # otherwise pass `planned` directly.
            step_logits_attr = None
            for attr in ("_last_draft_logits", "draft_logits", "last_logits"):
                if hasattr(self, attr):
                    step_logits_attr = attr
                    break

            if ctrl.conf_threshold > 0.0 and step_logits_attr is not None and planned > 1:
                executed = 0
                last_ret = None
                for s_idx in range(planned):
                    last_ret = orig_multi_step(
                        self,
                        num_reqs,
                        skip_attn,
                        batch_desc,
                        num_tokens_across_dp,
                        seq_lens_cpu_upper_bound,
                        1,
                    )
                    executed += 1
                    logits = getattr(self, step_logits_attr, None)
                    stop, _ = ctrl.should_early_stop(
                        logits,
                        step_idx=s_idx,
                        planned_steps=planned,
                        num_reqs=num_reqs,
                    )
                    if stop:
                        break
                ctrl.record_executed_steps(executed)
                if nested_from_fused:
                    setattr(self, "_xmesh_adaptive_recorded", True)
                return last_ret

            out = orig_multi_step(
                self,
                num_reqs,
                skip_attn,
                batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                planned,
            )
            ctrl.record_executed_steps(planned)
            if nested_from_fused:
                setattr(self, "_xmesh_adaptive_recorded", True)
            return out

        spec_cls._multi_step_decode = _adaptive_multi_step_decode

    if callable(orig_propose):
        try:
            _propose_params = list(inspect.signature(orig_propose).parameters.keys())
        except Exception:
            _propose_params = []
        _has_num_spec_param = "num_speculative_tokens" in _propose_params
        # Positional index excluding `self`
        _num_spec_pos_idx = (
            _propose_params.index("num_speculative_tokens") - 1
            if _has_num_spec_param and _propose_params[0] == "self"
            else (_propose_params.index("num_speculative_tokens") if _has_num_spec_param else -1)
        )

        def _adaptive_propose(self, *args, **kwargs):
            if not ctrl.enabled or is_hip_or_cuda_graph_capturing():
                return orig_propose(self, *args, **kwargs)
            setattr(self, "_xmesh_adaptive_mtp_controller", ctrl)
            if getattr(self, "_xmesh_adaptive_step_active", False):
                return orig_propose(self, *args, **kwargs)

            n_reqs = _extract_num_running_reqs(args, kwargs, self)
            explicit_steps = kwargs.get("num_speculative_tokens")
            if explicit_steps is None and 0 <= _num_spec_pos_idx < len(args):
                explicit_steps = args[_num_spec_pos_idx]
            if explicit_steps is not None:
                base_steps = int(explicit_steps)
            else:
                spec_cfg = getattr(self, "speculative_config", None)
                base_steps = int(
                    getattr(
                        self,
                        "num_speculative_tokens",
                        getattr(spec_cfg, "num_speculative_tokens", getattr(self, "num_steps", 0)),
                    )
                )

            if base_steps <= 0:
                return orig_propose(self, *args, **kwargs)

            planned = ctrl.begin_proposal(n_reqs, max_steps=base_steps)
            call_args = list(args)
            call_kwargs = dict(kwargs)
            if _has_num_spec_param:
                if 0 <= _num_spec_pos_idx < len(call_args):
                    call_args[_num_spec_pos_idx] = planned
                else:
                    call_kwargs["num_speculative_tokens"] = planned
                setattr(self, "_xmesh_adaptive_step_active", True)
                setattr(self, "_xmesh_adaptive_recorded", False)
                try:
                    out = orig_propose(self, *call_args, **call_kwargs)
                finally:
                    already_rec = bool(getattr(self, "_xmesh_adaptive_recorded", False))
                    setattr(self, "_xmesh_adaptive_step_active", False)
                    setattr(self, "_xmesh_adaptive_recorded", False)
                if not already_rec:
                    ctrl.record_executed_steps(planned)
                return out

            if not callable(orig_multi_step) and not callable(orig_run_fused):
                if hasattr(self, "num_speculative_tokens"):
                    orig_attr = getattr(self, "num_speculative_tokens")
                    self.num_speculative_tokens = planned
                    try:
                        out = orig_propose(self, *call_args, **call_kwargs)
                    finally:
                        self.num_speculative_tokens = orig_attr
                    ctrl.record_executed_steps(planned)
                    return out
                out = orig_propose(self, *call_args, **call_kwargs)
                ctrl.record_executed_steps(planned)
                return out

            return orig_propose(self, *args, **kwargs)

        spec_cls.propose = _adaptive_propose

    setattr(spec_cls, marker, True)
    setattr(spec_cls, "_xmesh_adaptive_mtp_controller", ctrl)
    return True


__all__ = [
    "AdaptiveMTPConfig",
    "AdaptiveMTPController",
    "DEFAULT_CONF_THRESHOLD",
    "DEFAULT_THRESHOLDS_SPEC",
    "compute_mean_max_prob",
    "get_global_adaptive_mtp_controller",
    "is_hip_or_cuda_graph_capturing",
    "parse_adaptive_mtp_thresholds",
    "patch_speculator_class",
]
