"""Executable Frozen Evaluation Harness for Recursive Self-Improvement (RSI).

Provides:
  - Frozen JSON / stdlib-YAML task spec loading with tamper-evident SHA-256 hash
  - Fail-fast PreFlightContractChecker for mandatory runtime/launch invariants
  - 3-state candidate evaluator (`PASS` / `FAIL` / `INCONCLUSIVE`) with hard
    quality oracle veto and non-zero-filling missing metric handling
  - Exact paired AB/BA non-parametric sign-test confidence interval calculator
  - Append-only JSONL ExperimentLedger enforcing `revisit_when` on rejected,
    inconclusive, or tradeoff entries
"""

from .runner import (
    ContractViolation,
    EvaluationResult,
    ExperimentLedger,
    LedgerEntry,
    PreFlightContractChecker,
    PreFlightContractError,
    PreFlightReport,
    SignTestResult,
    TaskSpec,
    Verdict,
    compute_env_fingerprint,
    evaluate_candidate,
    load_task_spec,
    paired_sign_test_ci,
    parse_yaml_subset,
)

__all__ = [
    "ContractViolation",
    "EvaluationResult",
    "ExperimentLedger",
    "LedgerEntry",
    "PreFlightContractChecker",
    "PreFlightContractError",
    "PreFlightReport",
    "SignTestResult",
    "TaskSpec",
    "Verdict",
    "compute_env_fingerprint",
    "evaluate_candidate",
    "load_task_spec",
    "paired_sign_test_ci",
    "parse_yaml_subset",
]
