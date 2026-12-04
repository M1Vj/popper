"""Evaluation metrics, arXiv:2610.39295 NFL diagnostic, and statistical tests."""

from popper.eval.nfl_diagnostic import (
    NFLDiagnosticReport,
    compute_nfl_diagnostic,
    pass_at_k,
    trajectory_envelope_pareto_check,
)
from popper.eval.stats import (
    BootstrapCI,
    mcnemar_exact_test,
    paired_bootstrap_diff,
    paired_permutation_test,
)

__all__ = [
    "BootstrapCI",
    "NFLDiagnosticReport",
    "compute_nfl_diagnostic",
    "mcnemar_exact_test",
    "paired_bootstrap_diff",
    "paired_permutation_test",
    "pass_at_k",
    "trajectory_envelope_pareto_check",
]
