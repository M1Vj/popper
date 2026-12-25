"""Paired stratified bootstrap CIs (10,000 resamples), permutation & exact McNemar tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class BootstrapCI:
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    n_items: int
    n_resamples: int
    alpha: float
    p_value_perm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    strata: Sequence[str] | None = None,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261204,
) -> BootstrapCI:
    """Compute paired (optionally stratified) bootstrap 95% CI for mean(A) - mean(B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal length")

    diffs = a - b
    obs_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    if strata is None:
        idx = rng.integers(0, a.size, size=(n_resamples, a.size))
        boot_means = diffs[idx].mean(axis=1)
    else:
        if len(strata) != a.size:
            raise ValueError("strata length must match scores length")
        unique_strata = sorted(set(strata))
        stratum_indices = [np.array([i for i, s in enumerate(strata) if s == u], dtype=np.int64) for u in unique_strata]
        boot_sums = np.zeros(n_resamples, dtype=np.float64)
        for s_idx in stratum_indices:
            draw = rng.integers(0, s_idx.size, size=(n_resamples, s_idx.size))
            boot_sums += diffs[s_idx[draw]].sum(axis=1)
        boot_means = boot_sums / float(a.size)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_perm = paired_permutation_test(a, b, n_resamples=n_resamples, seed=seed + 1)
    return BootstrapCI(
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        diff=obs_diff,
        ci_low=lo,
        ci_high=hi,
        n_items=int(a.size),
        n_resamples=n_resamples,
        alpha=alpha,
        p_value_perm=p_perm,
    )


def paired_permutation_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 20261204,
) -> float:
    """Exact-style Monte Carlo two-sided paired sign-flip permutation p-value."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = a - b
    obs = abs(float(np.mean(diffs)))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, diffs.size))
    perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
    exceed = int(np.sum(perm_means >= obs - 1e-15))
    return float((exceed + 1) / (n_resamples + 1))


def mcnemar_exact_test(
    binary_a: Sequence[int],
    binary_b: Sequence[int],
) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test on discordant binary pairs."""
    a = np.asarray(binary_a, dtype=np.int64)
    b = np.asarray(binary_b, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("binary_a and binary_b must have equal shape")
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    disc = n10 + n01
    if disc == 0:
        pval = 1.0
    else:
        pval = float(binomtest(min(n10, n01), disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "discordant": disc,
        "net_gain_a_minus_b": n10 - n01,
        "p_value": pval,
    }
