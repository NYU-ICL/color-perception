"""Correlation coefficients reported in the paper (Sec. 3.4, Sec. 4.1): Pearson, Spearman, and distance correlation.

Each function returns ``(coefficient, two-sided p-value)``.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def _vectors(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same number of values ({x.size} vs. {y.size}).")
    return x, y


def pearson(x: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """Pearson's linear correlation coefficient."""
    result = stats.pearsonr(*_vectors(x, y))
    return float(result.statistic), float(result.pvalue)


def spearman(x: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """Spearman's rank correlation coefficient."""
    result = stats.spearmanr(*_vectors(x, y), nan_policy="raise")
    return float(result.statistic), float(result.pvalue)


def distance_correlation(
    x: ArrayLike, y: ArrayLike, num_permutations: int = 10000, seed: int = 123
) -> tuple[float, float]:
    """Distance correlation (Székely et al. 2007), with a permutation-test p-value (via pingouin)."""
    import pingouin  # imported here: slow to import and only needed for this statistic

    r, p = pingouin.distance_corr(*_vectors(x, y), alternative="two-sided", n_boot=num_permutations, seed=seed)
    return float(r), float(p)


CORRELATIONS: dict[str, Callable[[ArrayLike, ArrayLike], tuple[float, float]]] = {
    "Pearson": pearson,
    "Spearman": spearman,
    "distance": distance_correlation,
}
