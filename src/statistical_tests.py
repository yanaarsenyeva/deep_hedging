"""Paired inference and overlap checks for historical trades."""
import numpy as np
import pandas as pd
from .risk_measures import expected_shortfall


def hac(baseline, neural, lag):
    """Normal 95% interval for ES50(baseline) minus ES50(neural)."""
    def influence(loss):
        return 2 * np.maximum(loss - np.median(loss), 0)

    u = influence(baseline) - influence(neural)
    u -= u.mean()
    # Bartlett weights for autocorrelation across overlapping trades.
    covariance = sum((1 - j / (lag + 1)) * (u[j:] @ u[:-j])
                     for j in range(1, lag + 1))
    se = np.sqrt(max(0, u @ u + 2 * covariance)) / len(u)
    gap = expected_shortfall(baseline, .5)[0] - expected_shortfall(neural, .5)[0]
    return [gap, gap - 1.96 * se, gap + 1.96 * se]


def nonoverlap(meta, indices):
    """Greedily retain signals strictly after the previous contract exit."""
    last = pd.Timestamp.min
    for j in indices:
        if meta.date[j] > last:
            yield j
            last = meta.exit[j]
