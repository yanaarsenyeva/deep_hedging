"""Benchmark positions and self-financing stock trades."""
import numpy as np


def fixed_band(delta, width):
    """Trade to the nearest band edge only when the old hedge is outside."""
    if width < 0:
        raise ValueError("Negative band width")
    positions = np.zeros_like(delta, dtype=float)
    previous = 0
    for day, target in enumerate(delta.T):
        previous = np.clip(previous, target - width, target + width)
        positions[:, day] = previous
    return positions


def pnl(data, positions, bp=0):
    """Charge both opening and liquidation. Prices have one more column than positions."""
    trades = np.diff(positions, axis=1, prepend=0., append=0.)
    turnover = (abs(trades) * data.prices).sum(1)
    proceeds = data.premium + (positions * data.moves).sum(1)
    return proceeds - bp * 1e-4 * turnover, turnover
