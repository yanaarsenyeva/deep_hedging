"""Loss convention: larger values are worse."""
import numpy as np


def expected_shortfall(loss, alpha):
    """Return empirical ES and the derivative with respect to each loss.

    The marginal observation carries fractional mass when the tail contains
    a non-integer number of observations. At ties this selects a subgradient.
    """
    loss = np.asarray(loss, dtype=float)
    if loss.ndim != 1 or not loss.size or not np.isfinite(loss).all():
        raise ValueError("Provide a nonempty vector of finite losses")
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    mass = round(len(loss) * (1 - alpha), 10)
    if mass == 0:
        return expected_shortfall(loss, 1 - 1 / len(loss))
    count = int(np.ceil(mass))
    indices = np.argsort(-loss)[:count]
    weights = np.zeros(len(loss))
    weights[indices] = 1 / mass
    weights[indices[-1]] = (mass - count + 1) / mass
    return loss @ weights, weights


def metrics(loss):
    """Mean P&L, standard deviation, mean absolute error, ES50 and ES99."""
    return [-loss.mean(), loss.std(), np.abs(loss).mean(),
            expected_shortfall(loss, .50)[0], expected_shortfall(loss, .99)[0]]
