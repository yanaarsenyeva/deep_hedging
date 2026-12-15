"""Two hidden tanh layers and a bounded stock position."""
import numpy as np
import pandas as pd
from scipy.special import expit
from .risk_measures import expected_shortfall

def forward(x, params):
    """Return daily positions and both hidden activations."""
    A, b, B, c, C, d = params
    h = np.tanh(x @ A + b)
    z = np.tanh(h @ B + c)
    return (expit(z @ C + d), h, z)

def objective(params, x, base, moves, alpha):
    """Backpropagate empirical CVaR through the hedge P&L."""
    q, h, z = forward(x, params)
    risk, g = expected_shortfall(-base - (q * moves).sum(1), alpha)
    a = -g[:, None] * moves * q * (1 - q)
    dz = a[:, :, None] * params[4] * (1 - z * z)
    dh = dz @ params[2].T * (1 - h * h)

    def flat(v):
        return v.reshape(-1, v.shape[-1])
    return (risk, [flat(x).T @ flat(dh), dh.sum((0, 1)), flat(h).T @ flat(dz), dz.sum((0, 1)), flat(z).T @ a.ravel(), np.array([a.sum()])])

def train(data, feature_count, seed, alpha, history):
    """Full-batch Adam with a finite-difference check and validation checkpointing."""
    features, base, moves = (data.features, data.premium, data.moves)
    train_ids, validation_ids = (data.train, data.validation)
    r = np.random.default_rng(seed)
    params = [r.normal(0, 0.35, (feature_count, 8)), np.zeros(8), r.normal(0, 0.35, (8, 8)), np.zeros(8), r.normal(0, 0.2, 8), np.zeros(1)]
    m = [np.zeros_like(u) for u in params]
    v = [u.copy() for u in m]
    x = features[train_ids, :, :feature_count].copy()
    best = np.inf
    for step in range(1, 301):
        risk, gradients = objective(params, x, base[train_ids], moves[train_ids], alpha)
        if step == 1:
            for a, g in zip(params, gradients):
                j = np.unravel_index(abs(g).argmax(), g.shape)
                old = a[j]
                a[j] = old + 1e-07
                up = objective(params, x, base[train_ids], moves[train_ids], alpha)[0]
                a[j] = old - 1e-07
                dn = objective(params, x, base[train_ids], moves[train_ids], alpha)[0]
                a[j] = old
                assert abs((up - dn) / 2e-07 - g[j]) < 1e-05
        for j, g in enumerate(gradients):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            params[j] -= 0.012 * m[j] / (1 - 0.9 ** step) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-08)
        if step % 10 == 0:
            pos = forward(features[validation_ids, :, :feature_count], params)[0]
            val = expected_shortfall(-base[validation_ids] - (pos * moves[validation_ids]).sum(1), alpha)[0]
            history.append([alpha, feature_count, seed, step, val])
            if val < best:
                best, weights = (val, [a.copy() for a in params])
    return (best, weights)

def fit_models(data, output):
    """Choose each model by validation ES across two independent initializations."""
    history = []
    features, target, mu, sd = (data.features, data.delta, data.mean, data.std)
    positions = {'Unhedged': np.zeros_like(target), 'Delta': target}
    for alpha in [0.5, 0.99]:
        for feature_count in (3, 5):
            val, params = min([train(data, feature_count, j, alpha, history) for j in (7, 21)], key=lambda pair: pair[0])
            key = ('Basic' if feature_count == 3 else 'Full') + str(int(alpha * 100))
            positions[key] = forward(features[:, :, :feature_count], params)[0]
            np.savez(output / (key + '.npz'), *params, mu=mu, sd=sd)
            print(key, val, flush=True)
    pd.DataFrame(history, columns=['alpha', 'features', 'seed', 'epoch', 'validation_CVaR']).to_csv(output / 'training.csv', index=False)
    return positions
