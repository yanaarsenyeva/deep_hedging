"""Evaluate frozen policies and validate the fixed band separately at each cost."""
import numpy as np
import pandas as pd
from .risk_measures import expected_shortfall, metrics
from .statistical_tests import hac, nonoverlap
from .strategies import fixed_band, pnl


def evaluate(data, positions, output):
    """Export cost scenarios, annual statistics, HAC intervals and robustness checks."""
    def save(frame, name):
        frame.to_csv(output / (name + '.csv'), index=False)

    meta, test_ids, validation_ids = data.meta, data.test, data.validation
    target, mid, base = data.delta, data.midpoint, data.premium
    positions = positions.copy()
    sub = np.array(list(nonoverlap(meta, test_ids)))
    rows = []
    regimes = []
    intervals = []
    robustness = []
    out = meta.iloc[test_ids].copy()
    out['delta_signal'] = target[test_ids, 0]
    out['nn_signal'] = positions['Full50'][test_ids, 0]
    # Preserve the original trade-level CSV schema.
    out = out[[*out.columns[:-4], 'delta_signal', 'nn_signal', 'IV', 'rv']]
    for bp in [0, 1, 5, 10]:
        def validation_risk(width):
            profit, _ = pnl(data, fixed_band(target, width), bp)
            return expected_shortfall(-profit[validation_ids], 0.5)[0]

        w = min(np.arange(0, 0.201, 0.01), key=validation_risk)
        positions['Fixed'] = fixed_band(target, w)
        losses = {}
        for strategy, hedge in positions.items():
            profit, turnover = pnl(data, hedge, bp)
            loss = -profit[test_ids]
            losses[strategy] = loss
            mean_turnover = turnover[test_ids].mean()
            rows.append([bp, strategy, w if strategy == 'Fixed' else np.nan,
                         *metrics(loss), mean_turnover, mean_turnover * bp / 10000])
            if bp == 0:
                out[strategy] = profit[test_ids]
                for yr, a in out.groupby(out.date.dt.year):
                    regimes.append([yr, strategy, len(a), *metrics(-profit[a.index])])
                for group, j in [('nonoverlap', sub), ('post2020', test_ids[out.date.dt.year > 2020]), ('all', test_ids)]:
                    robustness.append([group, strategy, len(j), *metrics(-profit[j])])
        for lag in (10, 21, 42):
            for strategy in ('Delta', 'Fixed', 'Basic50'):
                intervals.append([bp, strategy, lag, *hac(losses[strategy], losses['Full50'], lag)])
    cols = ['mean', 'sd', 'MAE', 'ES50', 'ES99']
    table = pd.DataFrame(rows, columns=['bp', 'strategy', 'width', *cols, 'turnover', 'cost'])
    save(table, 'scores')
    print(table[table.bp.isin([0, 10])].round(4).to_string(index=False))
    ci = pd.DataFrame(intervals, columns=['bp', 'baseline', 'lag', 'gap', 'low', 'high'])
    save(ci, 'intervals')
    print(ci[ci.lag == 21].round(4))
    save(out, 'test')
    annual = pd.DataFrame(regimes, columns=['year', 'strategy', 'n', *cols])
    save(annual, 'annual')
    rob = pd.DataFrame(robustness, columns=['group', 'strategy', 'n', *cols])
    save(rob, 'robustness')
    print(rob[rob.strategy.isin(['Delta', 'Fixed', 'Full50'])].round(4))
    print(out[['date', 'exit']].agg(['min', 'max']), out.contract_id.nunique())
    print('spread drag', np.mean(mid[test_ids] - base[test_ids]))
    print(out.groupby(pd.qcut(out.IV, 4, duplicates='drop'), observed=True)[['delta_signal', 'nn_signal']].mean())
