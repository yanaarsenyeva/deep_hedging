"""Build lagged ten-session windows with chronological split boundaries."""
from dataclasses import dataclass
from zipfile import ZipFile
import numpy as np
import pandas as pd

HORIZON = 10


@dataclass
class Sample:
    meta: pd.DataFrame
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    features: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    delta: np.ndarray
    prices: np.ndarray
    moves: np.ndarray
    premium: np.ndarray
    midpoint: np.ndarray


def read(z, name):
    columns = ['date'] if name == 'underlying' else ['date', 'expiration']
    return pd.read_csv(z.open(name + '.csv'), parse_dates=columns)


def load_sample(archive, output):
    """Signal at t, enter at t+1 and exit at t+11. Fit scaling on train only."""
    def store(frame, name):
        frame.to_csv(output / (name + '.csv'), index=False)

    with ZipFile(archive) as z:
        entries, quotes, stock = [read(z, k) for k in ['entries', 'quotes', 'underlying']]
        print(pd.read_csv(z.open('audit.csv')).sum())
    stock = stock.set_index('date').sort_index()
    assert stock.index.is_unique and (stock.split_coefficient == 1).all() and stock.close.gt(0).all()
    assert entries.date.is_unique and (entries.date < entries.expiration).all()
    assert not quotes.duplicated(['contract_id', 'date']).any()
    assert np.allclose(stock.close.reindex(quotes.date), quotes.spot)
    print(len(entries), entries.contract_id.nunique(), len(quotes))
    quality = entries.assign(
        year=entries.date.dt.year,
        floorIV=entries.implied_volatility.eq(0.01488),
    ).groupby('year').agg(
        entries=('date', 'size'), floorIV=('floorIV', 'sum'),
        medianIV=('implied_volatility', 'median'),
    )
    store(quality.reset_index(), 'quality')
    starts = stock.index.get_indexer(entries.date)
    assert (starts >= 0).all()
    windows = np.minimum(starts[:, None] + np.arange(HORIZON + 2), len(stock) - 1)
    dates = stock.index.values[windows]
    mi = pd.MultiIndex.from_arrays([np.repeat(entries.contract_id.values, HORIZON + 2), dates.ravel()], names=['contract_id', 'date'])
    panel = quotes.set_index(['contract_id', 'date']).reindex(mi)

    def field(name):
        return panel[name].values.reshape(windows.shape)
    spot = stock.close.values[windows]
    div = stock.dividend_amount.values[windows]
    ask, bid, delta, iv, gamma = map(field, ['ask', 'bid', 'delta', 'implied_volatility', 'gamma'])
    days_left = (entries.expiration.values[:, None] - dates) / np.timedelta64(1, 'D')
    assert np.allclose(bid[:, 0], entries.bid) and np.allclose(ask[:, 0], entries.ask)
    y = entries.date.dt.year.values
    split = np.where(y < 2019, 'train', np.where(y == 2019, 'validation', 'test'))
    endyear = pd.DatetimeIndex(dates[:, -1]).year.values
    # Keep the first rejection reason so the audit counts are additive.
    valid_quotes = (ask[:, [1, -1]] >= bid[:, [1, -1]]) & (bid[:, [1, -1]] > 0)
    valid_signal = (delta >= 0) & (delta <= 1) & (iv > 0) & (gamma >= 0)
    filters = {
        'early_IV': y < 2011,
        'right_edge': starts + HORIZON + 1 >= len(stock),
        'boundary': np.where(y < 2019, endyear > 2018, (y == 2019) & (endyear > 2019)),
        'expired': days_left[:, -1] <= 0,
        'bad_trade_quotes': ~valid_quotes.all(1),
        'missing_or_invalid_signal': ~valid_signal[:, :HORIZON].all(1),
    }
    reason = np.select(list(filters.values()), list(filters), default='used')
    audit = entries[['date', 'contract_id', 'expiration', 'strike']].assign(split=split, reason=reason)
    store(audit, 'audit')
    print(pd.crosstab(split, reason).to_string())
    use = reason == 'used'
    meta = audit.loc[use].copy().reset_index(drop=True)
    meta['start'] = dates[use, 1]
    meta['exit'] = dates[use, -1]
    train, validation, test = [np.where(meta.split == k)[0] for k in ['train', 'validation', 'test']]
    assert meta.exit.iloc[train].max() < meta.date.iloc[validation].min() and meta.exit.iloc[validation].max() < meta.date.iloc[test].min()
    print('split', len(train), len(validation), len(test))
    scale = 100 / spot[use, 1:2]
    px = spot[use, 1:] * scale
    moves = np.diff(px) + div[use, 2:] * scale
    base = (bid[use, 1] - ask[use, -1]) * scale[:, 0]
    mid = (bid[use, 1] + ask[use, 1] - (ask[use, -1] + bid[use, -1])) * scale[:, 0] / 2
    target = delta[use, :HORIZON]
    rv = np.log(stock.close).diff().rolling(21).std().values[windows[:, :HORIZON]] * np.sqrt(252)
    # Basic uses the first three columns. Full adds IV and spot-scaled gamma.
    raw = np.stack([
        np.log(spot[:, :HORIZON] / entries.strike.values[:, None]),
        days_left[:, :HORIZON], rv, iv[:, :HORIZON],
        gamma[:, :HORIZON] * spot[:, :HORIZON],
    ], axis=-1)[use]
    assert np.isfinite(raw).all() and np.isfinite(base).all()
    mu = raw[train].mean((0, 1))
    sd = raw[train].std((0, 1))
    X = np.clip((raw - mu) / sd, -6, 6)

    meta['premium_bid'] = bid[use, 1]
    meta['exit_ask'] = ask[use, -1]
    meta['spot_entry'] = spot[use, 1]
    meta['IV'] = raw[:, 0, 3]
    meta['rv'] = raw[:, 0, 2]
    return Sample(meta, train, validation, test, X, mu, sd, target, px, moves, base, mid)
