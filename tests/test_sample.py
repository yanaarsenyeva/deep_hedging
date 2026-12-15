"""Integration checks on the historical archive, when available."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.data_preparation import load_sample
from src.strategies import pnl


@unittest.skipUnless(Path("real_sample.zip").exists(), "Local SPY archive required")
class TestSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.data = load_sample("real_sample.zip", Path(folder))

    def test_time_boundaries(self):
        d = self.data
        for earlier, later in [(d.train, d.validation), (d.validation, d.test)]:
            self.assertLess(d.meta.exit.iloc[earlier].max(), d.meta.date.iloc[later].min())

    def test_lag(self):
        m = self.data.meta
        self.assertTrue(((m.date < m.start) & (m.start < m.exit) & (m.exit < m.expiration)).all())

    def test_unhedged(self):
        d = self.data
        profit, turnover = pnl(d, np.zeros_like(d.delta), 10)
        np.testing.assert_allclose(profit, d.premium)
        np.testing.assert_allclose(turnover, 0)
