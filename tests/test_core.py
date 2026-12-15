"""Small arithmetic checks. No external files or market simulation required."""
import unittest
from types import SimpleNamespace
import numpy as np
from src.risk_measures import expected_shortfall
from src.strategies import fixed_band, pnl
from src.statistical_tests import hac


class TestRisk(unittest.TestCase):
    def test_fractional_tail(self):
        value, weights = expected_shortfall([1, 5, 3], .5)
        self.assertAlmostEqual(value, 13 / 3)
        np.testing.assert_allclose(weights, [0, 2/3, 1/3])

    def test_extreme_tail(self):
        self.assertAlmostEqual(expected_shortfall([-1, 4], .99)[0], 4)

    def test_invalid_inputs(self):
        for loss, alpha in [([], .5), ([np.nan], .5), ([1], 1)]:
            with self.assertRaises(ValueError):
                expected_shortfall(loss, alpha)

    def test_paired_identity(self):
        losses = np.arange(60.)
        np.testing.assert_allclose(hac(losses, losses, 21), 0)


class TestTrading(unittest.TestCase):
    def test_zero_width(self):
        delta = np.array([[.4, .45, .6]])
        np.testing.assert_allclose(fixed_band(delta, 0), delta)

    def test_hold_and_rebalance(self):
        delta = np.array([[.5, .45, .8, .2]])
        np.testing.assert_allclose(fixed_band(delta, .1), [[.4, .4, .7, .3]])

    def test_liquidation(self):
        data = SimpleNamespace(prices=np.array([[100, 102]]),
                               premium=np.array([-1]), moves=np.array([[2]]))
        profit, turnover = pnl(data, np.array([[.5]]), 10)
        np.testing.assert_allclose(turnover, [101])
        np.testing.assert_allclose(profit, [-.101])
