"""Проверки доступности информации на момент оценки и границ коррекции."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from ivs import arbitrage, experiment, forecast, gp, intraday, neural, pilot  # noqa: E402

D = pd.Timestamp


class TradingDayTest(unittest.TestCase):
    def test_windows_and_expiry(self):
        window = intraday.trading_window
        self.assertEqual(window(D("2026-03-20"), D("2026-03-19")),
                         (D("2026-03-19 19:00"), D("2026-03-20 19:00")))
        self.assertEqual(window(D("2026-03-23"), D("2026-03-20")),
                         (D("2026-03-21"), D("2026-03-24")))
        self.assertEqual(window(D("2026-04-14"), D("2026-04-13")),
                         (D("2026-04-14"), D("2026-04-15")))
        self.assertEqual(intraday.expiry_at(D("2026-03-19")), D("2026-03-19 18:50"))
        self.assertEqual(intraday.expiry_at(D("2026-03-26")), D("2026-03-26 19:00"))
        self.assertGreater(intraday.day_available_at(D("2026-04-14")), D("2026-04-14 23:49"))

    def test_same_minute_and_volume_before_filters(self):
        dates = pd.to_datetime(["2026-04-13 22:10", "2026-04-14 10:00", "2026-04-14 10:01",
                                "2026-04-14 21:00", "2026-04-15 00:00"])
        opt = pd.DataFrame(dict(begin=dates, volume=[35, 3, 5, 6, 11], close=3000.0))
        fut = opt.drop(index=2).assign(close=80000.0)
        b = pd.DataFrame([dict(date=D("2026-04-14"), underlying="Si", secid_otm="call",
                               expiry=D("2026-06-18"), strike=80000, F=80000, vol_otm=14)])
        with patch.object(intraday, "candles", side_effect=[fut, opt]):
            row = intraday.synced_trade_iv(None, b, {"Si": "SiM6"}, D("2026-04-13"), 1).iloc[0]
        self.assertEqual((row.vol_window, row.vol_sync, row.n_unmatched, row.n_candles), (14, 9, 1, 2))

    def test_current_curve_does_not_select_targets_or_wings(self):
        prev, today = D("2026-04-13"), D("2026-04-14")
        b = pd.DataFrame(dict(date=[prev, today]))
        s = pd.DataFrame(dict(date=today, expiry=D("2026-05-14"), k_sync=[0, .07, .01],
                              iv_sync=[.2, .5, .25], vol_window=[1, 1, 2], vol_daily=[1, 1, 1]))
        params = dict(vars(config), MIN_POINTS_PER_DAY=2)
        def curve(v):
            return lambda e, k, t: np.full_like(k, v)
        results = []
        for v in (.2, .8, np.nan):
            q = pilot.build_observations(b, s, params, {prev: curve(.2), today: curve(v)})
            self.assertEqual(q.iv.tolist(), [.2, .5])
            self.assertEqual(q.attrs["volume_mismatches"], 1)
            wings = [idx for name, _, _, idx in pilot.mask_configs(q, params) if name == "wings"]
            self.assertEqual(wings[0].tolist(), [1])
            results.append(q.z.tolist())
        self.assertEqual(results, [results[0]] * 3)


class EnsembleTest(unittest.TestCase):
    def test_same_variant_with_other_weights(self):
        state = {k: v.numpy() for k, v in neural.Net().state_dict().items()}
        first = [state]
        second = [dict(state, **{"free.2.bias": np.array([3.], dtype=np.float32)})]
        with patch.object(neural, "_nets", {}):
            nets = neural._load("np", first)
            self.assertIs(neural._load("np", first), nets)
            other = neural._load("np", second)
            self.assertIsNot(other, nets)
            self.assertEqual(other[0].free[2].bias.item(), 3.)


class OriginTest(unittest.TestCase):
    def test_holdout_begins_at_fitted_origin(self):
        cutoff = D("2025-09-30")
        f = pd.DataFrame(dict(date=pd.to_datetime(["2025-09-30", "2025-10-01", "2025-10-01"]),
                              origin=pd.to_datetime(["2025-09-27", "2025-09-29", "2025-09-30"]),
                              part=["train", "test", "test"]))
        self.assertEqual(forecast.eligible_frames(f, cutoff).index.tolist(), [0, 2])
        with self.assertRaises(ValueError):
            forecast.eligible_frames(f.assign(origin=f.date), cutoff)

    def test_validation_does_not_overlap_training_labels(self):
        dates = pd.date_range("2025-09-01", periods=30)
        L = pd.DataFrame(dict(date=dates, expiry=D("2025-12-18"), lvl=np.arange(len(dates))))
        cal = {"dates": dates, "pos": dict(zip(dates, range(len(dates))))}
        _, fit, early, val = forecast.nn_split(L, cal, 5, dates[-1], 10)
        self.assertEqual(fit.sum(), 25)
        self.assertLess(np.flatnonzero(early).max() + 5, np.flatnonzero(val).min())
        self.assertEqual(val.sum(), 5)


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.p = vars(config)
        self.series = pd.DataFrame(dict(expiry=pd.to_datetime(["2026-05-14", "2026-07-16", "2027-03-18"]),
                                        T=np.array([30, 93, 338]) / 365, underlying=["M", "U", "H"]))
        self.grid = experiment.day_grid(self.series, lambda e, k, t: np.full_like(k, .22), self.p)

    def test_hidden_series_does_not_change_prediction(self):
        self.assertEqual(self.grid.expiry.nunique(), 2)
        vis = self.grid.iloc[[0, 3, 8]].assign(n_candles=2, iv=[.29, .20, .22])
        def method(v, h):
            return gp.predict(v, h, gp.INIT)
        for how in ("lp", "qp"):
            values = []
            for indices in ([2], [2, -1]):
                hid = self.grid.iloc[indices].assign(iv=1.5)
                _, fixed, _, _ = experiment.repaired(method, vis, hid, self.grid, self.p, how=how)
                values.append(fixed[0])
            self.assertAlmostEqual(*values)

    def test_dense_surface_and_outside(self):
        dense = arbitrage.refined_grid(self.grid)
        iv = np.where(self.grid["T"] < .1, .6, .2)
        iv[4] = 1.0
        for how in ("lp", "qp"):
            fixed = arbitrage.repair(self.grid, iv, method=how)
            query = pd.concat([dense, dense.iloc[[0]].assign(k=-2.)])
            interp = arbitrage.PriceInterpolator(self.grid, query)
            raw = pd.Series(.92, index=query.index)
            out = interp(fixed, raw)
            np.testing.assert_array_equal(raw.to_numpy(), .92)
            self.assertEqual(out[-1], .92)
            np.testing.assert_allclose(out[:-1][dense.j % 2 == 0], fixed)
            check = arbitrage.violations(dense, out[:-1], 1e-7)
            self.assertFalse(check["butterfly_any"] or check["calendar_any"])
            self.assertGreater(check["cross_pairs"], 0)
            self.assertEqual(check["same_pairs"], 0)
