"""Сверка итоговых таблиц с прогнозами по точкам. Читает локальные данные, не меняет файлы."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as cfg  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_asset(asset):
    tables, data = cfg.TABLES_DIR, cfg.DATA_DIR / "processed"
    info = json.loads((tables / f"exp_info_{asset}.json").read_text())
    quality = pd.read_csv(tables / f"exp_quality_{asset}.csv").set_index("part")
    require(quality.volume_mismatches.sum() == info["volume_mismatches"], "Не сходится счётчик объёмов")
    dates = pd.read_csv(data / f"board_daily_{asset}.csv.gz", usecols=["date"])["date"].drop_duplicates().sort_values()
    positions = dict(zip(dates, range(len(dates))))
    fc = pd.read_csv(data / f"exp_forecast_results_{asset}.csv.gz")
    require((fc.origin >= cfg.TRAIN_RANGE[1]).all(), "Есть прогноз до завершения обучения")
    require((fc.date.map(positions) - fc.origin.map(positions) == fc.h).all(), "Ошибка горизонта")
    methods = ["gp", "gp_af", "gp_afq", "gp_dyn_af", "gp_dyn_g_afq", "cb_svi", "cb_ssvi", "cb_quad",
               "np", "moex_today", "hist"]
    cols = ["date", "expiry", "strike", "iv", "part", "scheme", "mask", *methods]
    res = pd.read_csv(data / f"exp_results_{asset}.csv.gz", usecols=cols)
    key = ["date", "expiry", "strike"]
    sync = pd.read_csv(data / f"trades_sync_{asset}.csv.gz")
    unique = res.drop_duplicates(key).merge(sync, on=key, how="left", validate="1:1")
    require((unique.vol_window == unique.vol_daily).all(), "В результатах осталась несверенная точка")
    require((unique.vol_sync <= unique.vol_daily).all(), "Превышение дневного объёма")
    np.testing.assert_allclose(unique.iv, unique.iv_sync, atol=1e-12)

    for part in ("test", "holdout", "holdout2"):
        tag = asset if part == "test" else f"{part}_{asset}"
        scores = pd.read_csv(tables / f"exp_rmse_{tag}.csv")
        forecast_scores = pd.read_csv(tables / f"exp_forecast_{tag}.csv")
        subset = fc[(fc.part == part) & (fc.h == 1)]
        require(len(subset) == info[part + "_points"] == quality.loc[part, "n"], f"Размер выборки {part}")
        require(not subset.duplicated(key).any(), f"Повторы в прогнозе {part}")
        observed = unique[unique.part == part].set_index(key)
        target = subset.set_index(key).reindex(observed.index)
        np.testing.assert_allclose(target.iv, observed.iv, atol=1e-12)
        for h, g in fc[fc.part == part].groupby("h"):
            for row in forecast_scores[forecast_scores.h == h].itertuples():
                require(row.n_points == len(g) and row.days == g.date.nunique(), "Размер выборки прогноза")
                err = 100 * (g[row.method] - g.iv)
                np.testing.assert_allclose([row.rmse, row.mae], [np.sqrt((err**2).mean()), err.abs().mean()])
        for (scheme, mask), g in res[res.part == part].groupby(["scheme", "mask"], dropna=False):
            sel = (scores.scheme == scheme) & (scores["mask"].isna() if pd.isna(mask) else scores["mask"] == mask)
            rows = scores[sel & scores.method.isin(methods)]
            require(set(rows.method) == set(methods), f"Неполная таблица {tag} {scheme} {mask}")
            for row in rows.itertuples():
                err = 100 * (g[row.method] - g.iv)
                require(len(err) == row.n_points and np.isfinite(err).all(), "Пропуски в оценках")
                np.testing.assert_allclose([row.rmse, row.mae], [np.sqrt((err**2).mean()), err.abs().mean()])
    arb = pd.read_csv(data / f"exp_arbitrage_days_{asset}.csv.gz")
    summary = pd.read_csv(tables / f"exp_arbitrage_{asset}.csv").set_index(["scenario", "method"])
    for pair, g in arb.groupby(["scenario", "method"]):
        row = summary.loc[pair]
        require(len(g) == info["test_days"], "Пропущены даты проверки ограничений")
        np.testing.assert_allclose([row.left_after, row.left_dense], [g.left_after.mean(), g.left_dense.mean()])
        if pair[0] == "sparse":
            np.testing.assert_allclose(row.zone_share, g.n_zone.sum() / g.n.sum())
            np.testing.assert_allclose(row.rmse_zone, 100 * np.sqrt(g.sq_zone.sum() / g.n_zone.sum()))
    raw = pd.read_csv(tables / f"exp_forecast_constraints_{asset}.csv")
    for row in raw.itertuples():
        require(row.days == fc[(fc.part == "test") & (fc.h == row.h)].date.nunique(), "Даты диагностики прогноза")
    print(asset, "проверено скрытых точек", len(res), "прогнозов", len(fc),
          "дней проверки с нарушениями после коррекции", int(arb.groupby("date").left_dense.any().sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", nargs="+", default=[cfg.ASSET, *cfg.EXTRA_ASSETS])
    for name in parser.parse_args().asset:
        check_asset(name)
