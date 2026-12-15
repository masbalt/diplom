"""Проверки к review.md для версии 1232eff. Нужны локальные данные и кэш ISS.

Запуск из корня проекта: python3 reports/review_checks.py
Отдельные проверки: python3 reports/review_checks.py forecast grid
Скрипт читает сохранённые результаты, выводит числа в терминал, сеть не использует.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "reports" / "tables"
sys.path.insert(0, str(ROOT / "code"))
from ivs import arbitrage, experiment, gp, intraday, pilot, recon, ssvi
from ivs.iss import ISSClient

REFORM = pd.Timestamp("2026-03-23")


def rmse(pred, actual):
    return 100 * np.sqrt(np.mean((pred - actual) ** 2))


def interval(rows, block):
    """Парный круговой блочный бутстреп разности RMSE на одних и тех же днях."""
    sq = rows[["fc_nn_long", "fc_x"]].sub(rows.iv, axis=0).mul(100).pow(2)
    daily = sq.assign(n=1).groupby(rows.date).sum().to_numpy()
    n = len(daily)
    starts = np.random.default_rng(42).integers(0, n, (5000, -(-n // block), 1))
    idx = ((starts + np.arange(block)) % n).reshape(5000, -1)[:, :n]
    a, b, count = daily[idx].sum(axis=1).T
    return np.quantile(np.sqrt(a / count) - np.sqrt(b / count), [0.025, 0.975])


def check_forecast(p):
    for asset in ("Si", "RTS"):
        fc = pd.read_csv(DATA / "processed" / f"exp_forecast_results_{asset}.csv.gz")
        for h, g in fc[fc.part == "test"].groupby("h"):
            early = g.origin < p["TRAIN_RANGE"][1]
            print(asset, h, "дней и точек до конца обучения", g[early].date.nunique(), early.sum())
            valid = g[~early]
            ratio = (valid["corr"] * (valid.today - valid.fc_x)).sum() / (valid["corr"] ** 2).sum()
            print("  коэффициент сдвига кривой на допустимых датах", round(ratio, 4))
            if h == 10:
                print("  интервалы по всем датам, блоки 1 и 10", interval(g, 1), interval(g, 10))
                print("  интервал по допустимым датам, блок 10", interval(valid, 10))


def check_grid(board, sync, p, params):
    smiles, prev, futures = experiment.day_context(board)
    raw = pilot.build_observations(board, sync, dict(p, GROSS_ERROR=np.inf), smiles)
    raw = raw[raw.date.between(*p["TEST_RANGE"])]
    obs = raw[(raw.iv - raw.today).abs() <= p["GROSS_ERROR"]]
    for g in (raw, obs):
        print("Точек, RMSE текущей и вчерашней кривой", len(g), rmse(g.today, g.iv), rmse(g["hist"], g.iv))
    listed = board[(365 * board["T"]).between(p["T_MIN_DAYS"], p["T_MAX_DAYS"])]
    listed = dict(tuple(listed.groupby("date")))
    model = partial(gp.predict, P=params["gp"])
    rows = []
    for day, group in obs.groupby("date"):
        group = group.reset_index(drop=True)
        sm = smiles[prev[day]]
        grid = experiment.day_grid(group, sm, p)
        rng = np.random.default_rng(int(day.strftime("%Y%m%d")) + 2)
        size = int(np.clip(round(p["ARB_MASK"] * len(group)), 1, len(group) - 1))
        vis, hid = experiment._split(group, rng.choice(len(group), size, replace=False))
        weight = experiment.gp_weight(vis, grid, params["gp"])
        _, after, iv, shift = experiment.repaired(model, vis, hid, grid, p, weight)
        tol = p["ARB_TICKS"] * p["TICK"] / futures[day]
        coarse = arbitrage.violations(grid, iv + shift, tol)

        # Удваиваем число интервалов без повторного решения линейной задачи.
        original = grid.assign(j=2 * grid.j)
        mid = original[original.j < original.groupby("expiry").j.transform("max")].copy()
        mid["j"] += 1
        mid["k"] = mid.j * (p["ARB_STEP"] / 2)
        mid["x"] = mid.k / mid.sqrtT
        for e, q in mid.groupby("expiry"):
            mid.loc[q.index, "hist"] = sm(e, q.k.to_numpy(), float(q["T"].iloc[0]))
        dense = pd.concat([original, mid]).sort_values(["T", "j"]).reset_index(drop=True)
        fine = model(vis, dense) + arbitrage.shift_points(grid, shift, dense)
        np.testing.assert_allclose(fine[dense.j % 2 == 0], iv + shift, atol=1e-10)
        check = arbitrage.violations(dense, fine, tol)

        full = experiment.day_grid(listed[day], sm, p)
        full_weight = experiment.gp_weight(vis, full, params["gp"])
        _, alt, _, _ = experiment.repaired(model, vis, hid, full, p, full_weight)
        under = listed[day].drop_duplicates("expiry").set_index("expiry").underlying
        inside = arbitrage.shift_points(grid, np.ones(len(grid)), hid) > 0
        rows.append(dict(coarse=coarse["butterfly_any"] or coarse["calendar_any"],
                         fine=check["butterfly_any"] or check["calendar_any"],
                         butterfly=check["butterfly_any"], calendar=check["calendar_any"],
                         omitted=grid.expiry.nunique() < len(under),
                         multiple=grid.expiry.map(under).nunique() > 1,
                         hidden=len(hid), outside=(~inside).sum(),
                         sq=np.sum((after - hid.iv)**2), alt=np.sum((alt - hid.iv)**2)))
    totals = pd.DataFrame(rows).sum()
    print("Сетка Si, дней", len(rows), totals.to_dict())
    print("RMSE двух сеток", 100 * np.sqrt(totals[["sq", "alt"]] / totals.hidden))


class OfflineCache(ISSClient):
    def _fetch(self, url):
        raise FileNotFoundError(f"В локальном кэше нет ответа для {url}")


def sync_day(job):
    day, prev_day, board_day, futures = job
    cache = OfflineCache(DATA / "cache" / "iss")
    candles = intraday.candles
    volumes = []

    def read_cached(client, market, secid, start, end):
        # Запрос в кэше охватывает обе даты. Отбор по времени идёт внутри synced_trade_iv.
        frame = candles(client, market, secid, prev_day.strftime("%Y-%m-%d"), end)
        if market == "options" and not frame.empty:
            old = frame.begin.between(prev_day + pd.Timedelta(hours=19), day + pd.Timedelta(hours=19),
                                      inclusive="left")
            new = frame.begin.between(*window, inclusive="left")
            volumes.append((day, secid, frame.volume[old].sum(), frame.volume[new].sum()))
        return frame

    window = (prev_day + pd.Timedelta(days=1), day + pd.Timedelta(days=1))
    with patch.object(intraday, "candles", read_cached), patch.object(intraday, "trading_window", return_value=window):
        return intraday.synced_trade_iv(cache, board_day, futures, prev_day, 1.0), volumes


def score_day(job):
    day, group, sm, p, kernel = job
    grid = experiment.day_grid(group, sm, p)
    model = partial(gp.predict, P=kernel)
    rows = []
    for scheme, m, _, idx in pilot.mask_configs(group, p):
        if scheme != "random" or m not in (0.1, 0.9):
            continue
        vis, hid = experiment._split(group, idx)
        weight = experiment.gp_weight(vis, grid, kernel)
        _, after, _, _ = experiment.repaired(model, vis, hid, grid, p, weight)
        baseline = ssvi.cb_ssvi(vis, hid, p["SSVI_RIDGE"], p["SSVI_FSCALE"])
        quad = recon.cb_quad(vis, hid, p["RIDGE"])
        rows.append(hid[["date", "iv"]].assign(mask=m, gp_af=after, cb_ssvi=baseline, cb_quad=quad))
    return pd.concat(rows, ignore_index=True)


def check_sessions(board, sync, p, params):
    smiles, prev, _ = experiment.day_context(board)
    fut = pd.read_csv(DATA / "raw" / "futures_daily_Si.csv.gz")
    futures = fut.drop_duplicates("SHORTNAME").set_index("SHORTNAME")["SECID"].to_dict()
    traded = board[(board.date >= REFORM) & (board.vol_otm > 0) &
                   (365 * board["T"]).between(p["T_MIN_DAYS"], p["T_MAX_DAYS"])]
    with ProcessPoolExecutor(4) as pool:
        jobs = ((d, prev[d], g, futures) for d, g in traded.groupby("date"))
        parts, volumes = zip(*pool.map(sync_day, jobs))
        rebuilt = pd.concat(parts, ignore_index=True)
        sums = pd.DataFrame([v for day in volumes for v in day], columns=["date", "secid_otm", "old", "new"])
        keys = ["date", "expiry", "strike"]
        refs = pd.read_csv(DATA / "processed" / "exp_forecast_results_Si.csv.gz",
                           parse_dates=["date", "expiry"], usecols=keys + ["h", "part"])
        base = refs[(refs.h == 1) & (refs.date >= REFORM)]
        audit = base.merge(traded, on=keys).merge(sums, on=["date", "secid_otm"])
        assert len(audit) == len(base)
        for label, g in audit.groupby("part"):
            print(label, "наблюдений, совпадений объёма до и после", len(g),
                  (g.old == g.vol_otm).sum(), (g.new == g.vol_otm).sum())
        combined = pd.concat([sync[sync.date < REFORM], rebuilt], ignore_index=True)
        obs = pilot.build_observations(board, combined, p, smiles)
        tasks = ((d, g, smiles[prev[d]], p, params["gp"]) for d, g in obs[obs.date >= REFORM].groupby("date"))
        new = pd.concat(pool.map(score_day, tasks), ignore_index=True)
    old = pd.read_csv(DATA / "processed" / "exp_results_Si.csv.gz", parse_dates=["date"],
                      usecols=["date", "iv", "scheme", "mask", "gp_af", "cb_ssvi", "cb_quad"])
    old = old[(old.scheme == "random") & old["mask"].isin([0.1, 0.9])]
    result = pd.concat([old[old.date < REFORM], new], ignore_index=True)
    for part in ("TEST_RANGE", "HOLDOUT_RANGE", "HOLDOUT2_RANGE"):
        print(part, "контракто-дней после пересборки", obs.date.between(*p[part]).sum())
        for label, frame in (("исходный", old), ("пробный", result)):
            for m, g in frame[frame.date.between(*p[part])].groupby("mask"):
                print(label, m, "ГП, SSVI, квадратичная улыбка",
                      rmse(g.gp_af, g.iv), rmse(g.cb_ssvi, g.iv), rmse(g.cb_quad, g.iv))


if __name__ == "__main__":
    choices = set(sys.argv[1:] or ["forecast", "grid", "sessions"])
    if choices - {"forecast", "grid", "sessions"}:
        raise SystemExit("Допустимые проверки: forecast grid sessions")
    config = json.loads((TABLES / "exp_info_Si.json").read_text())["params"]
    if "forecast" in choices:
        check_forecast(config)
    if choices & {"grid", "sessions"}:
        saved = json.loads((TABLES / "gp_params_Si.json").read_text())
        daily, synced = experiment.load(DATA, "Si")
        if "grid" in choices:
            check_grid(daily, synced, config, saved)
        if "sessions" in choices:
            check_sessions(daily, synced, config, saved)
