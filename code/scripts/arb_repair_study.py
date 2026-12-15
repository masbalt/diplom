"""Выбор способа исправления арбитража по обучающему периоду (тест и контрольные периоды не используются).

Параметры ядра предлагаемого метода оцениваются на первых девяти месяцах обучающего периода
(до FIT_END), способы исправления сравниваются на последних трёх (с VAL_START) во всех двенадцати
сценариях скрытия. Способы: линейная задача с весами 1/sd (``lp``, как в основном эксперименте),
квадратичная с теми же весами (``qp``) и квадратичная без весов (``qp_nowt``).

Пишет reports/tables/arb_repair_train_{asset}.csv: RMSE по сценариям и цену исправления
(разность RMSE с прогнозом без исправления, п.п.).

    python code/scripts/arb_repair_study.py --asset Si
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402
from ivs import arbitrage, experiment, gp  # noqa: E402
from ivs.data import DEFAULT_TICK  # noqa: E402
from main import EXP_PARAMS, PARAMS  # noqa: E402

FIT_END, VAL_START = pd.Timestamp("2025-06-30"), pd.Timestamp("2025-07-01")
VARIANTS = {"lp": ("lp", True), "qp": ("qp", True), "qp_nowt": ("qp", False)}   # способ, веса 1/sd


def run_day(job: tuple, p: dict, P: dict) -> pd.DataFrame:
    obs, s_prev, listed = job
    obs = obs.reset_index(drop=True)
    grid = experiment.day_grid(listed, s_prev, p)
    out = []
    for scheme, param, seed, hid_idx in experiment.mask_configs(obs, p):
        vis, hid = experiment._split(obs, hid_idx)
        iv = np.clip(gp.predict(vis, grid, P), p["ARB_IV_MIN"], p["ARB_IV_MAX"])
        w = experiment.gp_weight(vis, grid, P)
        res = hid[["date", "iv"]].copy()
        res["scheme"], res["mask"], res["seed"] = scheme, param, seed
        res["gp"] = gp.predict(vis, hid, P)
        interpolate = arbitrage.PriceInterpolator(grid, hid)
        for name, (how, weighted) in VARIANTS.items():
            fixed = arbitrage.repair(grid, iv, w if weighted else None, how)
            res[name] = interpolate(fixed, res["gp"])
        out.append(res)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asset", default=cfg.ASSET)
    args = ap.parse_args()
    asset, t0 = args.asset, time.time()
    p = {**{k: getattr(cfg, k) for k in PARAMS}, **{k: getattr(cfg, k) for k in EXP_PARAMS},
         "TICK": DEFAULT_TICK[asset]}
    board, sync = experiment.load(cfg.DATA_DIR, asset)
    obs = experiment.observations(board, sync, p)
    smiles, prev, _, listed = experiment.day_context(board)
    train = obs[obs["part"] == "train"]
    fit, val = train[train["date"] <= FIT_END], train[train["date"] >= VAL_START]
    P = gp.fit([gp.arrays(g, "hist") for _, g in fit.groupby("date")])
    jobs = [(g, smiles[prev[d]], listed[d]) for d, g in val.groupby("date")]
    with ProcessPoolExecutor(cfg.WORKERS_CPU) as pool:
        res = pd.concat(pool.map(partial(run_day, p=p, P=P), jobs, chunksize=2), ignore_index=True)
    rows = []
    for (scheme, m), r in res.groupby(["scheme", "mask"], dropna=False):
        rmse = {k: 100 * np.sqrt(((r[k] - r["iv"]) ** 2).mean()) for k in ["gp", *VARIANTS]}
        rows.append({"scheme": scheme, "mask": m, "days": r["date"].nunique(), "n": len(r),
                     **{f"rmse_{k}": v for k, v in rmse.items()},
                     **{f"cost_{k}": rmse[k] - rmse["gp"] for k in VARIANTS}})
    t = pd.DataFrame(rows)
    out = cfg.ROOT / "reports" / "tables" / f"arb_repair_train_{asset}.csv"
    t.to_csv(out, index=False)
    print(t.round(3).to_string(index=False))
    print(f"{out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
