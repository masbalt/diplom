"""Единственная точка запуска: данные → синхронизация → пилот → основной эксперимент → рисунки.

    python code/main.py              # полный прогон (Si); из кэша ISS около часа
    python code/main.py --quick      # тестовый прогон пилота на одном месяце, результаты в reports/quick/
    python code/main.py --stages figures            # перерисовать рисунки и TeX-таблицы по сохранённым таблицам
    python code/main.py --stages forecast figures   # пересчитать только прогноз на h дней (без остального эксперимента)
    python code/main.py --stages summary figures    # пересчитать сводные таблицы по сохранённым результатам
    python code/main.py --asset RTS --stages data sync experiment   # проверка переносимости на RTS
    python code/main.py --stages quotes figures     # пересчитать проверку по срезам заявок (параметры — из прошлого расчёта)

Параметры — в code/config.py. Числа и таблицы для статьи и слайдов пишутся в paper/generated/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Расчёты распараллелены по дням; потоки линейной алгебры внутри каждого процесса только мешают.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg  # noqa: E402
import figures  # noqa: E402
from ivs import experiment, forecast, pilot, quotes, textables  # noqa: E402
from ivs.data import DEFAULT_TICK, build_boards, client_for, daily_dates  # noqa: E402
from ivs.intraday import sync_asset  # noqa: E402

STAGES = ["data", "sync", "pilot", "experiment", "figures"]
# Этапы, которые по умолчанию не запускаются: forecast — только прогноз на h дней без остального эксперимента;
# summary — пересчёт сводных таблиц RMSE и разностей по сохранённым результатам (методы не пересчитываются);
# quotes — проверка по срезам заявок с параметрами, сохранёнными прошлым расчётом (срезы копятся каждый день).
EXTRA_STAGES = ["forecast", "summary", "quotes"]
PARAMS = ["T_MIN_DAYS", "T_MAX_DAYS", "X_MAX", "REFERENCE_GAP", "MIN_POINTS_PER_DAY", "MASKS", "SEEDS",
          "WINGS_Z", "RIDGE", "NOISE", "TAU_LEVEL", "TAU_SLOPE", "TAU_SERIES", "N_BOOT"]
EXP_PARAMS = ["TRAIN_RANGE", "TEST_RANGE", "FAR_KEEP", "TOPN", "SSVI_RIDGE", "SSVI_FSCALE", "LAGS", "LAG_MASKS",
              "LAG_SEEDS", "ARB_Z_MAX", "ARB_STEP", "ARB_TICKS", "ARB_MASK", "ARB_IV_MIN", "ARB_IV_MAX",
              "BREAKDOWN_MASK", "COVER_LEVELS", "EXAMPLE_DATE", "EXAMPLE_MASK", "GAP_MASK", "HOLDOUT_RANGE",
              "HOLDOUT2_RANGE", "FC_LONG_RANGE",
              "FC_AR_WINDOW", "FC_GBM", "FC_NN", "FC_BUCKET_LAGS", "GUARD_GAP", "NP_EPOCHS", "NP_BATCH", "NP_LR", "NP_HUBER", "NP_SEEDS",
              "QUOTES_MAX_SPREAD"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="короткий тестовый прогон пилота (config.QUICK_RANGE)")
    ap.add_argument("--asset", default=cfg.ASSET, help="базовый актив (по умолчанию config.ASSET)")
    ap.add_argument("--stages", nargs="+", choices=STAGES + EXTRA_STAGES, default=STAGES)
    args = ap.parse_args()

    asset = args.asset
    main_asset = asset == cfg.ASSET
    if args.quick:
        mode, tag, (start, end) = "quick", f"{asset}_quick", cfg.QUICK_RANGE
        daily = ((pd.Timestamp(start) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"), end)
        sync_range = (start, end)
        tables, figs = cfg.ROOT / "reports" / "quick" / "tables", cfg.ROOT / "reports" / "quick" / "figures"
        tex = cfg.ROOT / "reports" / "quick" / "pilot_numbers.tex"
    else:
        mode, tag, (start, end), daily = "daily", asset, cfg.PILOT_RANGE, cfg.DAILY_RANGE
        sync_range = (cfg.TRAIN_RANGE[0], cfg.HOLDOUT2_RANGE[1])
        tables, figs = cfg.TABLES_DIR, cfg.FIGURES_DIR
        tex = cfg.TEX_NUMBERS if main_asset else tables / f"pilot_numbers_{asset}.tex"
    sync_name = f"trades_sync_{asset}" if mode == "daily" else f"trades_sync_{mode}_{asset}"
    params = {k: getattr(cfg, k) for k in PARAMS}
    t0 = time.time()

    if "data" in args.stages:
        dates = daily_dates(client_for(cfg.DATA_DIR), *daily, cfg.WORKERS_IO)
        build_boards(cfg.DATA_DIR, mode, asset, dates, cfg.WORKERS_IO)
        if mode == "daily":   # длинная история кривых для обучаемых моделей прогноза (сделки по ней не нужны)
            long_dates = daily_dates(client_for(cfg.DATA_DIR), *cfg.FC_LONG_RANGE, cfg.WORKERS_IO)
            build_boards(cfg.DATA_DIR, "long", asset, long_dates, cfg.WORKERS_IO)
    if "sync" in args.stages:
        sync_asset(cfg.DATA_DIR, asset, *sync_range, cfg.WORKERS_IO, mode=mode)
    if "pilot" in args.stages and (main_asset or args.quick):
        board = pd.read_csv(cfg.DATA_DIR / "processed" / f"board_{mode}_{asset}.csv.gz",
                            parse_dates=["date", "expiry"], low_memory=False)
        sync = pd.read_csv(cfg.DATA_DIR / "processed" / f"{sync_name}.csv.gz", parse_dates=["date", "expiry"])
        obs, res = pilot.run(board, sync, start, end, params, cfg.WORKERS_CPU)
        info = pilot.save(obs, res, tag, start, end, params, cfg.DATA_DIR, tables, tex)
        print(json.dumps({k: info[k] for k in ["period", "days", "points", "volume_mismatches"]}, ensure_ascii=False))
        print(pd.read_csv(tables / f"pilot_curve_{tag}.csv").query("method in ['best_cb', 'hist', 'hist_cb']")
              .round(3).to_string(index=False))
    if {"experiment", "forecast"} & set(args.stages) and not args.quick:
        p = {**params, **{k: getattr(cfg, k) for k in EXP_PARAMS}, "TICK": DEFAULT_TICK[asset]}
        board, sync = experiment.load(cfg.DATA_DIR, asset)
        context = experiment.day_context(board)
        # Прогноз на h дней; из него же — начальное приближение динамического варианта (колонка dyn).
        guarded, removed = forecast.guard_curves(context[0], forecast.traded_pairs(board), p)
        long = forecast.long_history(cfg.DATA_DIR, asset, board, context[0])
        obs, fc, fc_models = forecast.run(experiment.observations(board, sync, p), context[0], context[1],
                                          forecast.calendar(board), p, cfg.WORKERS_CPU, guarded, long)
        forecast.save(fc, fc_models, asset, p, cfg.DATA_DIR, tables,
                      guard=(removed, forecast.guard_effect(obs, removed, context[1])))
        experiment.forecast_constraints(obs, context, p, fc_models).to_csv(
            tables / f"exp_forecast_constraints_{asset}.csv", index=False)
        print(f"forecast done in {time.time() - t0:.0f} s: phi =", {h: round(v, 3) for h, v in fc_models["phi"].items()})
    if "experiment" in args.stages and not args.quick:
        models = {**experiment.train(obs, p, cfg.WORKERS_CPU), "fc": fc_models}
        print(f"train done in {time.time() - t0:.0f} s:", json.dumps({k: round(v, 4) for k, v in models["gp"].items()}))
        quotes.run(obs, context, p, models, cfg.DATA_DIR / "live" / asset, asset, tables)
        res = experiment.run(obs, context, p, models, cfg.WORKERS_CPU, guarded)
        lags = experiment.run_lags(obs, p, models, cfg.WORKERS_CPU)
        arb = experiment.run_arbitrage(obs, context, p, models, cfg.WORKERS_CPU)
        example = experiment.example_day(obs, context, p, models) if main_asset else None
        info = experiment.save(obs, res, models, lags, arb, asset, p, cfg.DATA_DIR, tables, example)
        print(json.dumps({k: v for k, v in info.items() if k != "params"}, ensure_ascii=False))
        print(pd.read_csv(tables / f"exp_rmse_{asset}.csv").pivot_table(index=["scheme", "mask"], columns="method",
                                                                         values="rmse").round(2).to_string())
    if "summary" in args.stages and not args.quick:
        p = {**params, **{k: getattr(cfg, k) for k in EXP_PARAMS}, "TICK": DEFAULT_TICK[asset]}
        res = pd.read_csv(cfg.DATA_DIR / "processed" / f"exp_results_{asset}.csv.gz", parse_dates=["date", "expiry"])
        experiment.summary_tables(res, asset, p, tables)
    if "quotes" in args.stages and not args.quick:
        p = {**params, **{k: getattr(cfg, k) for k in EXP_PARAMS}, "TICK": DEFAULT_TICK[asset]}
        board, sync = experiment.load(cfg.DATA_DIR, asset)
        context = experiment.day_context(board)
        saved = json.loads((tables / f"gp_params_{asset}.json").read_text())
        fc = {**saved["fc"], "phi": {int(h): v for h, v in saved["fc"]["phi"].items()}}
        obs = forecast.add_prior(experiment.observations(board, sync, p), context[0], context[1], fc["resid"], fc["phi"][1])
        q = quotes.run(obs, context, p, {"gp_dyn": saved["gp_dyn"], "fc": fc}, cfg.DATA_DIR / "live" / asset, asset, tables)
        print(q if q is not None else "no quote snapshots")
    if "figures" in args.stages and (main_asset or args.quick):
        figures.pilot_figures(tables, figs, tag)
        if not args.quick:
            figures.experiment_figures(tables, figs, asset)
            textables.write(tables, cfg.TEX_NUMBERS.parent, asset, cfg.EXTRA_ASSETS)
        print(f"figures -> {figs}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
