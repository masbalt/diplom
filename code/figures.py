"""Рисунки проекта. Только визуализация: читает сохранённые таблицы, ничего не пересчитывает.

Шрифт — Liberation Serif с кириллицей в формате TrueType. Формулы набраны STIX.
Рисунки сохраняются в PDF (вектор, для статьи и слайдов) и PNG (для README/отчёта).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e6e6", "white"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # синий, оранжевый, бирюзовый — фиксированный порядок

LABELS = {
    "hist": "вчерашняя кривая",
    "cb_quad": "квадратичная улыбка по сделкам дня",
    "cb_svi": "SVI по сделкам дня",
    "hist_cb": "вчерашняя кривая с простой поправкой",
    "moex_today": "кривая MOEX дня D (справочно)",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#9a9a9a", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.titlecolor": INK,
        "legend.frameon": False, "figure.dpi": 150,
    })


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def pilot_main(tables: Path, out: Path, asset: str) -> None:
    """Главный рисунок: ошибка восстановления скрытых сделок от доли скрытых сделок.

    Методы: лучший «только текущие сделки», «только вчерашняя кривая», «вчерашняя кривая + текущие сделки».
    Полосы — 95 % бутстреп-интервалы по дням. Размер подобран под слайд 16:9 (≈11.5 см в ширину).
    """
    c = pd.read_csv(tables / f"pilot_curve_{asset}.csv")
    info = json.loads((tables / f"pilot_info_{asset}.json").read_text())
    lines = [
        ("best_cb", SERIES[1], "-", r"только текущие сделки  $f(\mathcal{O}^{\mathrm{vis}}_t)$"),
        ("hist", SERIES[2], "--", r"только вчерашняя кривая  $S_{t-1}$"),
        ("hist_cb", SERIES[0], "-", r"вчерашняя кривая + текущие сделки  $f(\mathcal{O}^{\mathrm{vis}}_t, S_{t-1})$"),
    ]
    fig, ax = plt.subplots(figsize=(4.55, 2.95))
    for meth, color, ls, label in lines:
        d = c[c["method"] == meth].sort_values("mask")
        x = 100 * d["mask"]
        ax.fill_between(x, d["lo"], d["hi"], color=color, alpha=0.16, lw=0)
        ax.plot(x, d["rmse"], color=color, ls=ls, marker="o", ms=3.5, label=label, lw=1.7 if ls == "-" else 1.1)

    # Значения при наибольшей доле скрытия — главный результат.
    for meth, color in [("best_cb", SERIES[1]), ("hist_cb", SERIES[0])]:
        d = c[c["method"] == meth].set_index("mask")
        hi_m = d.index.max()
        ax.annotate(f"{d.loc[hi_m, 'rmse']:.2f}".replace(".", ","), (100 * hi_m, d.loc[hi_m, "rmse"]),
                    xytext=(5, 0), textcoords="offset points", va="center", color=color, fontsize=9,
                    fontweight="bold")
    # При наименьшей доле скрытия — подпись, только если различие статистически незначимо.
    lo_m = c["mask"].min()
    _, ci_lo, ci_hi = info["comparisons_rmse_diff_vp"][f"random_{lo_m}"]["hist_cb_minus_best_cb"]
    if ci_lo < 0 < ci_hi:
        y = c[(c["mask"] == lo_m) & c["method"].isin(["best_cb", "hist_cb"])]["rmse"].max()
        ax.annotate(f"при {100 * lo_m:.0f} %: различие незначимо", (100 * lo_m, y), xytext=(2, 16),
                    textcoords="offset points", fontsize=7.5, color=INK_2,
                    arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.5))

    vis = c[c["method"] == "hist_cb"].sort_values("mask")
    ax.set_xticks(100 * vis["mask"],
                  [f"{100 * m:.0f} %\n≈{v:.0f}" for m, v in zip(vis["mask"], vis["visible_median"])])
    ax.tick_params(labelsize=7.5)
    ax.set_xlim(4, 100)
    ax.set_ylim(0, None)
    ax.set_xlabel("доля скрытых точек $m$ и медиана числа видимых точек за день", fontsize=8)
    ax.set_ylabel("RMSE в скрытых точках, п.п. IV", fontsize=8)
    ax.legend(loc="upper left", fontsize=7, handlelength=2.0, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    save(fig, out, f"oslide_pilot_{asset}")


def pilot_all_methods(tables: Path, out: Path, asset: str) -> None:
    """Все методы, схема random (рисунок для отчёта и статьи)."""
    c = pd.read_csv(tables / f"pilot_curve_{asset}.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    spec = [("cb_svi", SERIES[1], "-"), ("cb_quad", SERIES[1], "--"), ("hist", SERIES[2], "-"),
            ("hist_cb", SERIES[0], "-"), ("moex_today", INK_2, ":")]
    for meth, color, ls in spec:
        d = c[c["method"] == meth].sort_values("mask")
        ax.plot(100 * d["mask"], d["rmse"], color=color, ls=ls, marker=None if ls == ":" else "o", ms=4,
                lw=1.2 if ls != "-" else 1.6, label=LABELS[meth])
    ax.set_xlabel("доля скрытых точек, %")
    ax.set_ylabel("RMSE в скрытых точках, п.п. IV")
    ax.set_title(f"Восстановление волатильности на {asset}", color=INK)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, out, f"pilot_masking_{asset}")


def pilot_figures(tables: Path, out: Path, asset: str) -> None:
    style()
    pilot_main(tables, out, asset)
    pilot_all_methods(tables, out, asset)


# --- основной эксперимент -------------------------------------------------------
# Предлагаемый метод на всех рисунках синий, толще остальных и первый в легенде.
# Методы сравнения серые и тонкие, между собой различаются оттенком, штрихом и маркером.
OURS, DARK, LIGHT = "#1f66c7", "#5f5f5f", "#9c9c9c"
EXP_STYLE = {
    "gp_af": (OURS, "-", "o", "предлагаемый метод"),
    "gp": (OURS, "-", "o", "предлагаемый метод"),
    "hist": (DARK, "-", "^", "вчерашняя кривая"),
    "cb_ssvi": (LIGHT, "--", "s", "SSVI по сделкам дня"),
    "cb_quad": (LIGHT, "--", "v", "квадратичная улыбка по сделкам дня"),
    "gp_cb": (LIGHT, "--", None, "гауссовский процесс без кривой"),
}
# На каждом рисунке только методы, о которых говорится рядом в тексте. Остальные есть в таблицах.
MAIN_LINES = ["cb_ssvi", "hist", "gp_af"]
GROUP_LINES = ["cb_quad", "hist", "gp_af"]
# На рисунке об устаревании истории кривая имеет возраст h дней, поэтому подписи другие.
LAG_LABELS = {"hist": "кривая без поправки", "gp": "предлагаемый метод"}


# Прогноз на h дней: два простых правила переноса и перенос с поправкой по сделкам.
FC_STYLE = {
    "fc_k": (DARK, "-", "^", "постоянный $k$"),
    "fc_x": (LIGHT, "--", "s", "постоянный $x$"),
    "fc_carry": (OURS, "-", "o", "предлагаемый прогноз"),
}


def _line(ax, x, y, meth: str, lo=None, hi=None, label: str | None = None, styles: dict | None = None) -> None:
    """Линия метода. Интервал рисуется только у предлагаемого метода, чтобы полосы не накладывались."""
    color, ls, marker, name = (styles or EXP_STYLE)[meth]
    ours = color == OURS
    if ours and lo is not None:
        ax.fill_between(x, lo, hi, color=OURS, alpha=0.12, lw=0)
    ax.plot(x, y, color=color, ls=ls, marker=marker, ms=3.6 if ours else 3.0, lw=1.6 if ours else 0.9,
            mfc=color if ours else "white", mew=0.8, label=label or name, zorder=3 if ours else 2)


def _legend(fig, ax, ncol: int = 3) -> None:
    """Общая легенда под панелями: предлагаемый метод первый и жирным."""
    pairs = sorted(zip(*ax.get_legend_handles_labels()), key=lambda p: not p[1].startswith("предлагаемый"))
    leg = fig.legend(*zip(*pairs), loc="lower center", ncol=ncol, handlelength=2.4, columnspacing=1.8, borderaxespad=0.1)
    leg.get_texts()[0].set_fontweight("bold")


def _rmse_axis(ax, lo: float = 0.0, step: float = 1.0) -> None:
    """Обычная шкала ошибки с равным шагом, общая для панелей с общей осью."""
    hi = max(a.dataLim.ymax for a in ax.get_shared_y_axes().get_siblings(ax))
    ax.set_ylim(lo, 1.05 * hi)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))


def exp_main(tables: Path, out: Path, asset: str) -> None:
    """Главный рисунок: ошибка восстановления при случайном скрытии и когда видны только
    N самых торгуемых контрактов. Полоса — 95 % бутстреп-интервал предлагаемого метода по дням."""
    r = pd.read_csv(tables / f"exp_rmse_{asset}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True)
    for ax, scheme in zip(axes, ["random", "topn"]):
        d = r[r["scheme"] == scheme]
        vis = d.drop_duplicates("mask").sort_values("mask")
        pos = {m: i for i, m in enumerate(vis["mask"])}
        for meth in MAIN_LINES:
            g = d[d["method"] == meth].sort_values("mask")
            _line(ax, g["mask"].map(pos), g["rmse"], meth, g["lo"], g["hi"])
        if scheme == "random":
            ax.set_xticks(list(pos.values()), [f"{100 * m:.0f}" for m in vis["mask"]])
            ax.set_xlabel("доля скрытых точек, %")
            ax.set_ylabel("RMSE, п.п. IV")
            ax.set_title("(а) случайное скрытие", loc="left")
        else:
            ax.set_xticks(list(pos.values()), [f"{m:.0f}" for m in vis["mask"]])
            ax.invert_xaxis()
            ax.set_xlabel("число видимых контрактов")
            ax.set_title("(б) самые торгуемые контракты", loc="left")
    _rmse_axis(axes[0])
    _legend(fig, axes[0])
    fig.tight_layout(pad=0.4, rect=(0, 0.09, 1, 1))
    save(fig, out, f"exp_main_{asset}")


def exp_breakdowns(tables: Path, out: Path, asset: str) -> None:
    """Ошибка по числу видимых сделок в той же серии, по сроку и по денежности."""
    spec = [("visible", "видимых точек в серии", "(а) видимые точки"),
            ("T", "дней до экспирации", "(б) срок серии"),
            ("z", r"денежность $|z|$", "(в) денежность")]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.5), sharey=True, width_ratios=[1, 1.45, 0.9])
    for ax, (name, xlabel, title) in zip(axes, spec):
        t = pd.read_csv(tables / f"exp_by_{name}_{asset}.csv")
        x = range(len(t))
        for meth in GROUP_LINES:
            _line(ax, x, t[meth], meth)
        ax.set_xticks(list(x), t["bucket"].astype(str))
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("RMSE, п.п. IV")
    _rmse_axis(axes[0])
    _legend(fig, axes[0])
    fig.tight_layout(pad=0.4, w_pad=1.4, rect=(0, 0.09, 1, 1))
    save(fig, out, f"exp_breakdowns_{asset}")


def exp_points(tables: Path, out: Path, asset: str) -> None:
    """Слайд: ошибка по числу видимых точек в серии, одна панель крупно."""
    t = pd.read_csv(tables / f"exp_by_visible_{asset}.csv")
    x = range(len(t))
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    for meth, label in [("cb_quad", "квадратичная улыбка"), ("hist", None), ("gp_af", None)]:
        _line(ax, x, t[meth], meth, label=label)
    ax.set_xticks(list(x), t["bucket"].astype(str))
    ax.set_xlabel("видимых точек в серии")
    ax.set_ylabel("RMSE, п.п. IV")
    _rmse_axis(ax)
    h, l = ax.get_legend_handles_labels()
    leg = ax.legend(h[::-1], l[::-1], loc="upper right", handlelength=2.4)
    leg.get_texts()[0].set_fontweight("bold")
    fig.tight_layout(pad=0.4)
    save(fig, out, f"exp_points_{asset}")


def exp_lags(tables: Path, out: Path, asset: str) -> None:
    """Устаревание истории: ошибка при вчерашней кривой возрастом h торговых дней."""
    t = pd.read_csv(tables / f"exp_lags_{asset}.csv")
    masks = sorted(t["mask"].unique())
    fig, axes = plt.subplots(1, len(masks), figsize=(5.5, 2.4), sharey=True)
    for ax, m, letter in zip(axes, masks, "абвг"):
        d = t[t["mask"] == m]
        lags = sorted(d["lag"].unique())
        pos = {h: i for i, h in enumerate(lags)}
        for meth in ["hist", "gp"]:
            g = d[d["method"] == meth].sort_values("lag")
            _line(ax, g["lag"].map(pos), g["rmse"], meth, g["lo"], g["hi"], LAG_LABELS[meth])
        color, ls, _, name = EXP_STYLE["gp_cb"]   # не зависит от возраста истории
        ax.axhline(d[d["method"] == "gp_cb"]["rmse"].iloc[0], color=color, ls=ls, lw=0.9, label=name)
        ax.set_xticks(list(pos.values()), [str(h) for h in lags])
        ax.set_xlabel("дней с расчёта кривой")
        ax.set_title(f"({letter}) скрыто {100 * m:.0f} % точек", loc="left")
    axes[0].set_ylabel("RMSE, п.п. IV")
    _rmse_axis(axes[0])
    _legend(fig, axes[0])
    fig.tight_layout(pad=0.4, rect=(0, 0.09, 1, 1))
    save(fig, out, f"exp_lags_{asset}")


def exp_example(tables: Path, out: Path, asset: str) -> None:
    """Пример одного дня: сделки всех серий, вчерашняя кривая и оценка метода до и после коррекции цен."""
    t = pd.read_csv(tables / f"exp_example_{asset}.csv", parse_dates=["date", "expiry"])
    curves, pts = t[t["kind"] == "curve"], t[t["kind"] != "curve"]
    series = sorted(curves["expiry"].unique())
    rows = -(-len(series) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=(5.5, 1.6 * rows + 0.6), squeeze=False)
    for ax, e in zip(axes.flat, series):
        c, q = curves[curves["expiry"] == e], pts[pts["expiry"] == e]
        k = 100 * c["k"]
        ax.fill_between(k, 100 * (c["gp"] - 2 * c["gp_sd"]), 100 * (c["gp"] + 2 * c["gp_sd"]), color=OURS, alpha=0.12, lw=0)
        ax.plot(k, 100 * c["hist"], color=DARK, lw=0.9, label="вчерашняя кривая")
        changed = (c["gp"] - c["gp_af"]).abs() > 0.0005   # пунктир только там, где коррекция изменила оценку
        ax.plot(k, 100 * c["gp"].where(changed), color=OURS, lw=0.9, ls=(0, (4, 2)), label="до коррекции цен")
        ax.plot(k, 100 * c["gp_af"], color=OURS, lw=1.6, label="предлагаемый метод")
        for kind, face, name in [("hidden", SURFACE, "скрытые точки"), ("visible", INK, "видимые точки")]:
            p = q[q["kind"] == kind]
            ax.scatter(100 * p["k"], 100 * p["iv"], s=9, facecolor=face, edgecolor=INK, linewidth=0.6, zorder=3, label=name)
        if q.empty:
            ax.text(0.5, 0.9, "наблюдений нет", transform=ax.transAxes, ha="center")
        y = 100 * pd.concat([c["hist"], c["gp"], c["gp_af"], q["iv"]])
        pad = 0.1 * (y.max() - y.min()) + 0.5
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.set_title(f"{round(365 * c['T'].iloc[0])} дн. до экспирации", loc="left")
    for ax in axes.flat[len(series):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$k=\ln(K/F)$, %")
    for ax in axes[:, 0]:
        ax.set_ylabel("IV, %")
    _legend(fig, axes[0, 0])
    fig.tight_layout(pad=0.4, h_pad=0.8, rect=(0, 0.1, 1, 1))
    save(fig, out, f"exp_example_{asset}")


def exp_day(tables: Path, out: Path, asset: str) -> None:
    """Слайд о данных: все наблюдения дня и вчерашняя кривая в каждой серии."""
    t = pd.read_csv(tables / f"exp_example_{asset}.csv", parse_dates=["date", "expiry"])
    curves, pts = t[t["kind"] == "curve"], t[t["kind"] != "curve"]
    series = sorted(curves["expiry"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(5.8, 2.55), squeeze=False)
    for ax, e in zip(axes.flat, series):
        c, q = curves[curves["expiry"] == e], pts[pts["expiry"] == e]
        ax.plot(100 * c["k"], 100 * c["hist"], color=DARK, lw=1.1, label="вчерашняя расчётная кривая $S_{t-1}$")
        ax.scatter(100 * q["k"], 100 * q["iv"], s=9, color=INK, lw=0, zorder=3, label=r"наблюдения дня $\mathcal{O}_t$")
        ax.set_title(f"срок {round(365 * c['T'].iloc[0])} дн., наблюдений {len(q)}", loc="left")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    for ax in axes[-1]:
        ax.set_xlabel(r"$k=\ln(K/F)$, %")
    for ax in axes[:, 0]:
        ax.set_ylabel("IV, %")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, handlelength=2.4, columnspacing=2.5, borderaxespad=0.1)
    fig.tight_layout(pad=0.4, h_pad=0.6, rect=(0, 0.08, 1, 1))
    save(fig, out, f"exp_day_{asset}")


def exp_surface(tables: Path, out: Path, asset: str) -> None:
    """Слайд об идее метода: вчерашняя поверхность, видимые наблюдения и оценка.

    Оценка есть только в сериях, это чёрные линии вдоль страйка. Между сериями поверхность проведена
    интерполяцией для наглядности. По оси страйков отложено x = k / sqrt(T), чтобы у серий была общая ось.
    """
    t = pd.read_csv(tables / f"exp_example_{asset}.csv")
    t["x"] = t["k"] / np.sqrt(t["T"])
    groups = [g.sort_values("x") for _, g in t[t["kind"] == "curve"].groupby("expiry")]
    root_t = np.sqrt([g["T"].iloc[0] for g in groups])
    x = np.linspace(-0.35, 0.35, 81)
    prev, new = (np.array([np.interp(x, g["x"], 100 * g[c]) for g in groups]) for c in ("hist", "gp_af"))
    f_prev, f_new = (PchipInterpolator(root_t, v, axis=0) for v in (prev, new))
    vis = t[(t["kind"] == "visible") & (t["x"].abs() <= 0.35)]
    floor, cmap, norm = 12, plt.get_cmap("RdBu_r"), Normalize(-4, 4)

    def panel(i: int, title: str):
        ax = fig.add_axes((0.306 * i + 0.012, 0.02, 0.29, 0.98), projection="3d", computed_zorder=False)
        ax.patch.set_alpha(0)
        ax.set(xlim=(x[0], x[-1]), ylim=(root_t[0], root_t[-1]), zlim=(floor, 36))
        ax.set_xticks([-0.28, 0, 0.28], ["$K<F$", "$K=F$", "$K>F$"])
        ax.set_yticks(root_t, [f"{365 * v * v:.0f}" for v in root_t])
        ax.set_zticks([15, 20, 25, 30, 35])
        ax.set_ylabel("срок, дн.", labelpad=-5)
        ax.text(x[-1], root_t[-1], 38, "IV, %", ha="center", fontsize=7)
        ax.tick_params(labelsize=7, pad=-3)
        ax.view_init(30, -62)
        ax.set_box_aspect((1.15, 1.25, 0.85), zoom=1.0)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((1, 1, 1, 0))
            a._axinfo["grid"].update(color="#dcdcdc", linewidth=0.4)
            a.line.set_linewidth(0.6)
        ax.set_title(title, y=0.95)
        return ax

    def surface(ax, f, lines, color) -> None:
        # Полосы между сериями рисуются от дальней к ближней, чтобы ближние закрывали дальние.
        z = 10
        ax.plot(x, np.full(len(x), root_t[-1]), lines[-1] + 0.12, color=INK, lw=0.9, zorder=z)
        for j in range(len(root_t) - 2, -1, -1):
            y = np.linspace(root_t[j + 1], root_t[j], 24)
            v = f(y)
            ax.plot_surface(*np.meshgrid(x, y), v, facecolors=color(y, v), rstride=1, cstride=1, linewidth=0,
                            antialiased=False, shade=False, zorder=z + 1, rasterized=True)
            for m in range(0, len(x), 10):
                ax.plot(np.full(len(y), x[m]), y, v[:, m] + 0.08, color=INK, lw=0.25, zorder=z + 2)
            ax.plot(x, np.full(len(x), root_t[j]), lines[j] + 0.12, color=INK, lw=0.9, zorder=z + 3)
            z += 4

    fig = plt.figure(figsize=(6.2, 2.25))
    surface(panel(0, "(а) вчерашняя поверхность $S_{t-1}$"), f_prev, prev, lambda y, v: np.full(v.shape + (4,), (0.92, 0.92, 0.92, 1.0)))
    ax = panel(1, r"(б) видимые наблюдения $\mathcal{O}_t^{\mathrm{vis}}$")
    for v in root_t:
        ax.plot([x[0], x[-1]], [v, v], [floor, floor], color="#aaaaaa", lw=0.5)
    px, py, pz = vis["x"], np.sqrt(vis["T"]), 100 * vis["iv"]
    for a, b, c in zip(px, py, pz):
        ax.plot([a, a], [b, b], [floor, c], color=INK, lw=0.5)
    ax.scatter(px, py, pz, s=10, color=INK, depthshade=False, zorder=5)
    ax = panel(2, r"(в) оценка $\hat\sigma_t$")
    surface(ax, f_new, new, lambda y, v: cmap(norm(v - f_prev(y))))
    ax.scatter(px, py, pz, s=9, color=INK, edgecolor="white", linewidth=0.4, depthshade=False, zorder=90)
    bar = fig.colorbar(ScalarMappable(norm, cmap), cax=fig.add_axes((0.938, 0.2, 0.01, 0.58)), ticks=[-4, -2, 0, 2, 4])
    bar.set_label("изменение за день, п.п.", labelpad=1)
    bar.ax.tick_params(labelsize=7, width=0.5, length=2)
    bar.outline.set_linewidth(0.5)
    save(fig, out, f"exp_surface_{asset}")


def exp_forecast(tables: Path, out: Path, asset: str) -> None:
    """Прогноз на h торговых дней: ошибка на сделках дня t + h и разность с переносом в координате k."""
    t = pd.read_csv(tables / f"exp_forecast_{asset}.csv")
    d = pd.read_csv(tables / f"exp_forecast_diff_{asset}.csv")
    lags = sorted(t["h"].unique())
    pos = {h: i for i, h in enumerate(lags)}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4))
    for meth in FC_STYLE:
        g = t[t["method"] == meth].sort_values("h")
        _line(axes[0], g["h"].map(pos), g["rmse"], meth, styles=FC_STYLE)
        g = d[(d["a"] == meth) & (d["b"] == "fc_k")].sort_values("h")
        if len(g):
            _line(axes[1], g["h"].map(pos), g["diff"], meth, g["lo"], g["hi"], styles=FC_STYLE)
    axes[1].axhline(0.0, color=FC_STYLE["fc_k"][0], lw=0.9)   # сам перенос в k — нулевая линия
    _rmse_axis(axes[0], lo=1.5, step=0.5)
    axes[0].set_ylabel("RMSE, п.п. IV")
    axes[0].set_title("(а) ошибка прогноза", loc="left")
    axes[1].set_ylabel("разность RMSE, п.п.")
    axes[1].set_title("(б) разность с постоянным $k$", loc="left")
    axes[1].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ",").replace("-", "−"))
    for ax in axes:
        ax.set_xticks(list(pos.values()), [str(h) for h in lags])
        ax.set_xlabel("горизонт $h$, торговых дней")
    _legend(fig, axes[0])
    fig.tight_layout(pad=0.4, rect=(0, 0.09, 1, 1))
    save(fig, out, f"exp_forecast_{asset}")


def experiment_figures(tables: Path, out: Path, asset: str) -> None:
    style()
    exp_main(tables, out, asset)
    exp_breakdowns(tables, out, asset)
    exp_points(tables, out, asset)
    exp_lags(tables, out, asset)
    if (tables / f"exp_example_{asset}.csv").exists():
        exp_example(tables, out, asset)
        exp_day(tables, out, asset)
        exp_surface(tables, out, asset)
    if (tables / f"exp_forecast_{asset}.csv").exists():
        exp_forecast(tables, out, asset)
