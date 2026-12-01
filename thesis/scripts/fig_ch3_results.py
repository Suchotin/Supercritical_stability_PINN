"""Рисунки главы 3, восьмая редакция (06.10.2026). Оформление — scripts/vkr_style.py (ГОСТ 7.32-2017, п. 6.5;
Р 50-77-88; ГОСТ 2.303-68; ГОСТ 8.417-2024): ширина 165 мм, вставка без масштабирования, обозначение величины у
середины шкалы, единица в конце шкалы, десятичная запятая, кривые различимы в оттенках серого.

Данные (work/chapter3/verification/report_fk; копии с сервера):
  ch3_v8.json      — числа восьмой редакции (ch3_v8.py): метод изготовленных решений, сетки, постоянная мощность,
                     заданная точность интегрирования, расписание окон, мода;
  ch3_numbers.json — циклы развитых колебаний; ch3_tables.json — расход до колебаний;
  data/mms/<режим>/mms_errors.csv; data/grid/FK_<режим>_n<N>_<TAG>.npz — численное решение;
  data/eigs/FK_<режим>.json — собственные значения квазистационарных режимов;
  data/pinn_ramp/<режим>/results_v2 (results_v2_fresh для N_SPC = 2,0 и 2,5) — нейросетевое решение;
  data/fixed, data/pinn_fixed, data/pinn_fixed_960 — расчёты при постоянной мощности;
  work/chapter3/verification/tempa/data/tempa_series.npz — выполненные ранее расчёты по программе ТЕМПА-СК.
Запуск: /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_results.py [имя_функции ...]
Результат — figures/chapter3/ch3_*.pdf (и .png для просмотра в /tmp/ch3fig). Прежняя версия — git 801ec5b.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vkr_style import *  # noqa: E402,F401,F403

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"figures"/"chapter3"
PNG = Path("/tmp/ch3fig")
REP = ROOT/"work/chapter3/verification/report_fk"
DATA = REP/"data"
TEMPA = ROOT/"work/chapter3/verification/tempa/data/tempa_series.npz"
TAG = "Radau_rtol1e-10_atol1e-12_ms0.05"
CASES = [("K20_N0p5", 20, 0.5), ("K20_N1p0", 20, 1.0), ("K20_N1p5", 20, 1.5), ("K20_N2p0", 20, 2.0),
         ("K20_N2p5", 20, 2.5), ("K10_N1p5", 10, 1.5), ("K05_N1p5", 5, 1.5), ("K02_N1p5", 2, 1.5)]
KN = {c: (k, n) for c, k, n in CASES}
OSC = [c for c, _, _ in CASES if c != "K02_N1p5"]
SUB = {c: ("results_v2_fresh" if c in ("K20_N2p0", "K20_N2p5") else "results_v2") for c, _, _ in CASES}
CNT = 0.1285075/76444.66                     # β_pc/c_p,pc: N_TPC = CNT·Q/ṁ_in
V8 = json.load(open(REP/"ch3_v8.json"))
NUMS = json.load(open(REP/"ch3_numbers.json"))
TABS = json.load(open(REP/"ch3_tables.json"))
TZ = np.load(TEMPA)
ON_NUM = {c: V8["grid"][c]["on_t"]["vals"][2] for c in OSC}
ON_T = {"K20_N0p5": 2499.7, "K20_N1p0": 1620.7, "K20_N1p5": 1107.6, "K20_N2p0": 1764.4, "K20_N2p5": 1431.8,
        "K10_N1p5": 1103.6, "K05_N1p5": 1360.0}
# моменты возникновения колебаний в нейросетевом решении (прогон V5) — work/chapter3_rb/rb_tables.json
ON_P = {c: json.load(open(ROOT/"work/chapter3_rb/rb_tables.json"))["pinn_ramp"]["rows"][c].get("on_t") for c in OSC}
T_TH = {c: V8["grid"][c]["t_th"]["vals"][2] for c in OSC}


def fmt(x, nd=1):
    return f"{x:.{nd}f}".replace(".", "{,}")


def reg_text(case, both=False):
    k, n = KN[case]
    s = f"$N_{{\\mathrm{{SPC}}}}={fmt(n)}$"
    return (f"$K_{{\\mathrm{{out}}}}={k}$, " + s) if both or k != 20 else s


def integ(case, n=128):
    z = np.load(DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz")
    return z["grid_tau"] + 2.0, z["grid_mdot_in"]


def pinn(case):
    """Расход на входе нейросетевого решения, кг/с: прогон V5 (work/chapter3_rb/data_v5, как
    rb_analysis.pinn_series); прежние расчёты results_v2 в главе 3 с 10.10.2026 не используются."""
    z = np.load(ROOT/"work/chapter3_rb/data_v5/v5_inlet.npz")
    tau, i = np.unique(np.round(z[f"{case}__tau"], 9), return_index=True)
    kf = float(np.load(DATA/"verify"/f"states_{case}.npz")["K_FLOW"])
    return tau + 2.0, z[f"{case}__Gin"][i]*kf


def tempa(case):
    return (TZ[f"{case}__t"], TZ[f"{case}__m_in"], TZ[f"{case}__power"], TZ[f"{case}__ntpc_xlsx"])


def power(case, t):
    tt, _, q, _ = tempa(case)
    return np.interp(t, tt, q)                # за концом расчёта по программе ТЕМПА-СК мощность постоянна


def ntpc(case, t, m):
    return CNT*power(case, t)/m


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    PNG.mkdir(exist_ok=True)
    fig.savefig(OUT/f"{name}.pdf")
    fig.savefig(PNG/f"{name}.png", dpi=110)
    print(name, "ok", np.round(fig.get_size_inches()/MM, 1))
    plt.close(fig)


def nice_step(span, max_labels=6):
    """Наименьший «круглый» шаг шкалы, при котором чисел не больше max_labels."""
    for st in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if span/st <= max_labels - 1:
            return st
    return 2000


def vline(ax, x, **kw):
    d = dict(AUX)
    d.update(kw)
    ax.axvline(x, **d)


def log_n_axis(ax, lo=26, hi=620, ticks=(32, 64, 128, 256, 512)):
    ax.set_xscale("log", base=2)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(ticker.FixedLocator(list(ticks)))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def corner(ax, i, text="", where="upper left"):
    x, ha = (0.02, "left") if "left" in where else (0.98, "right")
    y, va = (0.96, "top") if "upper" in where else (0.04, "bottom")
    ax.text(x, y, LETTERS[i] + ")" + (" " + text if text else ""), transform=ax.transAxes, ha=ha, va=va, fontsize=10.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


# ============================================================================== 1. метод изготовленных решений
def ch3_mms():
    rows = list(csv.DictReader(open(DATA/"mms"/"K20_N2p0"/"mms_errors.csv")))

    def get(test, eq, q, norm):
        sel = sorted([r for r in rows if (r["test"], r["equation"], r["quantity"], r["norm"]) == (test, eq, q, norm)],
                     key=lambda r: int(r["N"]))
        return np.array([int(r["N"]) for r in sel]), np.array([float(r["error"]) for r in sel])
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 82*MM))
    ax = axes[0]
    for (args, lab), st in zip([(("steady_solution", "G", "all_cv", "L2"), r"$\varepsilon(G)$"),
                                (("steady_solution", "G_in", "inlet_flux", "abs"), r"$\varepsilon(G_{\mathrm{in}})$"),
                                (("steady_solution", "h", "all_cv", "L2"), r"$\varepsilon(h)$"),
                                (("steady_solution", "h", "first_cv", "abs"), r"$\varepsilon(h_1)$")], SERIES):
        n, e = get(*args)
        ax.plot(n, e, label=lab, **st)
    nn = np.array([32, 512])
    ax.plot(nn, 1.2e-1*32/nn, color="k", ls=DOTTED, lw=1.0, label=r"$\propto N^{-1}$")
    log_n_axis(ax)
    log_ticks(ax, "y", -5, 0)
    axis_quantity(ax, "x", "$N$", log_format="plain")
    axis_quantity(ax, "y", r"$\varepsilon$")
    ax.legend(loc="lower left", ncol=2, handlelength=2.6)
    panel_letter(ax, 0)
    ax = axes[1]
    for (args, lab), st in zip([(("residual", "mass", "interior_cv", "L2"), r"$\psi_{\mathrm{m}}$"),
                                (("residual", "energy", "interior_cv", "L2"), r"$\psi_{\mathrm{E}}$"),
                                (("residual", "momentum", "integral", "L2"), r"$\psi_{\mathrm{p}}$")], SERIES):
        n, e = get(*args)
        ax.plot(n, e, label=lab, **st)
    for args in [("residual", "mass", "first_cv", "abs_max"), ("residual", "energy", "first_cv", "abs_max")]:
        n, e = get(*args)
        ax.plot(n, e, color="0.35", ls=DASHED, marker="D", mfc="white", ms=4.5, lw=1.2)
    ax.plot([], [], color="0.35", ls=DASHED, marker="D", mfc="white", ms=4.5, lw=1.2,
            label=r"$\psi_{\mathrm{m},1}$, $\psi_{\mathrm{E},1}$")
    ax.plot(nn, 4e-1*32/nn, color="k", ls=DOTTED, lw=1.0, label=r"$\propto N^{-1}$")
    log_n_axis(ax)
    log_ticks(ax, "y", -5, 0)
    axis_quantity(ax, "x", "$N$", log_format="plain")
    axis_quantity(ax, "y", r"$\psi$")
    ax.legend(loc="lower left", ncol=2, handlelength=2.6)
    panel_letter(ax, 1)
    save(fig, "ch3_mms")


# ============================================================================== 2. сходимость по сетке
def ch3_grid():
    G = V8["grid"]
    grids = np.array([61, 64, 128, 256, 512])
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 82*MM))
    for ax, key, lo, hi in ((axes[0], "mean", -4, 0), (axes[1], "ntpc_th", -2, 1)):
        first = True
        for c, _, _ in CASES:
            d = G[c].get(key)
            if not d or d.get("ext") is None:
                continue
            v = np.array(d["vals"], float)
            ax.plot(grids, 100*np.abs(v/d["ext"] - 1), color="0.40", lw=0.9, marker="o", ms=3.5, mfc="white",
                    label="режимы" if first else None)
            first = False
        nn = np.array([61, 512])
        ref = 100*abs(G["K20_N1p0"][key]["vals"][2]/G["K20_N1p0"][key]["ext"] - 1)*128/nn
        ax.plot(nn, ref*3, color="k", ls=DASHED, lw=1.2, label=r"$\propto N^{-1}$")
        log_n_axis(ax, 50, 620, (64, 128, 256, 512))
        log_ticks(ax, "y", lo, hi)
        axis_quantity(ax, "x", "$N$", log_format="plain")
        ax.legend(loc="lower left")
    axis_quantity(axes[0], "y", r"$\delta_{\dot m}$", "%")
    axis_quantity(axes[1], "y", r"$\delta_{\mathrm{th}}$", "%")
    panel_letter(axes[0], 0)
    panel_letter(axes[1], 1)
    save(fig, "ch3_grid")


# ============================================================================== 3. возникновение колебаний в численном решении
STY7 = [dict(color="#000000", ls=SOLID, marker="o"), dict(color="#0072B2", ls=DASHED, marker="s"),
        dict(color="#D55E00", ls=DASHDOT, marker="^"), dict(color="#009E73", ls=DASHDOTDOT, marker="v"),
        dict(color="#CC79A7", ls=SOLID, marker="D"), dict(color="0.45", ls=DASHED, marker="P"),
        dict(color="#E69F00", ls=DASHDOT, marker="X")]


def ch3_onset_num():
    """а) инкремент квазистационарных режимов σ(t − t_th); б) амплитуда моды численного решения |a|:
    сплошная — расчёт (|a| > 1e-5), пунктир — a_th·exp(∫σ dt) от t_th; светлый знак — a_th, тёмный — t_on."""
    O = V8["onset"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 100*MM))
    for c, st in zip(OSC, STY7):
        o = O[c]
        th = o["t_th"]
        ts, sg = np.array(o["sigma_series"]["t"]), np.array(o["sigma_series"]["sigma"])
        k = (ts >= th - 60) & (ts <= o["t_on"] + 5)
        axes[0].plot(ts[k] - th, sg[k], color=st["color"], ls=st["ls"], lw=1.3, label=reg_text(c, both=True))
        axes[0].plot([o["t_on"] - th], [np.interp(o["t_on"], ts, sg)], marker=st["marker"], color=st["color"], ms=5,
                     ls="none")
        t = np.arange(th, o["t_on"] + 1e-9, 0.05)
        sig = np.interp(t, ts, sg)
        cum = np.concatenate([[0], np.cumsum(0.5*(sig[1:] + sig[:-1])*0.05)])
        axes[1].plot(t - th, o["a_th"]*np.exp(cum), color=st["color"], ls=DOTTED, lw=1.2)
        ta, aa = np.array(o["a_series"]["t"]), np.array(o["a_series"]["abs_a"])
        km = (ta >= th) & (ta <= o["t_on"] + 0.5) & (aa > 1e-5)
        axes[1].plot(ta[km] - th, aa[km], color=st["color"], ls=SOLID, lw=1.5)
        axes[1].plot([0], [o["a_th"]], marker=st["marker"], color=st["color"], mfc="white", ms=5, ls="none")
        axes[1].plot([o["t_on"] - th], [o["a_on"]], marker=st["marker"], color=st["color"], ms=5, ls="none")
    ax = axes[0]
    ax.axhline(0, color="0.35", lw=0.8)
    fixed_ticks(ax, "x", -60, 240, 60)
    fixed_ticks(ax, "y", -0.2, 0.4, 0.1)
    axis_quantity(ax, "x", r"$t-t_{\mathrm{th}}$", "с")
    axis_quantity(ax, "y", r"$\sigma$", "с$^{-1}$", decimals=1)
    panel_letter(ax, 0)
    ax = axes[1]
    fixed_ticks(ax, "x", 0, 240, 60)
    log_ticks(ax, "y", -12, 0, 2)
    axis_quantity(ax, "x", r"$t-t_{\mathrm{th}}$", "с")
    axis_quantity(ax, "y", r"$|a|$")
    panel_letter(ax, 1)
    h, l = axes[0].get_legend_handles_labels()
    h = [mpl.lines.Line2D([], [], color=s["color"], ls=s["ls"], marker=s["marker"], lw=1.3, ms=5) for s in STY7]
    fig.legend(h, l, loc="outside lower center", ncol=3, handlelength=3.0)
    save(fig, "ch3_onset_num")


# ============================================================================== 4. численное решение и ТЕМПА-СК: обзор
def _overview(cases, name, height):
    fig, axes = plt.subplots(len(cases), 3, figsize=(TEXT_W, height*MM), squeeze=False)
    last = len(cases) - 1
    t_all = max(max(integ(c)[0][-1], tempa(c)[0][-1]) for c in cases)
    xmax_fig = 1000*np.ceil(t_all/1000)                 # одна шкала времени для всех строк рисунка
    for i, c in enumerate(cases):
        tn, mn = integ(c)
        tt, mt, qt, nt = tempa(c)
        t_end = max(tn[-1], tt[-1])
        axes[i, 0].plot(tt, qt/1e3, **ENTITY["tempa"])
        tq = np.linspace(2.0, tn[-1], 600)
        axes[i, 0].plot(tq, power(c, tq)/1e3, **ENTITY["num"])
        axes[i, 1].plot(tn, mn, **ENTITY["num"])
        axes[i, 1].plot(tt, mt, **ENTITY["tempa"])
        k = tn >= 20
        axes[i, 2].plot(tn[k], ntpc(c, tn[k], mn[k]), **ENTITY["num"])
        kt = tt >= 20
        axes[i, 2].plot(tt[kt], nt[kt], **ENTITY["tempa"])
        for ax in axes[i]:
            fixed_ticks(ax, "x", 0, xmax_fig, 1000)
        qs = 25 if power(c, t_end)/1e3 <= 100 else 50
        qmax = qs*np.ceil(power(c, t_end)/1e3/qs)
        fixed_ticks(axes[i, 0], "y", 0, qmax, qmax/2 if qmax <= 100 else 50)
        fixed_ticks(axes[i, 1], "y", 0, 0.12, 0.04)
        fixed_ticks(axes[i, 2], "y", 0, 6, 2)
        axis_quantity(axes[i, 0], "y", r"$\dot Q$", "кВт", decimals=0)
        axis_quantity(axes[i, 1], "y", r"$\dot m_{\mathrm{in}}$", "кг/с", decimals=2)
        axis_quantity(axes[i, 2], "y", r"$N_{\mathrm{TPC}}$", decimals=0)
        for j in range(3):
            if i == last:
                axis_quantity(axes[i, j], "x", "$t$", "с", decimals=0)
            else:
                axes[i, j].set_xticklabels([])
            corner(axes[i, j], 3*i + j)
        axes[i, 0].text(0.97, 0.05, reg_text(c, both=True), transform=axes[i, 0].transAxes, ha="right", va="bottom",
                        fontsize=10)
    legend_below(fig, [line("num"), line("tempa")], ["численное решение", "расчёт по программе ТЕМПА-СК"])
    save(fig, name)


def ch3_tempa_k20():
    _overview(["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5"], "ch3_tempa_k20", 232)


def ch3_tempa_kout():
    _overview(["K10_N1p5", "K05_N1p5", "K02_N1p5"], "ch3_tempa_kout", 150)


# ============================================================================== 5. расход до колебаний: численное и ТЕМПА-СК
def ch3_tempa_parity():
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 95*MM))
    mk = ["o", "s", "^", "v", "D", "P", "X", "*"]
    for (c, k, n), m in zip(CASES, mk):
        tn, mn = integ(c)
        tt, mt, qt, nt = tempa(c)
        t_cut = min(ON_NUM.get(c, 1e9), ON_T.get(c, 1e9), tn[-1], tt[-1])
        kk = (tt >= 20) & (tt <= t_cut)
        g = tt[kk][::120]
        num = np.interp(g, tn, mn)
        ref = np.interp(g, tt, mt)
        is10 = c == "K10_N1p5"
        st = dict(marker=m, ls="none", ms=4, mfc="white", mew=0.8, color="#D55E00" if is10 else "0.25")
        axes[0].plot(ref, num, label=f"{k}; {fmt(n)}".replace("{,}", ","), **st)
        axes[1].plot(np.interp(g, tt, nt), 100*(num/ref - 1), **st)
    ax = axes[0]
    x = np.array([0.04, 0.10])
    ax.plot(x, x, color="k", lw=0.9)
    for f in (1.01, 0.99):
        ax.plot(x, f*x, color="0.35", lw=0.8, ls=DASHED)
    fixed_ticks(ax, "x", 0.04, 0.10, 0.02)
    fixed_ticks(ax, "y", 0.04, 0.10, 0.02)
    axis_quantity(ax, "x", r"$\dot m_{\mathrm{in,T}}$", "кг/с", decimals=2)
    axis_quantity(ax, "y", r"$\dot m_{\mathrm{in}}$", "кг/с", decimals=2)
    panel_letter(ax, 0)
    ax = axes[1]
    ax.axhline(0, color="k", lw=0.8)
    for y in (-1, 1):
        ax.axhline(y, color="0.35", lw=0.8, ls=DASHED)
    fixed_ticks(ax, "x", 0, 5, 1)
    fixed_ticks(ax, "y", -6, 6, 2)
    axis_quantity(ax, "x", r"$N_{\mathrm{TPC,T}}$", decimals=0)
    axis_quantity(ax, "y", r"$\delta_{\mathrm{T}}$", "%", decimals=0)
    panel_letter(ax, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=8, handlelength=1.0, columnspacing=1.0,
               title=r"$K_{\mathrm{out}}$; $N_{\mathrm{SPC}}$")
    save(fig, "ch3_tempa_parity")


# ============================================================================== 6. возникновение колебаний: численное и ТЕМПА-СК
def _onset_grid(name, second, on2, label2):
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 228*MM))
    for i, (ax, c) in enumerate(zip(axes.ravel(), OSC)):
        tn, mn = integ(c)
        t2, m2 = second(c)
        with_th = name != "ch3_tempa_onset"
        starts = ([T_TH[c]] if with_th else []) + [ON_NUM[c]] + ([on2[c]] if on2.get(c) else [])
        a = 10*np.floor((min(starts) - (40 if with_th else 50))/10)
        b = max(tn[-1], t2[-1])
        key2 = "tempa" if name == "ch3_tempa_onset" else "pinn"
        for t, m, key in ((tn, mn, "num"), (t2, m2, key2)):
            k = (t >= a) & (t <= b)
            ax.plot(t[k], m[k], **ENTITY[key])
        for t0, key, t, m in ((ON_NUM[c], "num", tn, mn), (on2.get(c), key2, t2, m2)):
            if t0:
                ax.plot([t0], [np.interp(t0, t, m)], marker="o", ms=6.5, color=ENTITY[key]["color"],
                        mfc=ENTITY[key]["color"] if key == "num" else "white", mew=1.2, ls="none", zorder=5)
        if with_th:
            vline(ax, T_TH[c])
        step = nice_step(b - a)
        fixed_ticks(ax, "x", step*np.floor(a/step), step*np.ceil(b/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$\dot m_{\mathrm{in}}$", "кг/с", decimals=2)
        corner(ax, i, reg_text(c, both=True))
    ax = axes.ravel()[-1]
    ax.axis("off")
    h = [line("num"), line(key2)] + ([mpl.lines.Line2D([], [], **AUX)] if with_th else []) + [
         mpl.lines.Line2D([], [], marker="o", color="k", ls="none", ms=6.5),
         mpl.lines.Line2D([], [], marker="o", color=ENTITY[key2]["color"], mfc="white", mew=1.2, ls="none", ms=6.5)]
    labs = ["численное решение", label2] + ([r"$t_{\mathrm{th}}$"] if with_th else []) + [
            r"$t_{\mathrm{on}}$, численное решение",
            (r"$t_{\mathrm{on},\theta}$, " if key2 == "pinn" else r"$t_{\mathrm{on}}$, ") + label2]
    ax.legend(h, labs, loc="center", fontsize=11)
    save(fig, name)


def ch3_tempa_onset():
    _onset_grid("ch3_tempa_onset", lambda c: tempa(c)[:2], ON_T, "расчёт по программе ТЕМПА-СК")


def ch3_onset_pinn():
    _onset_grid("ch3_onset_pinn", pinn, ON_P, "нейросетевое решение")


# ============================================================================== 7. расписание окон
def ch3_windows():
    W = V8["windows"]
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 218*MM), sharey=True)
    for i, (ax, (c, _, _)) in enumerate(zip(axes.ravel(), CASES)):
        dg = json.load(open(DATA/"pinn_ramp"/c/SUB[c]/"diagnostics.json"))
        acc = [x for x in dg if x.get("accepted")]
        t0 = np.array([x["t0"] + 2 for x in acc])
        L = np.array([x["t1"] - x["t0"] for x in acc])
        ax.step(np.r_[t0, t0[-1] + L[-1]], np.r_[L, L[-1]], where="post", color="#0072B2", lw=1.0)
        vline(ax, W[c]["t_cap"], ls=DASHDOT, color="0.2")
        if c in T_TH:
            vline(ax, T_TH[c])
        if ON_P.get(c):
            ax.plot([ON_P[c]], [12], marker="v", color="k", ms=6, ls="none", clip_on=False)
        xmax = W[c]["t_end"]
        step = 500 if xmax <= 2600 else 1000
        fixed_ticks(ax, "x", 0, step*np.ceil(xmax/step), step)
        log_ticks(ax, "y", -2, 1)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        if i % 2 == 0:
            axis_quantity(ax, "y", r"$\Delta t_k$", "с")
        corner(ax, i, reg_text(c, both=True), "lower left")
    h = [mpl.lines.Line2D([], [], color="#0072B2", lw=1.0), mpl.lines.Line2D([], [], color="0.2", ls=DASHDOT, lw=0.8),
         mpl.lines.Line2D([], [], **AUX), mpl.lines.Line2D([], [], marker="v", color="k", ls="none", ms=6)]
    legend_below(fig, h, ["длина принятого окна", r"$t_{\mathrm{cap}}$", r"$t_{\mathrm{th}}$",
                          r"$t_{\mathrm{on},\theta}$ нейросетевого решения"], ncol=2)
    save(fig, "ch3_windows")


# ============================================================================== 8. расход до колебаний: нейросетевое и численное
def _envelope(t, y, w=10.0):
    edges = np.arange(t[0], t[-1] + w, w)
    tc, ym = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (t >= a) & (t < b)
        if k.any():
            tc.append(0.5*(a + b))
            ym.append(np.max(y[k]))
    return np.array(tc), np.array(ym)


def ch3_predev():
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 218*MM), sharey=True)
    pre = TABS["predev"]
    for i, (ax, (c, _, _)) in enumerate(zip(axes.ravel(), CASES)):
        T = pre[c]["T"]
        tp, mp = pinn(c)
        t1, m1 = integ(c, 128)
        t5, m5 = integ(c, 512)
        g = np.arange(20.0, T, 0.1)
        n1 = np.interp(g, t1, m1)
        d = 100*np.abs(np.interp(g, tp, mp)/n1 - 1)
        eps = 100*(4/3)*np.abs(n1 - np.interp(g, t5, m5))/n1
        tc, dm = _envelope(g, d)
        tc2, em = _envelope(g, eps)
        ax.plot(tc2, em, color="k", ls=SOLID, lw=1.4)
        ax.plot(tc, dm, color="#0072B2", ls=DASHED, lw=1.3)
        step = 500 if T <= 2600 else 1000
        fixed_ticks(ax, "x", 0, step*np.ceil(T/step), step)
        log_ticks(ax, "y", -4, 0)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        if i % 2 == 0:
            axis_quantity(ax, "y", r"$|\delta|$, $\varepsilon_{\mathrm{d}}$", "%")
        corner(ax, i, reg_text(c, both=True), "upper left")
    legend_below(fig, [mpl.lines.Line2D([], [], color="#0072B2", ls=DASHED, lw=1.3),
                       mpl.lines.Line2D([], [], color="k", lw=1.4)],
                 [r"$|\delta|$ (нейросетевое решение относительно численного)",
                  r"$\varepsilon_{\mathrm{d}}$ (погрешность дискретизации численного решения)"], ncol=1)
    save(fig, "ch3_predev")


# ============================================================================== 9. постоянная мощность
def _fixed_modal(path, us, yl):
    s = np.load(path)
    t, ix = np.unique(np.round(s["t"], 9), return_index=True)
    return t, np.abs((np.c_[s["h"][ix], s["G"][ix].mean(1)] - us[None, :]) @ yl.conj())


def ch3_fixed():
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 155*MM))
    for ax, reg, lo, hi, step, let, tmax in ((axes[0, 0], 1500, -1.2, 0.4, 0.4, 0, 20),
                                             (axes[0, 1], 1760, -10, 10, 5, 1, 12)):
        z = np.load(DATA/"fixed"/f"FK_K20_N2p0_{reg}_n128.npz")
        ti, mi = z["tau"], z["mdot_in"]
        tr = np.load(DATA/"pinn_fixed"/str(reg)/"trace.npz")["trace"]
        tp, ip = np.unique(np.round(tr[:, 0], 9), return_index=True)
        ms = mi[0]
        k1, k2 = ti <= tmax + 1e-9, tp <= tmax + 1e-9
        ax.plot(ti[k1], (mi[k1]/ms - 1)*100, **ENTITY["num"])
        ax.plot(tp[k2], (tr[ip, 1][k2]/ms - 1)*100, **ENTITY["pinn"])
        fixed_ticks(ax, "x", 0, tmax, 5 if tmax == 20 else 4)
        fixed_ticks(ax, "y", lo, hi, step)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$\delta_{\mathrm{s}}$", "%")
        panel_letter(ax, let)
    z = np.load(DATA/"fixed"/"FK_K20_N1p5_960_n128.npz")
    us, yl = z["u_s"], z["yl_re"] + 1j*z["yl_im"]
    ti, ai = z["tau"], np.abs(z["a_re"] + 1j*z["a_im"])
    ax = axes[1, 0]
    ax.plot(ti, ai, **ENTITY["num"])
    t, a = _fixed_modal(DATA/"pinn_fixed_960"/"p0.005"/"state_trace.npz", us, yl)
    ax.plot(t, a, **ENTITY["pinn"])
    fixed_ticks(ax, "x", 0, 60, 20)
    log_ticks(ax, "y", -3, 0)
    axis_quantity(ax, "x", "$t$", "с", decimals=0)
    axis_quantity(ax, "y", r"$|a|$")
    panel_letter(ax, 2)
    ax = axes[1, 1]
    ax.plot(ti, ai*1e-2, **ENTITY["num"])
    for run, st in (("p5e-5", dict(color="#0072B2", ls=DASHED, lw=1.5)),
                    ("p5e-5_w0.5", dict(color="#009E73", ls=DASHDOT, lw=1.4)),
                    ("p5e-5_w0.25", dict(color="#CC79A7", ls=DASHDOTDOT, lw=1.4))):
        t, a = _fixed_modal(DATA/"pinn_fixed_960"/run/"state_trace.npz", us, yl)
        ax.plot(t, a, **st)
    fixed_ticks(ax, "x", 0, 40, 10)
    log_ticks(ax, "y", -5, -1)
    axis_quantity(ax, "x", "$t$", "с", decimals=0)
    axis_quantity(ax, "y", r"$|a|$")
    panel_letter(ax, 3)
    h = [line("num"), line("pinn"), mpl.lines.Line2D([], [], color="#009E73", ls=DASHDOT, lw=1.4),
         mpl.lines.Line2D([], [], color="#CC79A7", ls=DASHDOTDOT, lw=1.4)]
    legend_below(fig, h, ["численное решение", "нейросетевое решение, окна до 1 с", "то же, окна до 0,5 с",
                          "то же, окна до 0,25 с"], ncol=2)
    save(fig, "ch3_fixed")


# ============================================================================== 11. развитые колебания по циклам
def ch3_cycles():
    d = NUMS["cycles"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 88*MM))
    scales = ((-0.10, 0.20, 0.05), (-10, 30, 10))
    for who, st in (("модель", dict(marker="x", color="k", ms=5.5, mew=1.1, ls="none")),
                    ("PINN", dict(marker="o", color="#0072B2", mfc="white", ms=4.5, mew=1.0, ls="none"))):
        A, ds, dp = [], [], []
        for c, rows in d.items():
            for r in rows[who]:
                A.append(100*r["amp"])
                ds.append(r["sigma"] - r["sigma_eig"])
                dp.append(100*(r["period"]/r["P_eig"] - 1))
        A = np.array(A)
        for ax, y, (lo, hi, _) in zip(axes, (np.array(ds), np.array(dp)), scales):
            k = (y >= lo) & (y <= hi)
            ax.plot(A[k], y[k], **st)
            # значения за пределами шкалы — у её границы, треугольником в сторону значения
            pad = 0.03*(hi - lo)
            for out, yb, mk in ((y > hi, hi - pad, "^"), (y < lo, lo + pad, "v")):
                if out.any():
                    ax.plot(A[out], np.full(out.sum(), yb), **{**st, "marker": mk, "ms": 5.5})
            print(f"  ch3_cycles: {who}, за шкалой {'Δσ' if ax is axes[0] else 'δ_P'}: {int((~k).sum())}")
    # полоса — наибольшая погрешность дискретизации собственных значений (табл. 3.5: 2|σ128 − σ256|, 2|P128 − P256|)
    for ax, (lo, hi, step), band in ((axes[0], scales[0], 0.06), (axes[1], scales[1], 1.6)):
        ax.axhspan(-band, band, **BAND, zorder=0)
        ax.axhline(0, color="0.35", lw=0.8)
        for x in (0.3, 1, 3):
            ax.axvline(x, color="0.35", lw=0.7, ls=DOTTED)
        log_ticks(ax, "x", -4, 2)
        fixed_ticks(ax, "y", lo, hi, step)
        axis_quantity(ax, "x", r"$A_{\dot m}$", "%")
    axis_quantity(axes[0], "y", r"$\Delta\sigma$", "с$^{-1}$", decimals=2)
    axis_quantity(axes[1], "y", r"$\delta_P$", "%", decimals=0)
    panel_letter(axes[0], 0)
    panel_letter(axes[1], 1)
    h = [mpl.lines.Line2D([], [], marker="x", color="k", ms=5.5, mew=1.1, ls="none"),
         mpl.lines.Line2D([], [], marker="o", color="#0072B2", mfc="white", ms=4.5, ls="none"),
         mpl.patches.Patch(color=BAND["color"]),
         mpl.lines.Line2D([], [], marker="^", color="0.25", mfc="white", ms=5.5, mew=1.0, ls="none")]
    legend_below(fig, h, ["численное решение", "нейросетевое решение", "погрешность дискретизации",
                          "значение за пределами шкалы"], ncol=2)
    save(fig, "ch3_cycles")


# ============================================================================== 12. N_SPC = 2,5: колебания трёх расчётов
def _pinn_sub(case, sub):
    tr = np.load(DATA/"pinn_ramp"/case/sub/"trace.npz")["trace"]
    t, i = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    return t, tr[i, 1]


def ch3_n25():
    c = "K20_N2p5"
    tn, mn = integ(c)
    tp, mp = pinn(c)
    t1, m1 = _pinn_sub(c, "results_v2_seed1001")
    t2, m2 = _pinn_sub(c, "results_v2_seed2002")
    tt, mt, qt, nt = tempa(c)
    fig, ax = plt.subplots(figsize=(TEXT_W, 105*MM))
    a, b = 1390, 10*np.ceil(max(tt[-1], tn[-1], tp[-1])/10)
    st1 = dict(color="#009E73", ls=DASHDOTDOT, lw=1.3)
    st2 = dict(color="#CC79A7", ls=DOTTED, lw=1.6)
    for t, m, st in ((tn, mn, ENTITY["num"]), (tp, mp, ENTITY["pinn"]), (t1, m1, st1), (t2, m2, st2),
                     (tt, mt, ENTITY["tempa"])):
        k = (t >= a) & (t <= b)
        ax.plot(t[k], m[k], **st)
    vline(ax, T_TH[c])
    fixed_ticks(ax, "x", a, b, 10)
    fixed_ticks(ax, "y", 0, 0.10, 0.02)
    axis_quantity(ax, "x", "$t$", "с", decimals=0)
    axis_quantity(ax, "y", r"$\dot m_{\mathrm{in}}$", "кг/с", decimals=2)
    # легенда под полем: внутри поля кривые обратного течения проходят через неё
    legend_below(fig, [line("num"), line("pinn"), mpl.lines.Line2D([], [], **st1), mpl.lines.Line2D([], [], **st2),
                       line("tempa"), mpl.lines.Line2D([], [], **AUX)],
                 ["численное решение", "нейросетевое решение, 42", "нейросетевое решение, 1001",
                  "нейросетевое решение, 2002", "расчёт по программе ТЕМПА-СК", r"$t_{\mathrm{th}}$"], ncol=2)
    save(fig, "ch3_n25")


# ============================================================================== 13. отклонение нейросетевого решения вдоль моды
def ch3_modal():
    O = V8["onset"]
    W = V8["windows"]
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 228*MM), sharey=True)
    for i, (ax, c) in enumerate(zip(axes.ravel(), OSC)):
        o = O[c]
        es = o["e_series"]
        te, ae = np.array(es["t"]), np.array(es["abs_e"])
        th = o["t_th"]
        a = max(W[c]["t_cap"] - 60, te[0])
        b = o["t_on"] + 10
        k = (te >= a) & (te <= b)
        ax.plot(te[k], ae[k], color="#0072B2", ls=SOLID, lw=0.9)
        ts, sg = np.array(o["sigma_series"]["t"]), np.array(o["sigma_series"]["sigma"])
        t = np.arange(th, o["t_on"] + 1e-9, 0.05)
        sig = np.interp(t, ts, sg)
        cum = np.concatenate([[0], np.cumsum(0.5*(sig[1:] + sig[:-1])*0.05)])
        ax.plot(t, o["a_th"]*np.exp(cum), color="k", ls=DASHED, lw=1.4)
        if W[c]["t_cap"] >= a:
            vline(ax, W[c]["t_cap"], ls=DASHDOT, color="0.2")
        vline(ax, th)
        for t0, col, fill in ((o["t_on"], "k", "k"), (ON_P[c], "#0072B2", "white")):
            if t0:
                ax.plot([t0], [2e-1], marker="v", color=col, mfc=fill, ms=6.5, mew=1.2, ls="none")
        step = nice_step(b - a)
        fixed_ticks(ax, "x", step*np.floor(a/step), step*np.ceil(b/step), step)
        log_ticks(ax, "y", -12, 0, 2)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        if i % 2 == 0:
            axis_quantity(ax, "y", r"$|e|$, $|a|$")
        corner(ax, i, reg_text(c, both=True), "lower right")
    ax = axes.ravel()[-1]
    ax.axis("off")
    h = [mpl.lines.Line2D([], [], color="#0072B2", lw=0.9), mpl.lines.Line2D([], [], color="k", ls=DASHED, lw=1.4),
         mpl.lines.Line2D([], [], color="0.2", ls=DASHDOT, lw=0.8), mpl.lines.Line2D([], [], **AUX),
         mpl.lines.Line2D([], [], marker="v", color="k", ls="none", ms=6.5),
         mpl.lines.Line2D([], [], marker="v", color="#0072B2", mfc="white", mew=1.2, ls="none", ms=6.5)]
    ax.legend(h, [r"$|e|$ — нейросетевое решение", r"$|a|$ — численное решение",
                  r"$t_{\mathrm{cap}}$", r"$t_{\mathrm{th}}$", r"$t_{\mathrm{on}}$, численное решение",
                  r"$t_{\mathrm{on},\theta}$, нейросетевое решение"], loc="center", fontsize=10.5)
    save(fig, "ch3_modal")


ALL = [ch3_mms, ch3_grid, ch3_onset_num, ch3_tempa_k20, ch3_tempa_kout, ch3_tempa_parity, ch3_tempa_onset,
       ch3_windows, ch3_predev, ch3_fixed, ch3_onset_pinn, ch3_cycles, ch3_n25, ch3_modal]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or fn.__name__ in want:
            fn()
