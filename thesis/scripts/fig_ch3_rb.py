"""Рисунки документа «Глава 3 по РБ-166-20» (07.10.2026). Оформление — scripts/vkr_style.py, как в главе 3.

Данные: work/chapter3_rb/rb_results.json, rb_tables.json (rb_analysis.py, rb_tables.py); расчёты —
work/chapter3/verification/report_fk/data (численное решение) и work/chapter3_rb/data_v5 (нейросетевое решение,
прогон V5; копии с сервера, не версионируются).
Запуск: /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_rb.py [имя_функции ...]
Результат — figures/chapter3_rb/rb_*.pdf (и .png в /tmp/rbfig для просмотра).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vkr_style import *  # noqa: E402,F401,F403

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"figures"/"chapter3_rb"
PNG = Path("/tmp/rbfig")
RB = ROOT/"work/chapter3_rb"
DATA = ROOT/"work/chapter3/verification/report_fk/data"
TAG = "Radau_rtol1e-10_atol1e-12_ms0.05"
CASES = [("K20_N0p5", 20, 0.5), ("K20_N1p0", 20, 1.0), ("K20_N1p5", 20, 1.5), ("K20_N2p0", 20, 2.0),
         ("K20_N2p5", 20, 2.5), ("K10_N1p5", 10, 1.5), ("K05_N1p5", 5, 1.5), ("K02_N1p5", 2, 1.5)]
KN = {c: (k, n) for c, k, n in CASES}
OSC = [c for c, _, _ in CASES if c != "K02_N1p5"]
V5 = RB/"data_v5"
RES = json.load(open(RB/"rb_results.json"))
TZ = np.load(ROOT/"work/chapter3/verification/tempa/data/tempa_series.npz")
TAB = json.load(open(RB/"rb_tables.json"))


def fmt(x, nd=1):
    return f"{x:.{nd}f}".replace(".", "{,}")


def reg_text(case, both=False):
    k, n = KN[case]
    s = f"$N_{{\\mathrm{{SPC}}}}={fmt(n)}$"
    return (f"$K_{{\\mathrm{{out}}}}={k}$, " + s) if both or k != 20 else s


def reg_short(case):
    k, n = KN[case]
    return f"{k}; {fmt(n)}".replace("{,}", ",")


def integ(case, n=128):
    z = np.load(DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz")
    return z["grid_tau"] + 2.0, z["grid_mdot_in"]


def pinn(case):
    """Расход на входе нейросетевого решения, кг/с (как rb_analysis.pinn_series)."""
    z = np.load(V5/"v5_inlet.npz")
    tau, i = np.unique(np.round(z[f"{case}__tau"], 9), return_index=True)
    kf = float(np.load(DATA/"verify"/f"states_{case}.npz")["K_FLOW"])
    return tau + 2.0, z[f"{case}__Gin"][i]*kf


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    PNG.mkdir(exist_ok=True)
    fig.savefig(OUT/f"{name}.pdf")
    fig.savefig(PNG/f"{name}.png", dpi=110)
    print(name, "ok", np.round(fig.get_size_inches()/MM, 1))
    plt.close(fig)


def corner(ax, i, text="", where="upper left"):
    x, ha = (0.02, "left") if "left" in where else (0.98, "right")
    y, va = (0.96, "top") if "upper" in where else (0.04, "bottom")
    ax.text(x, y, LETTERS[i] + ")" + (" " + text if text else ""), transform=ax.transAxes, ha=ha, va=va, fontsize=10.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


def _envelope(t, y, w=10.0):
    edges = np.arange(t[0], t[-1] + w, w)
    tc, ym = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (t >= a) & (t < b)
        if k.any():
            tc.append(0.5*(a + b))
            ym.append(np.max(y[k]))
    return np.array(tc), np.array(ym)


# ============================================================ 1. расход до колебаний: |δ| и u_num(t)
def rb_predev():
    """|δ| нейросетевого решения относительно численного и стандартная неопределённость численного решения,
    обусловленная дискретизацией: u_num(t) = GCI/1,15, GCI = 1,25·|ṁ128 − ṁ256|·2^p/(2^p − 1) при p = 1,
    отнесённая к ṁ128 (РБ-166-20, (11), (12); формула для более грубой сетки пары)."""
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 218*MM), sharey=True)
    rows = TAB["pinn_ramp"]["rows"]
    for i, (ax, (c, _, _)) in enumerate(zip(axes.ravel(), CASES)):
        T = rows[c]["T_end"]
        tp, mp = pinn(c)
        t1, m1 = integ(c, 128)
        t2, m2 = integ(c, 256)
        g = np.arange(20.0, T, 0.1)
        n1 = np.interp(g, t1, m1)
        d = 100*np.abs(np.interp(g, tp, mp)/n1 - 1)
        un = 100*1.25*2*np.abs(n1 - np.interp(g, t2, m2))/n1/1.15
        tc, dm = _envelope(g, d)
        tc2, um = _envelope(g, un)
        ax.plot(tc2, um, color="k", ls=SOLID, lw=1.4)
        ax.plot(tc, dm, color="#0072B2", ls=DASHED, lw=1.3)
        step = 500 if T <= 2600 else 1000
        fixed_ticks(ax, "x", 0, step*np.ceil(T/step), step)
        log_ticks(ax, "y", -7, 1, every=2)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        if i % 2 == 0:
            axis_quantity(ax, "y", r"$|\delta|$, $u_{\mathrm{числ}}$", "%")
        corner(ax, i, reg_text(c, both=True), "upper left")
    legend_below(fig, [mpl.lines.Line2D([], [], color="#0072B2", ls=DASHED, lw=1.3),
                       mpl.lines.Line2D([], [], color="k", lw=1.4)],
                 [r"$|\delta|$ (нейросетевое решение относительно численного)",
                  r"$u_{\mathrm{числ}}$ (неопределённость численного решения, обусловленная дискретизацией)"], ncol=1)
    save(fig, "rb_predev")


# ============================================================ 2. постоянная мощность
def _fixed(c, tag):
    f = np.load(DATA/"fixed"/f"FK_{c}_{tag}_n128.npz", allow_pickle=True)
    m = json.loads(str(f["meta"]))
    z = np.load(V5/"fixed"/f"{c}_{tag}"/"state_trace.npz")
    tp, ix = np.unique(np.round(z["t"], 9), return_index=True)
    return (f["tau"], f["mdot_in"]/m["steady_mdot"] - 1, tp, z["Gin"][ix]*m["K_FLOW"]/m["steady_mdot"] - 1, m)


def rb_fixed():
    panels = [("K20_N0p5", "1869", -1.2, 1.2, 0.4, 10), ("K20_N0p5", "2410", -15, 15, 5, 12),
              ("K02_N1p5", "3259", -1.2, 1.2, 0.4, 10), ("K20_N2p0", "1760", -10, 10, 5, 12)]
    fig, axes = plt.subplots(3, 2, figsize=(TEXT_W, 215*MM))
    for i, (c, tag, lo, hi, step, tmax) in enumerate(panels):
        ax = axes.ravel()[i]
        tn, yn, tp, yp, m = _fixed(c, tag)
        k1, k2 = tn <= tmax + 1e-9, tp <= tmax + 1e-9
        ax.plot(tn[k1], 100*yn[k1], **ENTITY["num"])
        ax.plot(tp[k2], 100*yp[k2], **ENTITY["pinn"])
        fixed_ticks(ax, "x", 0, tmax, 2)
        fixed_ticks(ax, "y", lo, hi, step)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$\delta_{\mathrm{ст}}$", "%")
        panel_letter(ax, i)
    # д — малый импульс вблизи границы устойчивости: огибающая |δ_s| (наибольшее за 1 с); численное решение
    # рассчитано с импульсом 5·10⁻³ и уменьшено в 100 раз
    ax = axes[2, 0]
    f = np.load(DATA/"fixed"/"FK_K20_N1p5_960_n128.npz", allow_pickle=True)
    m = json.loads(str(f["meta"]))
    tn, yn = f["tau"], np.abs(f["mdot_in"]/m["steady_mdot"] - 1)*1e-2*100
    tc, ym = _envelope(tn, yn, 1.0)
    ax.plot(tc, ym, **ENTITY["num"])
    z = np.load(V5/"fixed"/"K20_N1p5_960_small"/"state_trace.npz")
    tp, ix = np.unique(np.round(z["t"], 9), return_index=True)
    yp = np.abs(z["Gin"][ix]*m["K_FLOW"]/m["steady_mdot"] - 1)*100
    tc, ym = _envelope(tp, yp, 1.0)
    ax.plot(tc, ym, **ENTITY["pinn"])
    fixed_ticks(ax, "x", 0, 60, 10)
    log_ticks(ax, "y", -4, -1)
    axis_quantity(ax, "x", "$t$", "с", decimals=0)
    axis_quantity(ax, "y", r"$|\delta_{\mathrm{ст}}|$", "%")
    panel_letter(ax, 4)
    # е — отклонения периода и коэффициента затухания за период (нейросетевое относительно численного)
    ax = axes[2, 1]
    rows = TAB["fixed"]["rows"]
    xs, Ep, Ed, gr = [], [], [], []
    for key, r in rows.items():
        if "E_P" in r:
            xs.append(r["DR_num"])
            Ep.append(r["E_P"])
            Ed.append(r["E_DR"])
            gr.append(r["grow"])
    xs, Ep, Ed, gr = map(np.array, (xs, Ep, Ed, gr))
    ax.axhline(0, **AUX)
    ax.plot(xs, Ep, ls="none", marker="o", mfc="white", color="#0072B2")
    ax.plot(xs, Ed, ls="none", marker="s", mfc="#D55E00", color="#D55E00")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 3.5)
    fixed_ticks(ax, "y", -3, 3, 1)
    axis_quantity(ax, "x", r"$\mathrm{DR}$")
    # после axis_quantity: подписи 0,2; 0,5; 1; 2; 3 (LogFormatterRu подписал бы только степени десяти)
    ax.xaxis.set_major_locator(ticker.FixedLocator([0.2, 0.5, 1, 2, 3]))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
    axis_quantity(ax, "y", r"$E$", "%")
    panel_letter(ax, 5)
    h = [line("num"), line("pinn"),
         mpl.lines.Line2D([], [], ls="none", marker="o", mfc="white", color="#0072B2"),
         mpl.lines.Line2D([], [], ls="none", marker="s", mfc="#D55E00", color="#D55E00")]
    legend_below(fig, h, ["численное решение", "нейросетевое решение",
                          r"$E$ для периода $P$", r"$E$ для $\mathrm{DR}$"], ncol=2)
    save(fig, "rb_fixed")


# ============================================================ 3. сводка отклонений по режимам
def _dev_panel(ax, xs, E, u, agg, ylab, lo, hi, step, letter, labels, marker="o", color="#0072B2"):
    ax.axhspan(agg["lo"], agg["hi"], **BAND)
    ax.axhline(agg["E_mean"], color="0.25", ls=SOLID, lw=0.9)
    ax.axhline(0, **AUX)
    ax.errorbar(xs, E, yerr=u if u is not None else None, ls="none", marker=marker, mfc="white", color=color,
                capsize=3, lw=1.0)
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xticks(range(len(xs)))
    # 11.10.2026, по примечанию автора: подписи «K_out; N_SPC» в одну строку сливались; теперь две строки делений
    # (K_out сверху, N_SPC снизу), названия строк — слева от оси, как заголовки строк таблицы.
    ax.set_xticklabels([lab.replace("; ", "\n") for lab in labels], fontsize=9, linespacing=1.25)
    for row, name in enumerate((r"$K_{\mathrm{out}}$", r"$N_{\mathrm{SPC}}$")):
        ax.annotate(name, xy=(0, 0), xycoords="axes fraction", xytext=(-4, -12.5 - 11.5*row),
                    textcoords="offset points", ha="right", va="center", fontsize=9, annotation_clip=False)
    fixed_ticks(ax, "y", lo, hi, step)
    axis_quantity(ax, "y", ylab, "%")
    panel_letter(ax, letter)


def rb_dev_tempa():
    """Численное решение на 61 объёме относительно расчётов по программе ТЕМПА-СК: отклонения N_TPC(t_on) и
    периода с ±u_числ (GCI для 61 объёма), среднее и интервал по (16)–(21) РБ-166-20."""
    T = TAB["tempa"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 80*MM))
    labels = [reg_short(c) for c in OSC]
    xs = np.arange(len(OSC))
    E = [T["rows"][c]["E_on_n"] for c in OSC]
    u = [T["rows"][c]["u_on_n"] for c in OSC]
    _dev_panel(axes[0], xs, E, u, T["agg"]["on_n"], r"$E_{N}$", -10, 15, 5, 0, labels)
    E = [T["rows"][c]["E_P"] for c in OSC]
    u = [T["rows"][c]["u_P"] for c in OSC]
    _dev_panel(axes[1], xs, E, u, T["agg"]["period"], r"$E_{P}$", -30, 40, 10, 1, labels)
    save(fig, "rb_dev_tempa")


def rb_dev_pinn():
    """Нейросетевое решение относительно численного (128 объёмов): отклонения N_TPC(t_on) и периода в режимах, где
    колебания возникли в обоих решениях; отрезки — ±u_числ (GCI численного решения на 128 объёмах) для сравнения."""
    P = TAB["pinn_ramp"]
    both = P["agg"]["both"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 80*MM))
    labels = [reg_short(c) for c in both]
    xs = np.arange(len(both))
    E = [P["rows"][c]["E_on_n"] for c in both]
    u = [100*TAB["gci"][c]["on_n"]["u"]/TAB["gci"][c]["on_n"]["S"] for c in both]
    lo, hi = _limits(E, u, 1.0)
    _dev_panel(axes[0], xs, E, u, P["agg"]["on_n"], r"$E_{N}$", lo, hi, 1, 0, labels, marker="s", color="#D55E00")
    E = [P["rows"][c]["E_P"] for c in both]
    u = [100*TAB["gci"][c]["period"]["u"]/TAB["gci"][c]["period"]["S"] for c in both]
    lo, hi = _limits(E, u, 2.0)
    _dev_panel(axes[1], xs, E, u, P["agg"]["period"], r"$E_{P}$", lo, hi, 2, 1, labels, marker="s", color="#D55E00")
    save(fig, "rb_dev_pinn")


def _limits(E, u, step):
    lo = min(e - x for e, x in zip(E, u))
    hi = max(e + x for e, x in zip(E, u))
    return step*np.floor(lo/step), step*np.ceil(hi/step)


def rb_tempa_onset():
    """Расход на входе при возникновении колебаний: численное решение на 61 объёме и расчёты по программе
    ТЕМПА-СК; знаки — моменты возникновения колебаний (первый максимум N_TPC)."""
    T = TAB["tempa"]["rows"]
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 228*MM))
    for i, (ax, c) in enumerate(zip(axes.ravel(), OSC)):
        tn, mn = integ(c, 61)
        tt, mt = TZ[f"{c}__t"], TZ[f"{c}__m_in"]
        on_n, on_t = T[c]["on_t_num"], T[c]["on_t_T"]
        a = 10*np.floor((min(on_n, on_t) - 50)/10)
        b = max(tn[-1], tt[-1])
        for t, m, key in ((tn, mn, "num"), (tt, mt, "tempa")):
            k = (t >= a) & (t <= b)
            ax.plot(t[k], m[k], **ENTITY[key])
        for t0, key, t, m in ((on_n, "num", tn, mn), (on_t, "tempa", tt, mt)):
            ax.plot([t0], [np.interp(t0, t, m)], marker="o", ms=6.5, color=ENTITY[key]["color"],
                    mfc=ENTITY[key]["color"] if key == "num" else "white", mew=1.2, ls="none", zorder=5)
        step = nice_step(b - a)
        fixed_ticks(ax, "x", step*np.floor(a/step), step*np.ceil(b/step), step)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        corner(ax, i, reg_text(c, both=True))
    ax = axes.ravel()[-1]
    ax.axis("off")
    h = [line("num"), line("tempa"),
         mpl.lines.Line2D([], [], marker="o", color="k", ls="none", ms=6.5),
         mpl.lines.Line2D([], [], marker="o", color=ENTITY["tempa"]["color"], mfc="white", mew=1.2, ls="none", ms=6.5)]
    labs = ["численное решение, 61 объём", "расчёт по программе ТЕМПА-СК", r"$t_{\mathrm{on}}$, численное решение",
            r"$t_{\mathrm{on}}$, расчёт по программе ТЕМПА-СК"]
    ax.legend(h, labs, loc="center", fontsize=11)
    save(fig, "rb_tempa_onset")


# ============================================================ 5. местные характеристики нарастающих колебаний
def rb_local():
    """Расход на входе, амплитуда, местный период и местный инкремент колебаний расхода по циклам (rb_local.py) в
    численном и нейросетевом решениях (по образцу рисунков автора от 10.10.2026, только два решения); линия — период
    2π/ω и инкремент σ собственного значения линеаризованной системы квазистационарного режима при мощности того же
    момента. Показаны циклы с амплитудой больше A_MIN (меньшие амплитуды численного решения не отличимы от
    погрешности вычитания квазистационарного расхода), местные период и инкремент — больше A_LOC."""
    L = json.load(open(RB/"rb_local.json"))
    PR = TAB["pinn_ramp"]["rows"]
    rows = ["K20_N1p0", "K20_N1p5", "K10_N1p5", "K05_N1p5"]
    A_MIN, A_LOC = 2e-7, 1e-6                        # доли расхода
    fig, axes = plt.subplots(len(rows), 4, figsize=(TEXT_W, 222*MM))
    num_st = dict(ls="none", marker="o", ms=2.8, color="k", mfc="k")
    pinn_st = dict(ls="none", marker="o", ms=3.2, color="#0072B2", mfc="white", mew=0.9)
    eig_st = dict(color="0.45", lw=1.2)
    for i, c in enumerate(rows):
        r = L[c]
        te, se, pe = (np.array(r["eig"][k]) for k in ("t", "sigma", "period"))
        md = np.load(DATA/"dense"/f"dense_FK_{c}.npz")
        t_end = max(r["num"][-1]["t"], r["pinn"][-1]["t"])
        a, b, step = _range3(r["t_th"] - 10, t_end)
        k = (te >= a) & (te <= b)
        # а — расход на входе вблизи возникновения колебаний
        ax = axes[i, 0]
        on_p, on_n = PR[c]["on_t"], PR[c]["on_t_num"]
        fa = 10*np.floor((on_p - 30)/10)
        tn, mn = integ(c, 128)
        tp, mp = pinn(c)
        fb = 10*np.ceil(max(tn[-1], tp[-1])/10)
        for tt, mm, key in ((tn, mn, "num"), (tp, mp, "pinn")):
            kk = (tt >= fa) & (tt <= fb)
            ax.plot(tt[kk], mm[kk], **dict(ENTITY[key], lw=1.0))
        for t0, key, tt, mm in ((on_n, "num", tn, mn), (on_p, "pinn", tp, mp)):
            ax.plot([t0], [np.interp(t0, tt, mm)], marker="o", ms=5, color=ENTITY[key]["color"],
                    mfc=ENTITY[key]["color"] if key == "num" else "white", mew=1.1, ls="none", zorder=5)
        fa_, fb_, fstep = _range3(fa, fb)
        fixed_ticks(ax, "x", fa_, fb_, fstep)
        fixed_ticks(ax, "y", 0, 0.12, 0.04)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$G_{\mathrm{in}}$", "кг/с", decimals=2)
        # б, в, г — амплитуда, местный период и инкремент
        pts = []
        for key, st in (("num", num_st), ("pinn", pinn_st)):
            cyc = [x for x in r[key] if x["amp"] > 0]
            t = np.array([x["t"] for x in cyc])
            A = np.array([x["amp"] for x in cyc])/np.interp(t, md["t"], md["mdot"])
            ok = A > A_MIN
            axes[i, 1].plot(t[ok], 100*A[ok], **st)
            P = np.array([x["period"] for x in cyc])
            S = np.array([x["sigma"] for x in cyc])
            ok2 = (A > A_LOC) & (np.roll(A, -1) > A_LOC)
            axes[i, 2].plot(t[ok2], P[ok2], **st)
            axes[i, 3].plot(t[ok2], S[ok2], **st)
            pts.append(P[ok2])
        axes[i, 2].plot(te[k], pe[k], **eig_st)
        axes[i, 3].plot(te[k], se[k], **eig_st)
        axes[i, 3].axhline(0, **AUX)
        for j in (1, 2, 3):
            ax = axes[i, j]
            ax.axvline(r["t_th"], **AUX)
            fixed_ticks(ax, "x", a, b, step)
            axis_quantity(ax, "x", "$t$", "с", decimals=0)
        log_ticks(axes[i, 1], "y", -5, 1, every=2)
        axis_quantity(axes[i, 1], "y", r"$A_G$", "%")
        p_lo, p_hi = pe[k].min()*0.985, pe[k].max()*1.015        # пределы по линеаризованной системе ±1,5 %
        p_step = 0.05 if p_hi - p_lo < 0.2 else 0.1
        fixed_ticks(axes[i, 2], "y", p_step*np.floor(p_lo/p_step), p_step*np.ceil(p_hi/p_step), p_step)
        axis_quantity(axes[i, 2], "y", "$P$", "с", decimals=2)
        fixed_ticks(axes[i, 3], "y", -0.1, 0.3, 0.1)
        axis_quantity(axes[i, 3], "y", r"$\sigma$", "с$^{-1}$", decimals=1)
        for j in range(4):
            corner(axes[i, j], 4*i + j, "", "upper right" if j == 2 else "upper left")
    fig.align_ylabels(axes)
    h = [line("num"), line("pinn"), mpl.lines.Line2D([], [], **num_st), mpl.lines.Line2D([], [], **pinn_st),
         mpl.lines.Line2D([], [], **eig_st), mpl.lines.Line2D([], [], **AUX)]
    legend_below(fig, h, ["численное решение", "нейросетевое решение", "численное решение, по периодам",
                          "нейросетевое решение, по периодам", "линеаризованная система", r"$t_{\mathrm{th}}$"], ncol=2)
    save(fig, "rb_local")


def _range3(lo, hi, max_labels=3):
    """Пределы шкалы, кратные шагу, и шаг, при котором чисел на шкале не больше max_labels."""
    for st in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        a, b = st*np.floor(lo/st), st*np.ceil(hi/st)
        if (b - a)/st + 1 <= max_labels + 1e-9:
            return a, b, st
    return lo, hi, hi - lo


def nice_step(span, max_labels=6):
    for st in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if span/st <= max_labels - 1:
            return st
    return 2000


if __name__ == "__main__":
    names = sys.argv[1:] or ["rb_predev", "rb_fixed", "rb_dev_tempa", "rb_dev_pinn", "rb_tempa_onset", "rb_local"]
    for n in names:
        globals()[n]()
