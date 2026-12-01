"""Рисунки главы 3 к верификации колебаний (07.10.2026): эталон местного инкремента и частоты при увеличении мощности,
возникновение колебаний при двух скоростях увеличения мощности, колебания при постоянной мощности, расчёты от
состояния нейросетевого решения, отклонение нейросетевого решения вдоль моды. Оформление — scripts/vkr_style.py.

Данные (work/chapter3/verification/report_fk; сценарии verify_osc.py, onset_analysis.py, stationary_analysis.py,
restart_summary.py, на cvh100 — independent_integrator_v5_20261004/verify_osc/):
  data/verify/sliding_<режим>.npz  — скользящие оценки σ̂, ω̂, A всех решений и эталон σ_ref, ω_ref;
  onset.json                        — границы устойчивости, моменты возникновения колебаний, затравка A_th;
  data/fixed, data/stationary, data/pinn_fixed_960 — расчёты при постоянной мощности;
  data/restart/restart_<режим>.npz  — дефекты окон, перенесённая сумма вкладов, короткие расчёты.
Запуск: /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_osc.py [имя_функции ...]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vkr_style import *  # noqa: E402,F401,F403
import fig_ch3_results as F  # noqa: E402

REP = F.REP
DATA = F.DATA
CASES = [c for c, _, _ in F.CASES]
OSC = F.OSC
STY8 = F.STY7 + [dict(color="0.25", ls=DOTTED, marker="*")]
STY = dict(zip(CASES, STY8))
ON = json.load(open(REP/"onset.json"))


def sliding(case):
    z = np.load(DATA/"verify"/f"sliding_{case}.npz")
    return lambda run, q: z[f"{run}__{q}"]


def reg(case):
    return F.reg_text(case, both=True)


# ============================================================================== эталон по численному решению
def ch3_ramp_ref():
    """Отклонение оценок численного решения от эталона σ_ref, ω_ref по декадам амплитуды колебаний расхода (все
    режимы вместе): медиана (сплошная линия) и 90 %-я квантиль модуля (штриховая); основная и вдвое меньшая
    скорости увеличения мощности; для сравнения — отклонение от собственного значения без поправок."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 100*MM))
    pts = {k: ([], [], []) for k in ("num", "slow", "frozen")}
    for c in CASES:
        g = sliding(c)
        for run in ("num", "slow"):
            v = g(run, "valid").astype(bool)
            if c == "K20_N2p5":
                v &= g(run, "t_eq") >= 1405.0
            A = g(run, "rel_amp")[v]
            pts[run][0].extend(A)
            pts[run][1].extend(np.abs(g(run, "sigma") - g(run, "sigma_ref"))[v])
            pts[run][2].extend(np.abs(g(run, "omega")/g(run, "omega_ref") - 1)[v])
            if run == "num":
                pts["frozen"][0].extend(A)
                pts["frozen"][1].extend(np.abs(g(run, "sigma") - g(run, "sigma0"))[v])
                pts["frozen"][2].extend(np.abs(g(run, "omega")/g(run, "omega0") - 1)[v])
    edges = 10.0**np.arange(-8, 0.01, 1)
    st = {"num": dict(color="k", marker="o", mfc="k"), "slow": dict(color="#0072B2", marker="s", mfc="white"),
          "frozen": dict(color="0.55", marker="x", mfc="0.55")}
    rows = []
    for run in ("frozen", "num", "slow"):
        A, ds, dw = (np.asarray(x) for x in pts[run])
        xc, med_s, q_s, med_w, q_w = [], [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (A >= lo) & (A < hi)
            if k.sum() < 5:
                continue
            xc.append(np.sqrt(lo*hi))
            med_s.append(np.median(ds[k])); q_s.append(np.quantile(ds[k], .9))
            med_w.append(np.median(dw[k])); q_w.append(np.quantile(dw[k], .9))
            rows.append((run, lo, int(k.sum()), np.median(ds[k]), np.quantile(ds[k], .9), np.median(dw[k]),
                         np.quantile(dw[k], .9)))
        for ax, med, q in ((axes[0], med_s, q_s), (axes[1], med_w, q_w)):
            ax.plot(xc, np.maximum(med, 1e-9), color=st[run]["color"], ls=SOLID, lw=1.3, marker=st[run]["marker"],
                    mfc=st[run]["mfc"], ms=5)
            ax.plot(xc, np.maximum(q, 1e-9), color=st[run]["color"], ls=DASHED, lw=1.0, marker=st[run]["marker"],
                    mfc=st[run]["mfc"], ms=3.5)
    for r in rows:
        print("  ch3_ramp_ref: %-6s A от %.0e: n=%4d |Δσ| мед %.1e q90 %.1e; |Δω/ω| мед %.1e q90 %.1e" % r)
    for ax in axes:
        log_ticks(ax, "x", -8, 0, 2)
        log_ticks(ax, "y", -9, -1, 2)
        axis_quantity(ax, "x", r"$A_{\dot m}$")
    axis_quantity(axes[0], "y", r"$|\hat\sigma-\sigma_{\mathrm{ref}}|$", "с$^{-1}$")
    axis_quantity(axes[1], "y", r"$|\hat\omega/\omega_{\mathrm{ref}}-1|$")
    panel_letter(axes[0], 0)
    panel_letter(axes[1], 1)
    h = [mpl.lines.Line2D([], [], color="k", marker="o", lw=1.3, ms=5),
         mpl.lines.Line2D([], [], color="#0072B2", marker="s", mfc="white", lw=1.3, ms=5),
         mpl.lines.Line2D([], [], color="0.55", marker="x", lw=1.3, ms=5)]
    legend_below(fig, h, ["численное решение относительно эталона", "то же при вдвое меньшей скорости увеличения мощности",
                          "численное решение относительно собственного значения квазистационарного режима"], ncol=1)
    F.save(fig, "ch3_ramp_ref")


# ============================================================================== возникновение колебаний, две скорости
def ch3_onset_num():
    """Амплитуда колебаний расхода численного решения в зависимости от N_TPC − N_TPC,th: а) основная скорость
    увеличения мощности, б) вдвое меньшая. Сплошные — оценки по решению, пунктир — A_th·exp∫σ_ref dt; знак —
    первый максимум N_TPC (момент возникновения колебаний)."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 100*MM), sharey=True)
    for ax, run, rate in ((axes[0], "num", 1.0), (axes[1], "slow", 0.5)):
        for c in OSC:
            st = STY[c]
            g = sliding(c)
            R = ON[c]
            dn = np.load(DATA/"dense"/f"dense_FK_{c}.npz")
            nth = R["ntpc_th"]
            v = g(run, "valid").astype(bool) | (g(run, "snr") >= 10)
            te, A = g(run, "t_eq"), g(run, "rel_amp")
            k = v & (te >= R["t_th"] - 30)
            ax.plot(np.interp(te[k], dn["t"], dn["ntpc"]) - nth, A[k], color=st["color"], ls=SOLID, lw=1.3)
            o = R[run]
            tdyn = R["t_dyn"] if run == "num" else R["t_dyn_slow"]
            if o.get("A_th") and c != "K20_N2p5":
                import verify_osc as vo
                ref = vo.Reference(c)
                tt = np.arange(tdyn, te[k].max() + 1e-9, 0.05)
                cum = np.concatenate([[0], np.cumsum(0.5*np.diff(tt)*(ref.at(tt[1:], rate)["sigma_ref"]
                                                                       + ref.at(tt[:-1], rate)["sigma_ref"]))])/rate
                ax.plot(np.interp(tt, dn["t"], dn["ntpc"]) - nth, o["A_th"]*np.exp(cum), color=st["color"],
                        ls=DOTTED, lw=1.2)
            if o.get("confirmed"):
                ton = o["confirmed"]
                ax.plot([np.interp(ton, dn["t"], dn["ntpc"]) - nth], [np.interp(ton, te[k], A[k])],
                        marker=st["marker"], color=st["color"], ms=5, ls="none")
        ax.axhline(1e-2, **AUX)
        fixed_ticks(ax, "x", 0, 0.5, 0.1)
        log_ticks(ax, "y", -14, 0, 2)
        axis_quantity(ax, "x", r"$N_{\mathrm{TPC}}-N_{\mathrm{TPC,th}}$", decimals=1)
    axis_quantity(axes[0], "y", r"$A_{\dot m}$")
    panel_letter(axes[0], 0)
    panel_letter(axes[1], 1)
    h = [mpl.lines.Line2D([], [], color=STY[c]["color"], ls=SOLID, marker=STY[c]["marker"], lw=1.3, ms=5) for c in OSC]
    legend_below(fig, h, [reg(c) for c in OSC], ncol=3)
    sys.path.insert(0, str(REP))
    F.save(fig, "ch3_onset_num")


# ============================================================================== постоянная мощность
def ch3_fixed():
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 160*MM))
    panels = [("K20_N0p5", "1869", -1.2, 1.2, 0.4, 10), ("K20_N0p5", "2410", -15, 15, 5, 12),
              ("K20_N2p5", "1427", -10, 10, 5, 12)]
    for i, (c, tag, lo, hi, step, tmax) in enumerate(panels):
        ax = axes.ravel()[i]
        z = np.load(DATA/"fixed"/f"FK_{c}_{tag}_n128.npz", allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        ms = meta["steady_mdot"]
        s = np.load(DATA/"stationary"/f"{c}_f{tag}"/"state_trace.npz")
        k1 = z["tau"] <= tmax + 1e-9
        ax.plot(z["tau"][k1], (z["mdot_in"][k1]/ms - 1)*100, **ENTITY["num"])
        k2 = s["t"] <= tmax + 1e-9
        ax.plot(s["t"][k2], (s["Gin"][k2]*meta["K_FLOW"]/ms - 1)*100, **ENTITY["pinn"])
        fixed_ticks(ax, "x", 0, tmax, 2)
        fixed_ticks(ax, "y", lo, hi, step)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$\delta_{\mathrm{s}}$", "%", decimals=1 if step < 1 else 0)
        panel_letter(ax, i)
    z = np.load(DATA/"fixed"/"FK_K20_N1p5_960_n128.npz")
    us, yl = z["u_s"], z["yl_re"] + 1j*z["yl_im"]
    ti, ai = z["tau"], np.abs(z["a_re"] + 1j*z["a_im"])
    ax = axes[1, 1]
    ax.plot(ti, ai*1e-2, **ENTITY["num"])
    for run, st in (("p5e-5", dict(color="#0072B2", ls=DASHED, lw=1.5)),
                    ("p5e-5_w0.5", dict(color="#009E73", ls=DASHDOT, lw=1.4)),
                    ("p5e-5_w0.25", dict(color="#CC79A7", ls=DASHDOTDOT, lw=1.4))):
        t, a = F._fixed_modal(DATA/"pinn_fixed_960"/run/"state_trace.npz", us, yl)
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
    F.save(fig, "ch3_fixed")


# ============================================================================== расчёты от состояния нейросетевого решения
def ch3_restart():
    """а) метрика C, б) |e|/|a| коротких расчётов от состояния нейросетевого решения; в, г) отклонения σ̂ и ω̂
    нейросетевого решения от эталона на всём расчёте при увеличении мощности — в зависимости от амплитуды."""
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 175*MM))
    for c in CASES:
        st = STY[c]
        mk = dict(marker=st["marker"], color=st["color"], mfc="white", ms=4.0, mew=0.8, ls="none")
        z = np.load(DATA/"restart"/f"restart_{c}.npz")
        kf = float(z["K_FLOW"])
        h = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
        A = 2*h["m_amp_N"]*kf/h["mstar"]
        ok = (h["m_snr_N"] >= 30) & (h["m_se_N"] <= 3e-3)
        if c == "K20_N2p5":
            ok &= h["tau0"] + 2 >= 1317
        axes[0, 0].plot(A[ok], np.clip(h["m_C"][ok], 1e-4, 10), **mk)
        axes[0, 1].plot(A[ok], np.clip(h["m_erel_end"][ok], 1e-3, 100), **mk)
        g = sliding(c)
        v = g("pinn", "valid").astype(bool)
        if v.any():
            Ap = g("pinn", "rel_amp")[v]
            axes[1, 0].plot(Ap, np.clip((g("pinn", "sigma") - g("pinn", "sigma_ref"))[v], -0.06, 0.06), **mk)
            axes[1, 1].plot(Ap, np.clip(100*(g("pinn", "omega")/g("pinn", "omega_ref") - 1)[v], -6, 2), **mk)
    for ax in axes.ravel():
        log_ticks(ax, "x", -6, 0, 1)
        axis_quantity(ax, "x", r"$A_{\dot m}$")
    log_ticks(axes[0, 0], "y", -4, 1, 1)
    log_ticks(axes[0, 1], "y", -3, 2, 1)
    axis_quantity(axes[0, 0], "y", r"$C_{\mathrm{SG}}$")
    axis_quantity(axes[0, 1], "y", r"$|e_\varphi|/|a|$")
    fixed_ticks(axes[1, 0], "y", -0.06, 0.06, 0.02)
    axis_quantity(axes[1, 0], "y", r"$\hat\sigma-\sigma_{\mathrm{ref}}$", "с$^{-1}$", decimals=2)
    fixed_ticks(axes[1, 1], "y", -6, 2, 2)
    axis_quantity(axes[1, 1], "y", r"$\hat\omega/\omega_{\mathrm{ref}}-1$", "%", decimals=0)
    for ax in axes[1]:
        ax.axhline(0, color="0.35", lw=0.8)
    for i, ax in enumerate(axes.ravel()):
        panel_letter(ax, i)
    hh = [mpl.lines.Line2D([], [], marker=STY[c]["marker"], color=STY[c]["color"], mfc="white", ms=4.5, ls="none")
          for c in CASES]
    legend_below(fig, hh, [reg(c) for c in CASES], ncol=2)
    F.save(fig, "ch3_restart")


# ============================================================================== отклонение вдоль моды и сумма дефектов окон
def ch3_modal():
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_W, 215*MM), sharey=True)
    for i, (ax, c) in enumerate(zip(axes.ravel(), CASES)):
        z = np.load(DATA/"restart"/f"restart_{c}.npz")
        kf = float(z["K_FLOW"])
        dn = np.load(DATA/"dense"/f"dense_FK_{c}.npz")
        ms = lambda t: np.interp(t, dn["t"], dn["mdot"])
        t1 = z["tau1"] + 2
        et = z["e_act_t"]
        ea = 2*np.abs(z["e_act"])*kf/ms(et)
        ep = 2*np.abs(z["e_pred"])*kf/ms(t1)
        g = sliding(c)
        v = g("num", "valid").astype(bool)
        tN, AN = g("num", "t_eq")[v], g("num", "rel_amp")[v]
        a = 20.0
        b = 10*np.ceil(max(et[-1], t1[-1])/10)
        ax.plot(et, ea, **ENTITY["pinn"])
        ax.plot(t1, ep, color="#D55E00", ls=DOTTED, lw=1.3)
        ax.plot(tN, AN, color="k", ls="none", marker=".", ms=2.0)
        if ON[c].get("t_th"):
            F.vline(ax, ON[c]["t_th"])
        step = F.nice_step(b - a, 5)
        fixed_ticks(ax, "x", 0, step*np.ceil(b/step), step)
        log_ticks(ax, "y", -14, 0, 2)
        axis_quantity(ax, "x", "$t$", "с", decimals=0)
        axis_quantity(ax, "y", r"$A_{\dot m}$" if i % 2 == 0 else "")
        F.corner(ax, i, reg(c), where="lower right")
    h = [line("pinn"), mpl.lines.Line2D([], [], color="#D55E00", ls=DOTTED, lw=1.3),
         mpl.lines.Line2D([], [], color="k", ls="none", marker=".", ms=4), mpl.lines.Line2D([], [], **AUX)]
    legend_below(fig, h, ["отклонение нейросетевого решения вдоль моды", "сумма перенесённых дефектов окон",
                          "амплитуда колебаний численного решения", r"$t_{\mathrm{th}}$"], ncol=1)
    F.save(fig, "ch3_modal")


if __name__ == "__main__":
    sys.path.insert(0, str(REP))
    names = sys.argv[1:] or ["ch3_ramp_ref", "ch3_onset_num", "ch3_fixed", "ch3_restart", "ch3_modal"]
    for n in names:
        globals()[n]()
