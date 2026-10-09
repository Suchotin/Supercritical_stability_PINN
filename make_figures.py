"""Все графики карты устойчивости на актуальных ветвях (PB_EOS=raw, расширенный диапазон).

  fig_stability_map.png   граница в (N_SPC, N_TPC), период, панель ошибок
  fig_alpha_curves.png    alpha(N_TPC) и период по восьми режимам бенчмарка
  fig_envelopes.png       расход: сеть против бенчмарка, 8 панелей, с отметкой порога
  fig_eos_ablation.png    corr против raw: пороги по сидам и по квазистационару
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
import param_regime as pr
import param_branch as pb
import param_stability as ps

CLOUD = pb.build_cloud(60, 0.0)
KS = [(20.0, "tab:blue"), (10.0, "tab:orange"), (5.0, "tab:green"), (2.0, "tab:red")]
KCOL = dict(KS)
NS = np.linspace(0.5, 2.5, 17)
MAIN = "param_branch_q_raw_s0.pt"


def _boundary(br, kout, ns=NS):
    out = []
    for n in ns:
        r = ps.threshold(*br, CLOUD, n, kout, lo=0.30, hi=ps.hi_trained(br[1], br[2], n))
        out.append((n, np.nan, np.nan) if r is None else (n, r["ntpc"], r["period"]))
    return np.array(out)


def _boundary_nofp(br, kout, ns=NS):
    """Та же граница, но БЕЗ проекции на неподвижную точку — прежний расчёт."""
    save = ps.FIXED_POINT
    ps.FIXED_POINT = False
    try:
        return _boundary(br, kout, ns)
    finally:
        ps.FIXED_POINT = save


def fig_map(br, fname="fig_stability_map.png"):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    ex, ey, ec = [], [], []
    for k, c in KS:
        b = _boundary(br, k)
        q = _boundary_nofp(br, k)
        for j, a in ((1, ax[0]), (2, ax[1])):
            m = np.isfinite(b[:, j])
            if m.any():
                a.plot(b[m, 0], b[m, j], "-", color=c, lw=2.2)
            mq = np.isfinite(q[:, j])
            a.plot(q[mq, 0], q[mq, j], "--", color=c, lw=1.3, alpha=0.85)
    for (k, n), (t2, p2) in sorted(ps.TABLE2.items()):
        c = KCOL[float(k)]
        ax[0].plot(n, t2, "*", color=c, ms=20, mec="k", mew=1.1, zorder=6)
        ax[1].plot(n, p2, "*", color=c, ms=20, mec="k", mew=1.1, zorder=6)
        r = ps.threshold(*br, CLOUD, n, float(k), hi=ps.hi_trained(br[1], br[2], n))
        if r:
            e = 100 * (r["ntpc"] / t2 - 1)
            ax[0].annotate(f"{e:+.1f}%", (n, t2), textcoords="offset points",
                           xytext=(6, 6), fontsize=8, color=c, fontweight="bold")
            ex.append(n); ey.append(e); ec.append(c)
    h1 = [Line2D([], [], color=c, lw=2.5, label=f"$K_{{out}}$ = {k:.0f}") for k, c in KS]
    h2 = [Line2D([], [], color="0.35", lw=2.2, label="с проекцией на неподвижную точку"),
          Line2D([], [], color="0.35", lw=1.3, ls="--", label="без проекции (прежний расчёт)"),
          Line2D([], [], color="0.35", marker="*", ls="none", ms=15, mec="k",
                 label="TEMPA-SC, табл. 2")]
    ax[0].legend(handles=h1 + h2, fontsize=8, loc="upper center", ncol=2)
    ax[0].set_ylabel("$N_{TPC}$ на пороге"); ax[0].set_title("граница устойчивости (плотность без подгонки, линеаризация в неподвижной точке)")
    ax[1].set_ylabel("период ведущей моды [с]"); ax[1].set_title("период у порога")
    for a in ax[:2]:
        a.set_xlabel("$N_{SPC}$"); a.grid(alpha=0.3)
    ax[2].axhline(0, color="k", lw=1.0)
    for x, y, c in zip(ex, ey, ec):
        ax[2].plot(x, y, "*", color=c, ms=18, mec="k", mew=1.0)
    ax[2].set_xlabel("$N_{SPC}$"); ax[2].set_ylabel("отклонение от табл. 2 [%]")
    ax[2].set_title(f"ошибка порога (средняя |e| = {np.mean(np.abs(ey)):.1f} %)")
    ax[2].grid(alpha=0.3); ax[2].set_ylim(-10, 4)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()
    print("->", fname)


def fig_alpha(br, fname="fig_alpha_curves.png"):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
    cmap = plt.get_cmap("viridis")
    keys = sorted(ps.TABLE2.keys())
    for i, (k, n) in enumerate(keys):
        hi = ps.hi_trained(br[1], br[2], n)
        xs = np.linspace(0.30, hi, 30)
        A, W, NT = [], [], []
        for x in xs:
            lam, U, sc = ps.alpha_at(*br, CLOUD, n, float(k), x)
            md = float(U[CLOUD["N"]]) * pr.RHO_PC * sc["w0"] * pr.A
            A.append(lam.real); W.append(2 * np.pi / max(abs(lam.imag), 1e-9))
            NT.append(x * sc["q_scale"] / (ps.CPCB * md))
        c = cmap(i / max(len(keys) - 1, 1))
        ax[0].plot(NT, A, "-", color=c, lw=1.6, label=f"K={k:.0f}, N$_{{SPC}}$={n}")
        ax[1].plot(NT, W, "-", color=c, lw=1.6)
        t2, p2 = ps.TABLE2[(k, n)]
        ax[0].axvline(t2, color=c, ls=":", lw=1.0)
        ax[1].plot(t2, p2, "*", color=c, ms=15, mec="k", mew=0.8)
    ax[0].axhline(0, color="k", ls="--", lw=1.0)
    ax[0].set_ylabel(r"$\alpha$ [1/с]"); ax[0].set_title(r"инкремент; пунктир — порог табл. 2")
    ax[1].set_ylabel("период [с]"); ax[1].set_title("период; звёзды — табл. 2")
    for a in ax:
        a.set_xlabel("$N_{TPC}$"); a.grid(alpha=0.3); a.set_xlim(0, 6)
    ax[0].set_ylim(-4, 1.5); ax[1].set_ylim(0, 12); ax[0].legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()
    print("->", fname)


def fig_envelopes(br, fname="fig_envelopes.png"):
    model, coord, cmax = br
    items = sorted(pr.benchmark_files().items())
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for a, ((n, k), path) in zip(axes.ravel(), items):
        df, _ = pr.read_regime(path)
        t = df["Time [s]"].to_numpy(); P = df["Power [W]"].to_numpy()
        gi = df["Flow-in [kg/s]"].to_numpy()
        qs = ps.CPCB * pr.regime(n, k)["mdot0"]
        hi = ps.hi_trained(coord, cmax, n)
        m = (P > 0) & (P / qs <= hi)
        sub = np.linspace(0, m.sum() - 1, min(300, m.sum())).astype(int)
        cv = (P / qs)[m][sub] if coord == "ntpc0" else P[m][sub]
        gnet = pb.predict_flow(model, CLOUD, n, k, cv)
        a.plot(t, gi, color="k", lw=0.9, alpha=0.55, label="бенчмарк")
        a.plot(t[m][sub], gnet, color="tab:red", lw=1.6, label="сеть")
        r = ps.threshold(*br, CLOUD, n, k, hi=hi)
        if r:
            a.axvline(np.interp(r["ntpc0"] * qs, P, t), color="tab:red", ls="--", lw=1.2)
        if (int(k), n) in {(int(kk), nn) for kk, nn in ps.TABLE2}:
            a.set_title(f"K_out={k:.0f}, N$_{{SPC}}$={n}   (табл. 2: {ps.TABLE2[(int(k), n)][0]})", fontsize=9)
        else:
            a.set_title(f"K_out={k:.0f}, N$_{{SPC}}$={n}   (устойчив)", fontsize=9)
        a.grid(alpha=0.3); a.set_xlabel("t [с]"); a.set_ylabel("расход [кг/с]")
    axes.ravel()[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fname, dpi=120); plt.close()
    print("->", fname)


def fig_eos(fname="fig_eos_ablation.png"):
    """corr против raw: пороги по двум сидам и по точному квазистационару."""
    keys = sorted(ps.TABLE2.keys())
    data = {}
    for mode in ("corr", "raw"):
        pb.set_eos(mode)
        for s in (0, 1):
            br = ps.load_branch(f"param_branch_q_{mode}_s{s}.pt")
            data[(mode, f"сид {s}")] = [
                (lambda r: r["ntpc"] if r else np.nan)(
                    ps.threshold(*br, CLOUD, n, float(k), hi=ps.hi_trained(br[1], br[2], n)))
                for (k, n) in keys]

    pb.set_eos("raw")
    x = np.arange(len(keys))
    t2 = np.array([ps.TABLE2[k][0] for k in keys])
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
    style = {"сид 0": "o-", "сид 1": "s-"}
    for (mode, lab), v in data.items():
        c = "tab:red" if mode == "corr" else "tab:blue"
        ax[0].plot(x, v, style[lab], color=c, ms=5, lw=1.0, alpha=0.85,
                   label=f"{'с подгонкой' if mode=='corr' else 'без подгонки'}, {lab}")
        ax[1].plot(x, 100 * (np.array(v) / t2 - 1), style[lab], color=c, ms=5, lw=1.0, alpha=0.85)
    ax[0].plot(x, t2, "k*", ms=17, label="TEMPA-SC, табл. 2", zorder=5)
    ax[1].axhline(0, color="k", lw=1.2)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels([f"K={k:.0f}\nN={n}" for k, n in keys], fontsize=8)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("$N_{TPC}$ на пороге"); ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("плотность: подогнанная $r_{eos}$ против чистой IAPWS")
    ax[1].set_ylabel("отклонение от табл. 2 [%]")
    mc = np.mean([np.abs(100 * (np.array(v) / t2 - 1)) for (m_, _), v in data.items() if m_ == "corr"])
    mr = np.mean([np.abs(100 * (np.array(v) / t2 - 1)) for (m_, _), v in data.items() if m_ == "raw"])
    ax[1].set_title(f"средняя |ошибка|: с подгонкой {mc:.2f} %, без подгонки {mr:.2f} %")
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()
    print("->", fname)


if __name__ == "__main__":
    pb.set_eos("raw")
    br = ps.load_branch(MAIN)
    print(f"основная ветвь: {MAIN} (coord={br[1]}, COORD_MAX={br[2]:.3g}, EOS=raw)")
    fig_map(br)
    fig_alpha(br)
    fig_envelopes(br)
    fig_eos()


def fig_dwo(br, fname="fig_dwo.png"):
    """Восстановление DWO из линейной моды: ветвь + Re[v·exp(∫λ dt)] против бенчмарка.

    Амплитуда A0 — единственная свободная величина, подбирается по ОДНОЙ точке
    (первый максимум Чуркина); частота и скорость роста — чисто расчётные.
    """
    import json
    import torch
    import scipy.linalg as sla
    TF = {(r["Kout"], r["Nspc"]): r["t_first"]
          for r in json.load(open("tempa_sc_onset_table.json"))["rows"]}
    model, coord, cmax = br
    keys = [k for k in sorted(ps.TABLE2.keys()) if np.isfinite(TF.get((int(k[0]), k[1]), np.nan))]
    fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
    for a, (k, n) in zip(axes.ravel(), keys):
        kf = float(k)
        df, _ = pr.read_regime(pr.benchmark_files()[(n, kf)])
        t = df["Time [s]"].to_numpy(); P = df["Power [W]"].to_numpy()
        gb = df["Flow-in [kg/s]"].to_numpy()
        qs = ps.CPCB * pr.regime(n, kf)["mdot0"]
        tf = TF[(int(k), n)]
        t0, t1 = tf - 4 * ps.TABLE2[(k, n)][1], t[-1]
        tt = np.linspace(max(t0, t[0] + 30), t1, 600)
        Qt = np.interp(tt, t, P)
        # ветвь, λ(t) и G-компонента ведущего вектора вдоль траектории
        gbr, lam, vg = [], [], []
        for Q in Qt[::12]:
            x = Q / qs
            sc = ps.regime_scalars(n, kf, x)
            U = ps.branch_state(model, coord, cmax, ps.CLOUD if hasattr(ps, "CLOUD") else CLOUD,
                                x, n, kf, sc)
            gbr.append(float(U[CLOUD["N"]]) * pr.RHO_PC * sc["w0"] * pr.A)
            dts = 0.1 / sc["K_TIME"]
            f = lambda p_, q_: ps.step_residual(p_, q_, CLOUD, sc, dts)
            _, B = torch.autograd.functional.jacobian(f, (U.clone(), U.clone()), vectorize=True)
            As = torch.autograd.functional.jacobian(lambda u: f(u, u), U.clone(), vectorize=True)
            w, vr = sla.eig(As.cpu().numpy(), (dts * B).cpu().numpy())
            ok = np.isfinite(w)
            w, vr = w[ok] / sc["K_TIME"], vr[:, ok]
            j = int(np.argmax(w.real))
            v = vr[:, j] / np.linalg.norm(vr[:, j])
            lam.append(complex(w[j].real, abs(w[j].imag)))
            vg.append(v[CLOUD["N"]] * pr.RHO_PC * sc["w0"] * pr.A)
        ts = tt[::12]
        gbr = np.interp(tt, ts, np.array(gbr))
        al = np.interp(tt, ts, np.array([x.real for x in lam]))
        om = np.interp(tt, ts, np.array([x.imag for x in lam]))
        vga = np.interp(tt, ts, np.abs(np.array(vg)))
        vgp = np.interp(tt, ts, np.unwrap(np.angle(np.array(vg))))
        phase = np.concatenate([[0.0], np.cumsum(0.5 * (om[1:] + om[:-1]) * np.diff(tt))])
        grow = np.concatenate([[0.0], np.cumsum(0.5 * (al[1:] + al[:-1]) * np.diff(tt))])
        # рост отсчитывается ОТ точки подгонки t_first: иначе там, где alpha < 0,
        # подгонка раздувает начало окна на порядки
        i_ref = int(np.argmin(np.abs(tt - tf)))
        grow = grow - grow[i_ref]
        # назад по времени линейная мода не продолжается: до онсета амплитуда стоит
        # на уровне затравки, иначе exp(-int alpha) улетает на порядки
        grow[tt < tf] = 0.0
        osc = (vga / max(vga[i_ref], 1e-30)) * np.exp(grow) * np.cos(phase + vgp)
        per = ps.TABLE2[(k, n)][1]
        mb = (t >= tf) & (t <= tf + 2 * per)
        amp_ref = 0.5 * (gb[mb].max() - gb[mb].min()) if mb.sum() > 3 else np.nan
        A0 = amp_ref if np.isfinite(amp_ref) else 0.0
        per_calc = 2 * np.pi / max(om[i_ref], 1e-9)
        a.plot(t, gb, color="0.5", lw=0.8, label="бенчмарк")
        a.plot(tt, gbr, color="tab:red", lw=1.6, label="ветвь (гладкая)")
        a.plot(tt, gbr + A0 * osc, color="tab:blue", lw=1.0, alpha=0.9, label="ветвь + линейная мода")
        a.axvline(tf, color="k", ls=":", lw=1.0)
        a.set_xlim(tt[0], tt[-1])
        lo, hi = np.nanmin(gb[(t >= tt[0]) & (t <= tt[-1])]), np.nanmax(gb[(t >= tt[0]) & (t <= tt[-1])])
        pad = 0.25 * (hi - lo + 1e-9)
        a.set_ylim(lo - pad, hi + pad)
        a.set_title(f"K_out={kf:.0f}, N$_{{SPC}}$={n}   период при $t_{{first}}$: расч. {per_calc:.2f} с / "
                    f"табл. {per:.2f} с", fontsize=9)
        a.grid(alpha=0.3); a.set_xlabel("t [с]"); a.set_ylabel("расход [кг/с]")
    for a in axes.ravel()[len(keys):]:
        a.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fname, dpi=120); plt.close()
    print("->", fname)


def fig_dwo_envelope(br, fname="fig_dwo_envelope.png"):
    """Огибающая колебаний в логарифме: измеренная против расчётной.

    Наклон log A(t) — это и есть alpha, поэтому сравнение прямое и не зависит от
    масштаба оси расхода (в первом максимуме амплитуда ~1e-5 кг/с и на линейной
    шкале не видна вовсе).
    """
    import json
    import pandas as pd
    TF = {(r["Kout"], r["Nspc"]): r["t_first"]
          for r in json.load(open("tempa_sc_onset_table.json"))["rows"]}
    model, coord, cmax = br
    keys = [k for k in sorted(ps.TABLE2.keys()) if np.isfinite(TF.get((int(k[0]), k[1]), np.nan))]
    fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
    for a, (k, n) in zip(axes.ravel(), keys):
        kf = float(k)
        df, _ = pr.read_regime(pr.benchmark_files()[(n, kf)])
        t = df["Time [s]"].to_numpy(); P = df["Power [W]"].to_numpy()
        gb = df["Flow-in [kg/s]"].to_numpy()
        per = ps.TABLE2[(k, n)][1]
        tf = TF[(int(k), n)]
        qs = ps.CPCB * pr.regime(n, kf)["mdot0"]
        dt = np.median(np.diff(t))
        x = gb - pd.Series(gb).rolling(max(11, int(round(4 * per / dt)) | 1),
                                       center=True, min_periods=1).mean().to_numpy()
        env = pd.Series(np.abs(x)).rolling(max(5, int(round(per / dt)) | 1),
                                           center=True, min_periods=1).max().to_numpy()
        m = (t >= tf) & (t <= t[-1] - per) & (env > 0)
        # расчётная огибающая: A(t_first) из данных, дальше exp(int alpha dt)
        ts = np.linspace(tf, t[-1], 60)
        al = []
        for T0 in ts:
            xx = float(np.interp(T0, t, P)) / qs
            # через alpha_at — иначе минуем проекцию на неподвижную точку и получим
            # alpha в одной базе, а порог в другой
            al.append(ps.alpha_at(*br, CLOUD, n, kf, xx)[0].real)
        al = np.array(al)
        grow = np.concatenate([[0.0], np.cumsum(0.5 * (al[1:] + al[:-1]) * np.diff(ts))])
        A0 = float(np.interp(tf, t[m], env[m])) if m.sum() else np.nan
        a.semilogy(t[m], env[m], color="0.4", lw=1.2, label="измеренная")
        a.semilogy(ts, A0 * np.exp(grow), color="tab:blue", lw=2.0, label="расчёт (линейная мода)")
        a.axvline(tf, color="k", ls=":", lw=1.0)
        # наш порог
        r = ps.threshold(*br, CLOUD, n, kf, hi=ps.hi_trained(coord, cmax, n))
        if r:
            tstar = float(np.interp(r["ntpc0"] * qs, P, t))
            a.axvline(tstar, color="tab:blue", ls="--", lw=1.2)
        a_meas = np.polyfit(t[m], np.log(env[m]), 1)[0] if m.sum() > 10 else np.nan
        a_calc = grow[-1] / max(ts[-1] - ts[0], 1e-9)
        a.set_title(f"K_out={kf:.0f}, N$_{{SPC}}$={n}   α: расч. {a_calc:+.3f} / изм. {a_meas:+.3f} 1/с\n"
                    f"$t^*$ расч. {tstar:.0f} с, $t_{{first}}$ {tf:.0f} с (Δ {tstar-tf:+.0f} с)", fontsize=8.5)
        a.grid(alpha=0.3, which="both"); a.set_xlabel("t [с]"); a.set_ylabel("амплитуда [кг/с]")
        a.set_ylim(max(A0 * 1e-2, 1e-7), None)
    for a in axes.ravel()[len(keys):]:
        a.axis("off")
    axes.ravel()[0].legend(fontsize=8, loc="upper left")
    plt.tight_layout(); plt.savefig(fname, dpi=120); plt.close()
    print("->", fname)


def fig_alpha_vs_measured(br, fname="fig_alpha_measured.png"):
    """alpha(t) и период: расчёт против измеренных из данных. БЕЗ подгоняемых величин.

    Линейная теория не определяет амплитуду (задача однородна), поэтому амплитуда здесь
    не участвует вовсе. Измеренный alpha = d(ln A)/dt по огибающей детрендированного
    расхода, измеренный период — по нулям; оба берутся напрямую из файла бенчмарка.
    """
    import json
    import pandas as pd
    TF = {(r["Kout"], r["Nspc"]): r["t_first"]
          for r in json.load(open("tempa_sc_onset_table.json"))["rows"]}
    model, coord, cmax = br
    keys = [k for k in sorted(ps.TABLE2.keys()) if np.isfinite(TF.get((int(k[0]), k[1]), np.nan))]
    fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
    summary = []
    for a, (k, n) in zip(axes.ravel(), keys):
        kf = float(k)
        df, _ = pr.read_regime(pr.benchmark_files()[(n, kf)])
        t = df["Time [s]"].to_numpy(); P = df["Power [W]"].to_numpy()
        gb = df["Flow-in [kg/s]"].to_numpy()
        per = ps.TABLE2[(k, n)][1]
        tf = TF[(int(k), n)]
        qs = ps.CPCB * pr.regime(n, kf)["mdot0"]
        dt = np.median(np.diff(t))
        x = gb - pd.Series(gb).rolling(max(11, int(round(4 * per / dt)) | 1),
                                       center=True, min_periods=1).mean().to_numpy()
        env = pd.Series(np.abs(x)).rolling(max(5, int(round(per / dt)) | 1),
                                           center=True, min_periods=1).max().to_numpy()
        m = (t >= tf) & (t <= t[-1] - per) & (env > 0)
        # измеренный alpha: локальный наклон ln(env) по скользящему окну в 4 периода
        tm, am = [], []
        if m.sum() > 20:
            tt_, ee_ = t[m], np.log(env[m])
            w = max(9, int(round(4 * per / dt)) | 1)
            for i in range(w // 2, len(tt_) - w // 2, max(1, w // 4)):
                sl = slice(i - w // 2, i + w // 2)
                tm.append(tt_[i]); am.append(np.polyfit(tt_[sl], ee_[sl], 1)[0])
        # расчётный alpha
        ts = np.linspace(tf - 3 * per, t[-1], 50)
        ac = []
        for T0 in ts:
            xx = float(np.interp(T0, t, P)) / qs
            sc = ps.regime_scalars(n, kf, xx)
            U = ps.branch_state(model, coord, cmax, CLOUD, xx, n, kf, sc)
            ac.append(ps.leading_lambda(U, CLOUD, sc).real)
        a.plot(tm, am, "o", color="0.35", ms=3.5, label=r"$\alpha$ измеренный")
        a.plot(ts, ac, "-", color="tab:blue", lw=2.0, label=r"$\alpha$ расчётный")
        a.axhline(0, color="k", lw=0.9)
        a.axvline(tf, color="0.35", ls=":", lw=1.2)
        r = ps.threshold(*br, CLOUD, n, kf, hi=ps.hi_trained(coord, cmax, n))
        tstar = float(np.interp(r["ntpc0"] * qs, P, t)) if r else np.nan
        if r:
            a.axvline(tstar, color="tab:blue", ls="--", lw=1.2)
        if tm:
            summary.append((k, n, np.median(am), float(np.interp(np.median(tm), ts, ac)), tstar - tf))
        a.set_title(f"K_out={kf:.0f}, N$_{{SPC}}$={n}\n"
                    f"$t^*$ расч. {tstar:.0f} с, $t_{{first}}$ {tf:.0f} с  (Δ {tstar-tf:+.0f} с)", fontsize=9)
        a.grid(alpha=0.3); a.set_xlabel("t [с]"); a.set_ylabel(r"$\alpha$ [1/с]")
        a.set_xlim(tf - 3 * per, t[-1])
    for a in axes.ravel()[len(keys):]:
        a.axis("off")
    axes.ravel()[0].legend(fontsize=8, loc="upper left")
    plt.tight_layout(); plt.savefig(fname, dpi=120); plt.close()
    print("->", fname)
    print(f"\n{'K_out':>6} {'N_SPC':>6} {'α изм':>8} {'α расч':>8} {'Δt*, с':>8}")
    for k, n, am_, ac_, dts in summary:
        print(f"{k:6d} {n:6.1f} {am_:+8.3f} {ac_:+8.3f} {dts:+8.1f}")
