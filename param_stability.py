"""Карта устойчивости по параметрической ветви: Δt-свободный пучок в каждой точке
режимного континуума.

Ветвь u_s(z, N_TPC,0; N_SPC, K_out) — обученная сеть (param_branch). В каждой точке
собирается BE-невязка LSFVP на облаке, и порог ищется из ОБОБЩЁННОЙ задачи

    (A + B) x = lambda * (dt*B) x ,   A = dR/dU1, B = dR/dU0 при U0 = U1

которая не содержит dt (см. _v20_stage1.py): у невязки вида R = F(U1, [g(U1)-g(U0)]/dt)
комбинации A+B = dF/dU и dt*B = -dF/dg_dot от dt не зависят. Спектр BE-отображения
ln(mu)/dt смещён на +lambda^2*dt/2, то есть при lambda ~ i*omega демпфирует на
-omega^2*dt/2 — величину порядка самого инкремента.

Запуск:
    python param_stability.py            # карта по чекпойнту по умолчанию
    python param_stability.py all        # + чувствительность по сидам, все графики
"""
import math
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla
import torch
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
import param_regime as pr
import param_branch as pb

dtype, device = pb.dtype, pb.device
CPCB = pr.CP_PC / pr.BETA_PC

# --- эталон: Churkin TEMPA-SC, Table 2 --------------------------------------------
TABLE2 = {(20, 0.5): (3.21, 1.60), (20, 1.0): (2.80, 2.50), (20, 1.5): (2.93, 3.70),
          (20, 2.0): (3.35, 5.50), (20, 2.5): (3.73, 7.70),
          (10, 1.5): (3.53, 3.00), (5, 1.5): (4.28, 2.40)}
# K_out = 2 устойчив на всех N_SPC (порога в данных нет)


# ---------------------------------------------------------------- ветвь -> состояние
def load_branch(path):
    """Загрузить ветвь и СРАЗУ выставить глобалы param_branch под её координату.

    model.forward нормирует вход на pb.COORD_MAX, а тот инициализируется из
    переменной окружения. Без этой синхронизации predict_flow, вызванный до любого
    расчёта порога, нормирует мощность не на то число и выдаёт мусор.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    model = pb.ParamBranch().to(device=device, dtype=dtype)
    model.load_state_dict(ck["model"])
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    coord = ck.get("COORD", "ntpc0")
    cmax = float(ck.get("COORD_MAX", pb.NTPC0_MAX))
    pb.COORD, pb.COORD_MAX = coord, cmax
    if "EOS_MODE" in ck and ck["EOS_MODE"] != pb.EOS_MODE:
        pb.set_eos(ck["EOS_MODE"])
    return model, coord, cmax


@torch.no_grad()
def branch_state(model, coord, coord_max, cloud, ntpc0, nspc, kout, reg):
    """U = (h на частицах, G_in, int G dz) на облаке cloud для данного N_TPC,0."""
    pb.COORD_MAX = coord_max                       # forward нормирует по глобалу
    N = cloud["N"]
    Z = cloud["zp"].reshape(-1, 1)
    cv = ntpc0 if coord == "ntpc0" else ntpc0 * float(reg["q_scale"])
    C = torch.full_like(Z, float(cv))
    Nv = torch.full_like(Z, float(nspc))
    Kv = torch.full_like(Z, float(kout))
    G_hat, h_hat, _ = model(Z, C, Nv, Kv)
    G = (float(reg["G0_star"]) * G_hat).reshape(-1)
    h = (-nspc + nspc * Z * h_hat).reshape(-1)
    return torch.cat([h, G[:1], (G * cloud["Vi"]).sum().reshape(1)])


# ---------------------------------------------------------------- BE-невязка режима
def step_residual(U1, U0, cloud, sc, dt):
    """R(U1,U0) в R^{N+2}: донорная энергия на частицах, интегральный импульс,
    тождество int G. Структура — v19b, но все константы берутся из режима sc."""
    N = cloud["N"]
    Vi = cloud["Vi"]
    h1, Gin1, IG1 = U1[:N], U1[N], U1[N + 1]
    h0, _, IG0 = U0[:N], U0[N], U0[N + 1]
    rho1, rho0 = pb.rho_of(h1), pb.rho_of(h0)
    rho_t = (rho1 - rho0) / dt
    G1 = Gin1 - torch.cumsum(rho_t * Vi, 0)
    Gm, hm = G1.reshape(1, -1), h1.reshape(1, -1)
    sgn = (cloud["A_C"] @ Gm.T).T
    G_f = torch.where(sgn >= 0, (cloud["A_L"] @ Gm.T).T, (cloud["A_R"] @ Gm.T).T)
    Gh_f = torch.where(sgn >= 0, (cloud["A_L"] @ (Gm * hm).T).T, (cloud["A_R"] @ (Gm * hm).T).T)
    G_f = torch.cat([Gin1.reshape(1, 1), G_f[:, 1:]], 1)
    Gh_f = torch.cat([G_f[:, :1] * sc["h_in"], Gh_f[:, 1:]], 1)
    R_E = (rho1 * h1 - rho0 * h0) / dt + (Gh_f[0, 1:] - Gh_f[0, :-1]) / Vi - sc["NQ"]
    Gout, rout = G_f[0, -1], rho1[-1]
    w0t = torch.full((1, N), sc["w0"], dtype=U1.dtype, device=U1.device)
    dpc = ((rho1 / sc["Fr"]) * Vi).sum() \
        + (pb.Lambda_dyn(G1.reshape(1, -1), hm, w0t).reshape(-1) * G1 * G1.abs() / rho1 * Vi).sum() \
        + 0.5 * pr.K_IN * Gin1 * Gin1.abs() / sc["rho_in"] \
        + 0.5 * sc["kout"] * Gout * Gout.abs() / rout
    R_M = (IG1 - IG0) / dt - (sc["dpi_star"] - dpc)
    R_IG = IG1 - (G1 * Vi).sum()
    return torch.cat([R_E / sc["energy_scale"], (R_M / sc["dpi_star"]).reshape(1), R_IG.reshape(1)])


def leading_lambda(U, cloud, sc, dt=0.1):
    """Ведущее lambda [1/s] из Dt-свободного пучка (A+B)x = lambda (dt B) x."""
    dts = dt / sc["K_TIME"]
    f = lambda a, b: step_residual(a, b, cloud, sc, dts)
    _, B = torch.autograd.functional.jacobian(f, (U.clone(), U.clone()), vectorize=True)
    Asum = torch.autograd.functional.jacobian(lambda u: f(u, u), U.clone(), vectorize=True)
    a = Asum.detach().cpu().numpy()
    m = (dts * B).detach().cpu().numpy()
    alpha, beta = sla.eig(a, m, homogeneous_eigvals=True, right=False)
    ok = np.abs(beta) > 1e-11 * np.max(np.abs(beta))
    lam = alpha[ok] / beta[ok] / sc["K_TIME"]
    k = int(np.argmax(lam.real))
    return complex(lam[k].real, abs(lam[k].imag))


def regime_scalars(nspc, kout, ntpc0):
    r = pr.regime(nspc, kout)
    q_scale = CPCB * r["mdot0"]
    Q = ntpc0 * q_scale
    rho_in = float(pb.rho_of(torch.tensor([-nspc], dtype=dtype, device=device))[0])
    return dict(h_in=-nspc, kout=kout, w0=r["w0"], Fr=r["Fr"], dpi_star=r["dpi_star"],
                K_TIME=r["K_TIME"], G0_star=r["G0_star"], q_scale=q_scale, rho_in=rho_in,
                NQ=pr.BETA_PC / pr.CP_PC * Q / (pr.RHO_PC * r["w0"] * pr.A),
                energy_scale=max(pr.BETA_PC / pr.CP_PC * (pb.NTPC0_MAX * q_scale)
                                 / (pr.RHO_PC * r["w0"] * pr.A), 1.0),
                mdot0=r["mdot0"])


# ---------------------------------------------------------------- порог режима
# PINN-ветвь минимизирует невязку, но не обнуляет её (расход мимо на 2-4 %), а пучок
# линеаризует оператор ВОКРУГ СОСТОЯНИЯ. Линеаризация в состоянии, не удовлетворяющем
# R(U,U)=0, непоследовательна и даёт сдвиг порога ~2 %. Поэтому ветвь доводится
# Ньютоном до неподвижной точки; PINN при этом остаётся предиктором на континууме.
FIXED_POINT = True


def project_fixed_point(U, cloud, sc, dt=0.1, iters=40, tol=1e-12):
    """Ньютон на R(U,U)=0, старт с PINN-ветви. 62 неизвестных, единицы итераций."""
    dts = dt / sc["K_TIME"]
    f = lambda u: step_residual(u, u, cloud, sc, dts)
    U = U.clone()
    for _ in range(iters):
        R = f(U)
        if float(torch.linalg.norm(R)) < tol:
            break
        J = torch.autograd.functional.jacobian(f, U, vectorize=True)
        try:
            U = U + torch.linalg.solve(J, -R)
        except Exception:
            break
    return U


def alpha_at(model, coord, cmax, cloud, nspc, kout, ntpc0):
    sc = regime_scalars(nspc, kout, ntpc0)
    U = branch_state(model, coord, cmax, cloud, ntpc0, nspc, kout, sc)
    if FIXED_POINT:
        U = project_fixed_point(U, cloud, sc)
    return leading_lambda(U, cloud, sc), U, sc


def threshold(model, coord, cmax, cloud, nspc, kout, lo=0.30, hi=2.45):
    """N_TPC,0 порога (alpha=0) и фактический N_TPC* по расходу самой ветви."""
    f = lambda x: alpha_at(model, coord, cmax, cloud, nspc, kout, x)[0].real
    try:
        a_lo, a_hi = f(lo), f(hi)
    except Exception:
        return None
    if not (np.isfinite(a_lo) and np.isfinite(a_hi)) or a_lo * a_hi > 0:
        return None                                   # порога в диапазоне нет
    x = brentq(f, lo, hi, xtol=1e-4)
    lam, U, sc = alpha_at(model, coord, cmax, cloud, nspc, kout, x)
    mdot = float(U[cloud["N"]]) * pr.RHO_PC * sc["w0"] * pr.A
    ntpc = x * sc["q_scale"] / (CPCB * mdot)
    per = 2 * np.pi / abs(lam.imag) if abs(lam.imag) > 1e-9 else np.nan
    return dict(ntpc0=x, ntpc=ntpc, period=per, mdot=mdot, omega=abs(lam.imag))


# ---------------------------------------------------------------- графики
def hi_trained(coord, cmax, nspc):
    """Верхняя граница N_TPC,0, внутри которой ветвь реально обучалась."""
    if coord == "ntpc0":
        return cmax * 0.98
    return cmax / (CPCB * pr.regime(nspc, 20.0)["mdot0"]) * 0.98


def boundary_curve(model, coord, cmax, cloud, kout, ns_list):
    out = []
    for n in ns_list:
        r = threshold(model, coord, cmax, cloud, n, kout, lo=0.30, hi=hi_trained(coord, cmax, n))
        out.append((n, np.nan, np.nan) if r is None else (n, r["ntpc"], r["period"]))
    return np.array(out)


def fig_map(branches, cloud, fname="fig_stability_map.png", qs=True):
    """Граница устойчивости: сеть, точная квазистационарная ветвь и TEMPA-SC табл. 2."""
    KS = [(20.0, "tab:blue"), (10.0, "tab:orange"), (5.0, "tab:green"), (2.0, "tab:red")]
    ns = np.linspace(0.5, 2.5, 17)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    model, coord, cmax = branches[0]
    err_x, err_y, err_c = [], [], []
    for k, c in KS:
        b = boundary_curve(model, coord, cmax, cloud, k, ns)
        m = np.isfinite(b[:, 1])
        if m.any():
            ax[0].plot(b[m, 0], b[m, 1], "-", color=c, lw=2.0)
            ax[1].plot(b[m, 0], b[m, 2], "-", color=c, lw=2.0)
        if qs:
            q = np.array([[n] + ([np.nan, np.nan] if (r := threshold_qs(cloud, n, k)) is None
                                 else [r["ntpc"], r["period"]]) for n in ns])
            mq = np.isfinite(q[:, 1])
            ax[0].plot(q[mq, 0], q[mq, 1], "--", color=c, lw=1.3, alpha=0.85)
            ax[1].plot(q[mq, 0], q[mq, 2], "--", color=c, lw=1.3, alpha=0.85)
    # --- точки бенчмарка: крупные звёзды с подписью ошибки ---------------------
    for (k, n), (t2, p2) in sorted(TABLE2.items()):
        c = dict((q[0], q[1]) for q in KS)[float(k)]
        ax[0].plot(n, t2, "*", color=c, ms=20, mec="k", mew=1.1, zorder=6)
        ax[1].plot(n, p2, "*", color=c, ms=20, mec="k", mew=1.1, zorder=6)
        r = threshold_qs(cloud, n, float(k))
        if r:
            e = 100 * (r["ntpc"] / t2 - 1)
            ax[0].annotate(f"{e:+.1f}%", (n, t2), textcoords="offset points",
                           xytext=(6, 6), fontsize=8, color=c, fontweight="bold")
            err_x.append(n); err_y.append(e); err_c.append(c)
    # --- легенда: отдельно цвет (K_out) и отдельно тип линии --------------------
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=c, lw=2.5, label=f"$K_{{out}}$ = {k:.0f}") for k, c in KS]
    h2 = [Line2D([], [], color="0.35", lw=2.0, ls="-", label="PINN-ветвь (обучена)"),
          Line2D([], [], color="0.35", lw=1.3, ls="--", label="квазистационар (точный)"),
          Line2D([], [], color="0.35", marker="*", ls="none", ms=15, mec="k",
                 label="TEMPA-SC, табл. 2 (эталон)")]
    ax[0].legend(handles=h1 + h2, fontsize=8, loc="upper center", ncol=2)
    ax[0].set_ylabel("$N_{TPC}$ на пороге устойчивости")
    ax[0].set_title("граница устойчивости: расчёт против бенчмарка")
    ax[1].set_ylabel("период ведущей моды [с]"); ax[1].set_title("период у порога")
    for a in ax[:2]:
        a.set_xlabel("$N_{SPC}$"); a.grid(alpha=0.3)
    ax[2].axhline(0, color="k", lw=1.0)
    for x, y, c in zip(err_x, err_y, err_c):
        ax[2].plot(x, y, "*", color=c, ms=18, mec="k", mew=1.0)
    ax[2].set_xlabel("$N_{SPC}$"); ax[2].set_ylabel("отклонение $N_{TPC}$ от табл. 2 [%]")
    ax[2].set_title(f"ошибка против TEMPA-SC (средняя |e| = {np.mean(np.abs(err_y)):.1f} %)")
    ax[2].grid(alpha=0.3); ax[2].set_ylim(-10, 4)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()
    print("->", fname)


def fig_alpha(model, coord, cmax, cloud, fname="fig_alpha_curves.png"):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
    cmap = plt.get_cmap("viridis")
    keys = sorted(TABLE2.keys())
    for i, (k, n) in enumerate(keys):
        hi = hi_trained(coord, cmax, n)
        xs = np.linspace(0.30, hi, 26)
        A, W, NT = [], [], []
        for x in xs:
            lam, U, sc = alpha_at(model, coord, cmax, cloud, n, float(k), x)
            mdot = float(U[cloud["N"]]) * pr.RHO_PC * sc["w0"] * pr.A
            A.append(lam.real); W.append(2 * np.pi / max(abs(lam.imag), 1e-9))
            NT.append(x * sc["q_scale"] / (CPCB * mdot))
        c = cmap(i / max(len(keys) - 1, 1))
        ax[0].plot(NT, A, "-", color=c, lw=1.5, label=f"K={k:.0f}, N$_{{SPC}}$={n}")
        ax[1].plot(NT, W, "-", color=c, lw=1.5)
        t2, p2 = TABLE2[(k, n)]
        ax[0].axvline(t2, color=c, ls=":", lw=1.0)
        ax[1].plot(t2, p2, "o", color=c, ms=7, mec="k", mew=0.7)
    ax[0].axhline(0, color="k", ls="--", lw=1.0)
    ax[0].set_ylabel(r"$\alpha$ [1/с]"); ax[0].set_title(r"инкремент; пунктир — порог табл. 2")
    ax[1].set_ylabel("период [с]"); ax[1].set_title("период; кружки — табл. 2")
    for a in ax:
        a.set_xlabel("$N_{TPC}$"); a.grid(alpha=0.3); a.set_xlim(0, 5)
    ax[0].set_ylim(-4, 1.5); ax[1].set_ylim(0, 12); ax[0].legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()
    print("->", fname)


def fig_seeds(branches, labels, cloud, fname="fig_seed_spread.png"):
    keys = sorted(TABLE2.keys())
    res = np.full((len(branches), len(keys)), np.nan)
    for j, (model, coord, cmax) in enumerate(branches):
        for i, (k, n) in enumerate(keys):
            r = threshold(model, coord, cmax, cloud, n, float(k), hi=hi_trained(coord, cmax, n))
            if r:
                res[j, i] = r["ntpc"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for j, lab in enumerate(labels):
        ax.plot(x, res[j], "o--", ms=5, lw=0.9, alpha=0.8, label=lab)
    ax.plot(x, [TABLE2[k][0] for k in keys], "k*", ms=15, label="TEMPA-SC табл. 2")
    ax.set_xticks(x); ax.set_xticklabels([f"K={k:.0f}\nN={n}" for k, n in keys], fontsize=8)
    ax.set_ylabel("$N_{TPC}$ порога"); ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    ax.set_title("порог по ветвям с разных сидов — чувствительность карты к ошибке ветви")
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()
    print("->", fname)
    return keys, res


def fig_envelopes(model, coord, cmax, cloud, fname="fig_envelopes.png"):
    files = pr.benchmark_files()
    items = sorted(files.items())
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=False)
    for ax, ((n, k), path) in zip(axes.ravel(), items):
        df, _ = pr.read_regime(path)
        t = df["Time [s]"].to_numpy(); P = df["Power [W]"].to_numpy(); gi = df["Flow-in [kg/s]"].to_numpy()
        qs = CPCB * pr.regime(n, k)["mdot0"]
        nt0 = P / qs
        hi = hi_trained(coord, cmax, n)
        m = (P > 0) & (nt0 <= hi)
        sub = np.linspace(0, m.sum() - 1, min(300, m.sum())).astype(int)
        gnet = pb.predict_flow(model, cloud, n, k, nt0[m][sub]) if coord == "ntpc0" \
            else pb.predict_flow(model, cloud, n, k, P[m][sub])
        ax.plot(t, gi, color="k", lw=0.9, alpha=0.55, label="бенчмарк")
        ax.plot(t[m][sub], gnet, color="tab:red", lw=1.6, label="сеть")
        r = threshold(model, coord, cmax, cloud, n, k, hi=hi)
        if r:
            tt = np.interp(r["ntpc0"] * qs, P, t)
            ax.axvline(tt, color="tab:red", ls="--", lw=1.0)
        ax.set_title(f"K_out={k:.0f}, N$_{{SPC}}$={n}", fontsize=9)
        ax.grid(alpha=0.3); ax.set_xlabel("t [с]"); ax.set_ylabel("расход [кг/с]")
    axes.ravel()[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(fname, dpi=120); plt.close()
    print("->", fname)


if __name__ == "__main__":
    cloud = pb.build_cloud(60, 0.0)
    main_ck = "param_branch_q_s2.pt"
    b0 = load_branch(main_ck)
    print(f"основной чекпойнт: {main_ck} (coord={b0[1]})")
    fig_map([b0], cloud)
    fig_alpha(*b0, cloud)
    fig_envelopes(*b0, cloud)
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        cks = [("param_branch_q.pt", "Q, сид 0"), ("param_branch_q_s1.pt", "Q, сид 1"),
               ("param_branch_q_s2.pt", "Q, сид 2"), ("param_branch_q_s3.pt", "Q, сид 3"),
               ("param_branch_ntpc0.pt", "N_TPC,0, сид 0"), ("param_branch_ntpc0_s2.pt", "N_TPC,0, сид 2")]
        br = [load_branch(c) for c, _ in cks]
        keys, res = fig_seeds(br, [l for _, l in cks], cloud)
        print(f"\n{'режим':>12} {'табл.2':>8} " + " ".join(f"{l[:9]:>10}" for _, l in cks) + f" {'разброс':>9}")
        for i, (k, n) in enumerate(keys):
            v = res[:, i]
            print(f"  K={k:.0f} N={n:<4} {TABLE2[(k,n)][0]:8.2f} " +
                  " ".join(f"{x:10.3f}" if np.isfinite(x) else f"{'—':>10}" for x in v) +
                  f" {np.nanmax(v)-np.nanmin(v):9.3f}")


# ---------------------------------------------------------------- «пол» ошибки
def qs_state(cloud, nspc, kout, ntpc0, sc):
    """Точная квазистационарная ветвь: G(z)=const из скалярного баланса, h линейна по z.
    Используется как ДИАГНОСТИКА — сколько ошибки карты не связано с обучением ветви."""
    N = cloud["N"]
    z = cloud["zp"]
    h_in = -nspc
    NQ = sc["NQ"]
    w0t = torch.full((1, N), sc["w0"], dtype=dtype, device=device)

    def imbalance(Gs):
        G = torch.full((1, N), Gs, dtype=dtype, device=device)
        h = (h_in + (NQ / Gs) * z).reshape(1, -1)
        rho = pb.rho_of(h)
        dpc = ((rho / sc["Fr"]) * cloud["Vi"]).sum() \
            + (pb.Lambda_dyn(G, h, w0t) * G * G.abs() / rho * cloud["Vi"]).sum() \
            + 0.5 * pr.K_IN * Gs * abs(Gs) / sc["rho_in"] \
            + 0.5 * kout * Gs * abs(Gs) / float(rho[0, -1])
        return float(dpc) - sc["dpi_star"]

    Gs = brentq(imbalance, 1e-3, 50.0, xtol=1e-13)
    h = h_in + (NQ / Gs) * z
    G = torch.full((N,), Gs, dtype=dtype, device=device)
    U = torch.cat([h, G[:1], (G * cloud["Vi"]).sum().reshape(1)])
    return project_fixed_point(U, cloud, sc) if FIXED_POINT else U


def threshold_qs(cloud, nspc, kout, lo=0.30, hi=6.0):
    def f(x):
        sc = regime_scalars(nspc, kout, x)
        return leading_lambda(qs_state(cloud, nspc, kout, x, sc), cloud, sc).real
    a, b = f(lo), f(hi)
    if not np.isfinite(a) or not np.isfinite(b) or a * b > 0:
        return None
    x = brentq(f, lo, hi, xtol=1e-4)
    sc = regime_scalars(nspc, kout, x)
    U = qs_state(cloud, nspc, kout, x, sc)
    lam = leading_lambda(U, cloud, sc)
    mdot = float(U[cloud["N"]]) * pr.RHO_PC * sc["w0"] * pr.A
    return dict(ntpc0=x, ntpc=x * sc["q_scale"] / (CPCB * mdot),
                period=2 * np.pi / max(abs(lam.imag), 1e-9))
