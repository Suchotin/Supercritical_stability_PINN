"""Параметрическая гладкая ветвь u_s(z, N_TPC,0; N_SPC, K_out) — линия v13
(upwind-LSFVP), обобщённая на континуум режимных параметров.

Отличия от v13:
  * вход сети (z, N_TPC,0, N_SPC, K_out) вместо (z, t) — четыре входа против двух;
  * ось времени заменена на ось мощности. Замена ТОЧНАЯ: во всех восьми файлах
    Q(t) = 21.3360·(t − t0) с общим наклоном (разброс 0.0000 %), поэтому
        ∂/∂t* = (L/w0)·(dQ/dt)/q_scale · ∂/∂N_TPC,0,
    а произвольный порежимный сдвиг t0 из постановки исчезает;
  * мощность нормирована порежимно: N_TPC,0 = Q·beta_pc/(Cp_pc·ṁ0(N_SPC)) — при
    одной и той же Q режимы стоят на разном удалении от порога;
  * все величины Case зависят от режима (param_regime): w0, G0*, Δπ*, Fr, масштабы;
  * начальное условие одно на весь континуум: N_TPC,0 = 0 — холодный стационар.

Запуск:
    python param_branch.py selftest        # 20 итераций, проверка что всё считается
    python param_branch.py full            # полное обучение (координата N_TPC,0)
    PB_COORD=q python param_branch.py full # то же на сырой Q — базовая линия ablation
    python param_branch.py validate        # валидация чекпойнта по восьми файлам
"""
import math
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
import param_regime as pr

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float64
SEED = int(os.environ.get("PB_SEED", "0"))
torch.manual_seed(SEED)

DQDT = 21.3360                      # Вт/с, общий наклон рампы во всех восьми файлах

# Координата продвижения к неустойчивости вместо сырой мощности:
#     N_TPC,0(Q, N_SPC) = Q·beta_pc / (Cp_pc · ṁ0(N_SPC))
# ṁ0 зависит только от N_SPC и известна заранее (param_regime) — это порежимный
# масштаб оси мощности, без подгоночных величин. При одной и той же Q разные режимы
# стоят на разном удалении от порога (при 110 кВт N_TPC от 2.3 до 6.4); в N_TPC,0
# они выровнены. Порог реф. режима (K_out=20, N_SPC=2.0) лежит при N_TPC,0 ≈ 1.90.
NTPC0_MAX = 5.5
Q_MAX = 280.0e3                     # Вт — используется только в режиме сравнения COORD="q"
# Диапазон подобран по квазистационару так, чтобы порог помещался во ВСЁМ ящике:
# максимум по (N_SPC, K_out) — N_TPC,0 = 4.53 при K_out = 2, N_SPC = 0.5 (Q = 228 кВт).
NSPC_RANGE = (0.5, 2.5)
KOUT_RANGE = (2.0, 20.0)

# Переключатель координаты (для ablation постановки; по умолчанию — правильная):
#   "ntpc0" — вход N_TPC,0, сэмплирование равномерно по нему, порежимный масштаб Q;
#   "q"     — сырая мощность, общий Q_MAX на все режимы (базовая линия).
COORD = os.environ.get("PB_COORD", "ntpc0")
assert COORD in ("ntpc0", "q"), COORD
COORD_MAX = NTPC0_MAX if COORD == "ntpc0" else Q_MAX


def q_of_ntpc0(ntpc0, mdot0):
    """Физическая мощность [Вт] из N_TPC,0 для режима с холодным расходом mdot0."""
    return ntpc0 * (pr.CP_PC / pr.BETA_PC) * mdot0

# --- облако частиц и МНК-операторы граней (код v13/v19b) --------------------------
P_DEG, P_CONV, R_E_H, R_S_H, UPWIND = 2, 0, 3.1, 0.2, True


def build_cloud(N_P=60, jitter=0.0, seed=0):
    h = 1.0 / N_P
    z_p = (np.arange(N_P) + 0.5) * h
    if jitter > 0:
        rng = np.random.default_rng(seed)
        z_p = np.clip(z_p + jitter * h * rng.uniform(-1, 1, N_P), 0.5 * h * 0.2, 1 - 0.5 * h * 0.2)
        z_p.sort()
    z_f = np.concatenate([[0.0], 0.5 * (z_p[1:] + z_p[:-1]), [1.0]])
    V_i = np.diff(z_f)
    r_e, r_s = R_E_H * h, R_S_H * h

    def lsq_face_weights(zf, side=None, pdeg=None):
        pdeg = P_DEG if pdeg is None else pdeg
        d = z_p - zf
        m = np.abs(d) < r_e
        if side == "L":
            m &= d < 0
        if side == "R":
            m &= d > 0
        idx = np.where(m)[0]
        if side is None and len(idx) < pdeg + 1:
            idx = np.argsort(np.abs(d))[: pdeg + 1]
        if side is not None and len(idx) == 0:
            idx = np.array([int(np.argmin(np.abs(d)))])
        if pdeg == 0:
            idx = np.array([idx[int(np.argmin(np.abs(d[idx])))]])
        p_eff = min(pdeg, len(idx) - 1)
        r = d[idx] / r_s
        w = (1.0 - np.abs(d[idx]) / r_e) ** 2 if len(idx) > p_eff + 1 else np.ones(len(idx))
        P = np.stack([r ** kk for kk in range(p_eff + 1)], 1)
        M = P.T @ (w[:, None] * P)
        coef = np.linalg.solve(M + 1e-12 * np.eye(p_eff + 1), P.T * w)
        return idx, coef[0]

    def build_operator(side_fn, pdeg=None):
        Aop = np.zeros((len(z_f), N_P))
        for f, zf in enumerate(z_f):
            idx, wts = lsq_face_weights(zf, side_fn(f), pdeg)
            Aop[f, idx] = wts
        return torch.tensor(Aop, dtype=dtype, device=device)

    return dict(N=N_P,
                zp=torch.tensor(z_p, dtype=dtype, device=device),
                Vi=torch.tensor(V_i, dtype=dtype, device=device),
                A_C=build_operator(lambda f: None),
                A_L=build_operator(lambda f: "L", P_CONV),
                A_R=build_operator(lambda f: "R", P_CONV))


# --- замыкания: ρ*(h*) с поправкой r_eos и μ(h), как в v13 ------------------------
# Плотность: "corr" — со сплайн-поправкой r_eos (подгон под квазистационарный баланс,
# как в v13/v19b); "raw" — чистый IAPWS, без единого подгоночного множителя.
EOS_MODE = os.environ.get("PB_EOS", "corr")
assert EOS_MODE in ("corr", "raw"), EOS_MODE
CLOSURE_CACHE = "param_closures.npz" if EOS_MODE == "corr" else "param_closures_raw.npz"


def _closure_tables(cache=CLOSURE_CACHE):
    """Таблицы ρ*(h*) (с поправкой r_eos) и μ(h).

    Строятся один раз прогоном ячеек 1–22 ноутбука v19b и кэшируются в .npz, чтобы
    модуль не зависел от ноутбука (важно для переноса на кластер).
    """
    if os.path.exists(cache):
        z = np.load(cache)
        return (torch.tensor(z["hs"], dtype=dtype, device=device),
                torch.tensor(z["rho"], dtype=dtype, device=device),
                torch.tensor(z["mu_h"], dtype=dtype, device=device),
                torch.tensor(z["mu_v"], dtype=dtype, device=device),
                float(z["h_lo"]), float(z["h_hi"]))
    import json
    import matplotlib
    matplotlib.use("Agg")
    nb = json.load(open("pinn_v19b_subspace_power.ipynb"))
    G = {"__name__": "__main__"}
    for i in range(1, 23):                                  # eos, r_eos, TempaFV, tab
        c = nb["cells"][i]
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), f"<v19b {i}>", "exec"), G)
    tab = G["tab"]
    hs = np.asarray(tab.hs)
    rho_tab = tab.rho_sp(hs) * (G["r_eos"](hs) if EOS_MODE == "corr" else 1.0)
    np.savez(cache, hs=hs, rho=rho_tab,
             mu_h=G["mu_spline"].h_grid, mu_v=G["mu_spline"].mu_grid,
             h_lo=tab.h_lo, h_hi=tab.h_hi)
    print(f"таблицы замыканий сохранены -> {cache}")
    return _closure_tables(cache)


_HS, _RHO, _MUH, _MUV, _H_LO, _H_HI = _closure_tables()


def set_eos(mode):
    """Переключить замыкания в рантайме ("corr"/"raw") — нужно, чтобы сравнивать
    ветви с разной плотностью в одном процессе. Оператор устойчивости берёт rho_of
    отсюда же, поэтому режим обязан совпадать с тем, на котором обучалась ветвь."""
    global EOS_MODE, CLOSURE_CACHE, _HS, _RHO, _MUH, _MUV, _H_LO, _H_HI
    assert mode in ("corr", "raw"), mode
    EOS_MODE = mode
    CLOSURE_CACHE = "param_closures.npz" if mode == "corr" else "param_closures_raw.npz"
    _HS, _RHO, _MUH, _MUV, _H_LO, _H_HI = _closure_tables(CLOSURE_CACHE)
    return EOS_MODE


def _interp(x, xs, ys):
    xc = x.clamp(xs[0], xs[-1])
    i = torch.searchsorted(xs, xc.detach().contiguous(), right=True).clamp(1, xs.numel() - 1)
    w = (xc - xs[i - 1]) / (xs[i] - xs[i - 1])
    return (1 - w) * ys[i - 1] + w * ys[i]


def rho_of(hh):
    return _interp(hh, _HS, _RHO)


# --- C2-гладкая плотность: нужна для слабо-нелинейного анализа ---------------------
# Кусочно-линейная _interp даёт rho'' = 0 почти всюду, а именно rho'' у псевдокритики
# насыщает DWO. Строим кубический сплайн один раз (scipy) и вычисляем его полином
# в torch — тогда автоград даёт верные вторую и третью производные.
_SPL = {}


def _spline_coeffs():
    key = CLOSURE_CACHE
    if key not in _SPL:
        from scipy.interpolate import CubicSpline
        hs = _HS.detach().cpu().numpy()
        cs = CubicSpline(hs, _RHO.detach().cpu().numpy(), bc_type="natural")
        _SPL[key] = (torch.tensor(hs, dtype=dtype, device=device),
                     torch.tensor(cs.c, dtype=dtype, device=device))   # (4, n-1)
    return _SPL[key]


def rho_smooth(hh):
    """rho*(h*) как C2-гладкая функция (кубический сплайн, вычисленный в torch)."""
    xs, c = _spline_coeffs()
    hc = hh.clamp(xs[0], xs[-1])
    i = (torch.searchsorted(xs, hc.detach().contiguous(), right=True) - 1).clamp(0, xs.numel() - 2)
    d = hc - xs[i]
    return ((c[0, i] * d + c[1, i]) * d + c[2, i]) * d + c[3, i]


def Lambda_dyn(G, hh, w0):
    """Λ(Re)·L/(2Dh); Re зависит от режима через w0 (тензор, бродкаст по батчу)."""
    h_abs = pr.H_PC + pr.CP_PC / pr.BETA_PC * hh.clamp(_H_LO, _H_HI)
    mu = _interp(h_abs, _MUH, _MUV)
    Re = torch.clamp(pr.RHO_PC * w0 * torch.sqrt(G * G + 1e-12) * pr.Dh / mu, min=1.0)
    s = torch.sigmoid((Re - 2300.0) / 200.0)
    return ((1 - s) * 64.0 / Re + s * 0.3164 / Re ** 0.25) * pr.L / (2.0 * pr.Dh)


# --- режимные величины в виде тензоров --------------------------------------------
_REG_CACHE = {}


def regime_tensors(nspc_np, kout_np):
    """Все зависящие от режима скаляры для батча режимов -> тензоры (B,1)."""
    out = {k: [] for k in ("G0_star", "dpi_star", "Fr", "rho0_star", "w0", "K_TIME", "mdot0", "G0")}
    for n, k in zip(nspc_np, kout_np):
        key = (round(float(n), 6), round(float(k), 6))
        if key not in _REG_CACHE:
            _REG_CACHE[key] = pr.regime(float(n), float(k))
        r = _REG_CACHE[key]
        for kk in out:
            out[kk].append(r[kk])
    t = {kk: torch.tensor(v, dtype=dtype, device=device).reshape(-1, 1) for kk, v in out.items()}
    t["nspc"] = torch.tensor(np.asarray(nspc_np), dtype=dtype, device=device).reshape(-1, 1)
    t["kout"] = torch.tensor(np.asarray(kout_np), dtype=dtype, device=device).reshape(-1, 1)
    t["h_in"] = -t["nspc"]
    t["rho_in"] = rho_of(t["h_in"])
    # Q = координата · q_scale; в режиме "q" координата и есть мощность
    t["q_scale"] = ((pr.CP_PC / pr.BETA_PC) * t["mdot0"] if COORD == "ntpc0"
                    else torch.ones_like(t["mdot0"]))
    t["energy_scale"] = torch.clamp(
        pr.BETA_PC / pr.CP_PC * (COORD_MAX * t["q_scale"]) / (pr.RHO_PC * t["w0"] * pr.A), min=1.0)
    t["mass_scale"] = torch.clamp(t["G0_star"].abs(), min=1.0)
    return t


# --- сеть --------------------------------------------------------------------------
class ParamBranch(nn.Module):
    """u_s(z, N_TPC0, n, k) -> (G_hat, h_hat, Pi_hat); входы нормированы в [-1,1]."""

    def __init__(self, width=128, depth=6, activation="tanh"):
        super().__init__()
        act = nn.Tanh if activation == "tanh" else nn.SiLU
        layers, in_dim = [], 4
        for i in range(depth):
            layers += [nn.Linear(in_dim if i == 0 else width, width), act()]
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(width, 3)

    def forward(self, z, ntpc0, n, k):
        n0, n1 = NSPC_RANGE
        k0, k1 = KOUT_RANGE
        x = torch.cat([2.0 * z - 1.0,
                       2.0 * ntpc0 / COORD_MAX - 1.0,
                       2.0 * (n - n0) / (n1 - n0) - 1.0,
                       2.0 * (torch.log(k) - math.log(k0)) / (math.log(k1) - math.log(k0)) - 1.0],
                      dim=1)
        y = self.head(self.net(x))
        return y[:, 0:1], y[:, 1:2], y[:, 2:3]


def d(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)[0]


def fields(model, cloud, nt0_col, reg):
    """Поля в частицах для батча (режим, N_TPC,0). nt0_col (B,1); reg — regime_tensors.

    Производные по t* — через точную цепочку. Так как ṁ0 от времени не зависит,
        N_TPC,0 = Q/q_scale(p),  dN_TPC,0/dt = (dQ/dt)/q_scale = const(p),
    и потому
        ∂/∂t* = (L/w0)·(dQ/dt)/q_scale · ∂/∂N_TPC,0 .
    """
    B, N = nt0_col.shape[0], cloud["N"]
    Z = cloud["zp"].reshape(1, -1).expand(B, N).reshape(-1, 1)
    Tv = nt0_col.repeat_interleave(N, dim=0).clone().requires_grad_(True)
    Nv = reg["nspc"].repeat_interleave(N, dim=0)
    Kv = reg["kout"].repeat_interleave(N, dim=0)
    G_hat, h_hat, _ = model(Z, Tv, Nv, Kv)
    G0s = reg["G0_star"].repeat_interleave(N, dim=0)
    hin = reg["h_in"].repeat_interleave(N, dim=0)
    nsp = reg["nspc"].repeat_interleave(N, dim=0)
    G = G0s * G_hat
    hh = hin + nsp * Z * h_hat                                  # жёстко h(0) = −N_SPC
    dt_dnt0 = ((pr.L / reg["w0"].repeat_interleave(N, dim=0)) * DQDT
               / reg["q_scale"].repeat_interleave(N, dim=0))
    G_t = d(G, Tv) * dt_dnt0
    h_t = d(hh, Tv) * dt_dnt0
    M = lambda x: x.reshape(B, N)
    return M(G), M(hh), M(G_t), M(h_t)


def lsfvp_residuals(model, cloud, nt0_col, reg):
    G, hh, G_t, h_t = fields(model, cloud, nt0_col, reg)
    eps = 1e-3
    chi = (rho_of(hh + eps) - rho_of(hh - eps)) / (2 * eps)
    rho = rho_of(hh)
    rho_t = chi * h_t
    Q = nt0_col * reg["q_scale"]                                            # физическая мощность
    NQ = pr.BETA_PC / pr.CP_PC * Q / (pr.RHO_PC * reg["w0"] * pr.A)         # (B,1)
    A_C, A_L, A_R, Vi = cloud["A_C"], cloud["A_L"], cloud["A_R"], cloud["Vi"].reshape(1, -1)
    G_f_c = (A_C @ G.T).T
    sgn = G_f_c
    G_f = torch.where(sgn >= 0, (A_L @ G.T).T, (A_R @ G.T).T) if UPWIND else G_f_c
    Gh_f = (torch.where(sgn >= 0, (A_L @ (G * hh).T).T, (A_R @ (G * hh).T).T)
            if UPWIND else (A_C @ (G * hh).T).T)
    Gh_f = torch.cat([G_f[:, :1] * reg["h_in"], Gh_f[:, 1:]], 1)
    R_mass = rho_t + (G_f[:, 1:] - G_f[:, :-1]) / Vi
    R_en = (rho * h_t + hh * rho_t) + (Gh_f[:, 1:] - Gh_f[:, :-1]) / Vi - NQ
    IG_t = (G_t * Vi).sum(1, keepdim=True)
    Gin, Gout, rout = G_f[:, :1], G_f[:, -1:], rho[:, -1:]
    dpc = (((rho / reg["Fr"]) * Vi).sum(1, keepdim=True)
           + (Lambda_dyn(G, hh, reg["w0"]) * G * G.abs() / rho * Vi).sum(1, keepdim=True)
           + 0.5 * pr.K_IN * Gin * Gin.abs() / reg["rho_in"]
           + 0.5 * reg["kout"] * Gout * Gout.abs() / rout)
    R_mom = IG_t - (reg["dpi_star"] - dpc)
    return (R_mass / reg["mass_scale"], R_en / reg["energy_scale"], R_mom / reg["dpi_star"],
            dict(G=G, h=hh, Gin=Gin, Gout=Gout))


W_MASS, W_EN, W_MOM, W_IC = 2.0, 0.5, 20.0, 100.0


def lsfvp_loss(model, cloud, nt0_col, reg):
    R_mass, R_en, R_mom, aux = lsfvp_residuals(model, cloud, nt0_col, reg)
    Lm, Le, Lo = (R_mass ** 2).mean(), (R_en ** 2).mean(), (R_mom ** 2).mean()
    return W_MASS * Lm + W_EN * Le + W_MOM * Lo, dict(mass=Lm, energy=Le, mom=Lo), aux


def ic_loss(model, cloud, reg):
    """N_TPC,0 = 0 (Q = 0): холодный стационар — одно правило на весь континуум."""
    B = reg["nspc"].shape[0]
    t0 = torch.zeros(B, 1, dtype=dtype, device=device)
    G, hh, _, _ = fields(model, cloud, t0, reg)
    return (((G - reg["G0_star"]) / reg["G0_star"]) ** 2).mean() + (((hh - reg["h_in"]) / reg["nspc"]) ** 2).mean()


def sample_batch(n_reg, n_q, rng):
    """Случайные режимы × равномерно по N_TPC,0 — одинаковое покрытие пути к порогу
    во всех режимах (по сырой Q низкие N_SPC уходили за порог, высокие не доходили)."""
    nspc = rng.uniform(*NSPC_RANGE, n_reg)
    kout = np.exp(rng.uniform(math.log(KOUT_RANGE[0]), math.log(KOUT_RANGE[1]), n_reg))
    nspc = np.repeat(nspc, n_q)
    kout = np.repeat(kout, n_q)
    nt0 = rng.uniform(0.0, COORD_MAX, n_reg * n_q)
    return nspc, kout, torch.tensor(nt0, dtype=dtype, device=device).reshape(-1, 1)


PRESETS = {"selftest": dict(adam=20, n_reg=4, n_q=6, lbfgs=0),
           "smoke": dict(adam=1500, n_reg=8, n_q=12, lbfgs=0),
           "full": dict(adam=60000, n_reg=16, n_q=12, lbfgs=0),
           "long": dict(adam=300000, n_reg=16, n_q=12, lbfgs=800),
           # n_reg=128: покрытие плоскости режимов в 8 раз шире за 1.9x времени —
           # масштабирование сублинейно, GPU при n_reg=16 загружен на ~30 %
           "wide": dict(adam=300000, n_reg=128, n_q=12, lbfgs=600)}


def main(preset="smoke", ckpt=None):
    ckpt = ckpt or f"param_branch_{COORD}_{EOS_MODE}_s{SEED}.pt"
    P = PRESETS[preset]
    cloud = build_cloud(60, 0.0)
    model = ParamBranch().to(device=device, dtype=dtype)
    hist = []
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        hist = ck["history"]
        print(f"resume: {ckpt}, {len(hist)} итераций")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(P["adam"], 1), eta_min=1e-5)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    for it in range(1, P["adam"] + 1):
        nspc, kout, nt0 = sample_batch(P["n_reg"], P["n_q"], rng)
        reg = regime_tensors(nspc, kout)
        opt.zero_grad(set_to_none=True)
        L, parts, _ = lsfvp_loss(model, cloud, nt0, reg)
        reg_ic = regime_tensors(*[np.asarray(x) for x in (nspc[::P["n_q"]], kout[::P["n_q"]])])
        Lic = ic_loss(model, cloud, reg_ic)
        tot = L + W_IC * Lic
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append(dict(loss=float(tot), pde=float(L), ic=float(Lic),
                         **{k: float(v) for k, v in parts.items()}))
        if it % max(1, P["adam"] // 20) == 0 or it == 1:
            print(f"adam {it:6d}  loss={float(tot):.3e}  pde={float(L):.3e}"
                  f" (mass {float(parts['mass']):.1e} en {float(parts['energy']):.1e}"
                  f" mom {float(parts['mom']):.1e})  ic={float(Lic):.1e}   ({time.time()-t0:.0f} s)", flush=True)
    if P.get("lbfgs", 0) > 0:                      # полировка, как в v13 (cell 29)
        nspc, kout, nt0 = sample_batch(P["n_reg"] * 4, P["n_q"], rng)
        reg = regime_tensors(nspc, kout)
        reg_ic = regime_tensors(np.asarray(nspc[::P["n_q"]]), np.asarray(kout[::P["n_q"]]))
        lb = torch.optim.LBFGS(model.parameters(), max_iter=P["lbfgs"], history_size=50,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            L, _, _ = lsfvp_loss(model, cloud, nt0, reg)
            tot = L + W_IC * ic_loss(model, cloud, reg_ic)
            tot.backward()
            return tot

        t1 = time.time()
        lb.step(closure)
        L, parts, _ = lsfvp_loss(model, cloud, nt0, reg)
        print(f"lbfgs {P['lbfgs']:5d}  pde={float(L):.3e}"
              f" (mass {float(parts['mass']):.1e} en {float(parts['energy']):.1e}"
              f" mom {float(parts['mom']):.1e})   ({time.time()-t1:.0f} s)", flush=True)
    torch.save({"model": model.state_dict(), "history": hist,
                "COORD": COORD, "COORD_MAX": COORD_MAX, "SEED": SEED, "EOS_MODE": EOS_MODE, "NSPC_RANGE": NSPC_RANGE, "KOUT_RANGE": KOUT_RANGE}, ckpt)
    print("saved ->", ckpt)
    return model, cloud


@torch.no_grad()
def predict_flow(model, cloud, nspc, kout, nt0_np):
    """Расход на входе [кг/с] в точках N_TPC,0 для режима (nspc, kout)."""
    B, N = len(nt0_np), cloud["N"]
    reg = regime_tensors(np.full(B, nspc), np.full(B, kout))
    Z = cloud["zp"].reshape(1, -1).expand(B, N).reshape(-1, 1)
    Tv = torch.tensor(nt0_np, dtype=dtype, device=device).reshape(-1, 1).repeat_interleave(N, dim=0)
    Nv = reg["nspc"].repeat_interleave(N, dim=0)
    Kv = reg["kout"].repeat_interleave(N, dim=0)
    G_hat, _, _ = model(Z, Tv, Nv, Kv)
    G = (reg["G0_star"].repeat_interleave(N, dim=0) * G_hat).reshape(B, N)
    K_FLOW = pr.RHO_PC * reg["w0"][:, 0] * pr.A
    return (G[:, 0] * K_FLOW).cpu().numpy()


def validate(model, cloud, verbose=True):
    """Огибающая расхода сети против восьми файлов бенчмарка (до onset, Q как координата)."""
    files = pr.benchmark_files()
    rows = []
    for (nspc, kout), path in sorted(files.items()):
        df, mdot_file = pr.read_regime(path)
        t = df["Time [s]"].to_numpy()
        P = df["Power [W]"].to_numpy()
        gi = df["Flow-in [kg/s]"].to_numpy()
        nt0_all = P / (q_of_ntpc0(1.0, pr.regime(nspc, kout)["mdot0"]) if COORD == "ntpc0" else 1.0)
        m = (P > 0) & (nt0_all <= COORD_MAX)
        if m.sum() < 10:
            continue
        sub = np.linspace(0, m.sum() - 1, min(400, m.sum())).astype(int)
        nt0 = nt0_all[m][sub]
        g_ref = gi[m][sub]
        g_net = predict_flow(model, cloud, nspc, kout, nt0)
        err = 100 * np.mean(np.abs(g_net - g_ref)) / np.mean(np.abs(g_ref))
        rows.append((nspc, kout, err, float(np.max(np.abs(g_net - g_ref) / g_ref) * 100)))
        if verbose:
            print(f"   N_SPC={nspc:.1f} K_out={kout:4.0f}: средняя ошибка огибающей {err:6.2f} %,"
                  f" макс {rows[-1][3]:6.2f} %   ({COORD} до {nt0.max():.3g})")
    if rows and verbose:
        e = np.array([r[2] for r in rows])
        print(f"\n   по восьми режимам: средняя {e.mean():.2f} %, худшая {e.max():.2f} %")
    return rows


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "validate":
        cloud = build_cloud(60, 0.0)
        model = ParamBranch().to(device=device, dtype=dtype)
        ck = torch.load(f"param_branch_{COORD}_{EOS_MODE}_s{SEED}.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"чекпойнт: {len(ck['history'])} итераций")
        validate(model, cloud)
    else:
        model, cloud = main(mode)
        print("\nвалидация по восьми режимам бенчмарка:")
        validate(model, cloud)
