"""Этап 1, часть 2.

(A) Тот же Δt-свободный пучок для СОБСТВЕННОЙ пространственной схемы TempaFV
    (донорные потоки по ячейкам, cell-centred G), чтобы сравнить «схема против схемы»
    при полностью снятом Δt: LSFVP-облако vs FV-сетка на одном и том же состоянии.
(B) Связь линейного порога α=0 с ВИДИМЫМ onset бейзлайна: интегрирование exp(∫α dt)
    от t* до порога детектора onset_time (p-p > 1e-3 кг/с) и проверка правдоподобия
    подразумеваемой затравки.
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.linalg as sla
import torch
from scipy.optimize import brentq

warnings.filterwarnings("ignore")

NB = "pinn_v19b_subspace_power.ipynb"
G = {"__name__": "__main__"}
nb = json.load(open(NB))
t0 = time.time()
for i in range(1, 25):
    c = nb["cells"][i]
    if c["cell_type"] == "code":
        exec(compile("".join(c["source"]), f"<v19b cell {i}>", "exec"), G)
src26 = "".join(nb["cells"][26]["source"])
exec(compile(src26.split("\nt0 = time.time()")[0], "<v19b cell 26 head>", "exec"), G)
print(f"\n[setup v19b выполнен за {time.time()-t0:.0f} s]\n")

step_residual, jacobians = G["step_residual"], G["jacobians"]
branch_state, tempa_state = G["branch_state"], G["tempa_state"]
build_cloud = G["build_cloud"]
rho_of, Lambda_dyn, NQ_at = G["rho_of"], G["Lambda_dyn"], G["NQ_at"]
h_in, rho_in, case_fv = G["h_in"], G["rho_in"], G["case_fv"]
K_TIME, K_FLOW, DT = G["K_TIME"], G["K_FLOW"], G["DT"]
dtype, device = G["dtype"], G["device"]
tb, Pb, fib, case = G["tb"], G["Pb"], G["fib"], G["case"]
ref = G["ref"]
SEP = "=" * 78


# ------------------------------------------------------- FV-невязка (схема TempaFV)
def step_residual_fv(U1, U0, t1_star, N, dt):
    """BE-невязка на равномерной сетке со схемой TempaFV: донорные потоки G_i·h_i по
    ЯЧЕЙКАМ (без МНК-реконструкции граней), интегральный импульс, тождество ∫G.
    Состояние и масштабы — те же, что в step_residual, различается только оператор."""
    dz = 1.0 / N
    h1, Gin1, IG1 = U1[:N], U1[N], U1[N + 1]
    h0, Gin0, IG0 = U0[:N], U0[N], U0[N + 1]
    rho1, rho0 = rho_of(h1), rho_of(h0)
    rho_t = (rho1 - rho0) / dt
    G1 = Gin1 - dz * torch.cumsum(rho_t, 0)                       # неразрывность (как в TempaFV)
    Gf = torch.cat([Gin1.reshape(1), G1[:-1]])                    # донор по ячейке слева
    hup = torch.cat([torch.full((1,), h_in, dtype=U1.dtype, device=U1.device), h1[:-1]])
    NQ = NQ_at(t1_star)
    R_E = (rho1 * h1 - rho0 * h0) / dt + (G1 * h1 - Gf * hup) / dz - NQ
    Gout, rout = G1[-1], rho1[-1]
    dpc = (rho1.sum() * dz / case_fv.Fr
           + (Lambda_dyn(G1, h1) * G1 * G1.abs() / rho1).sum() * dz
           + 0.5 * case_fv.kin * Gin1 * Gin1.abs() / rho_in
           + 0.5 * case_fv.kout * Gout * Gout.abs() / rout)
    R_M = (IG1 - IG0) / dt - (case_fv.dpi_star - dpc)
    R_IG = IG1 - (G1 * dz).sum()
    return torch.cat([R_E / case_fv.energy_scale, (R_M / case_fv.dpi_star).reshape(1), R_IG.reshape(1)])


# ------------------------------------------------------- общий Δt-свободный пучок
def canon(l):
    return complex(l.real, abs(l.imag))


def pencil_lambda(res_fn, U, dt):
    """λ ведущей моды из (A+B)x = λ(Δt·B)x; A+B — якобиан R(u,u) (сокращение точное)."""
    _, B = torch.autograd.functional.jacobian(lambda a, b: res_fn(a, b), (U.clone(), U.clone()), vectorize=True)
    Asum = torch.autograd.functional.jacobian(lambda u: res_fn(u, u), U.clone(), vectorize=True)
    a = Asum.detach().cpu().numpy()
    m = (dt * B).detach().cpu().numpy()
    alpha, beta = sla.eig(a, m, homogeneous_eigvals=True, right=False)
    ok = np.abs(beta) > 1e-11 * np.max(np.abs(beta))
    lam = alpha[ok] / beta[ok] / K_TIME
    return canon(lam[np.argmax(lam.real)])


def lam_cloud(t_sec, cl, state_fn, dt=DT):
    t1 = (t_sec - 2.0) / K_TIME
    return pencil_lambda(lambda a, b: step_residual(a, b, t1, cl, dt), state_fn(t1, cl), dt)


def lam_fv(t_sec, cl, state_fn, dt=DT):
    t1 = (t_sec - 2.0) / K_TIME
    N = cl.N
    return pencil_lambda(lambda a, b: step_residual_fv(a, b, t1, N, dt), state_fn(t1, cl), dt)


def tstar_of(lam_fn, cl, state_fn, lo=1400.0, hi=1950.0):
    ts = brentq(lambda t: lam_fn(t, cl, state_fn).real, lo, hi, xtol=0.01)
    return ts, abs(lam_fn(ts, cl, state_fn).imag)


def ntpc_at(ts):
    return float(np.interp(ts, tb, Pb)) / float(np.interp(ts, tb, fib)) * case.beta_pc / case.Cp_pc


# ------------------------------------------------------- (A) схема против схемы
print(SEP)
print("(A) Δt-свободный порог: LSFVP-облако против собственной схемы TempaFV, на одном состоянии")
print("    эталон при Δt=0.1 с (со смещением BE): v15 сетка 60 -> 1804 с / N_TPC 3.476")
print(f"    {'N':>5} {'оператор':<22} {'ветвь':<10} {'t* [s]':>9} {'период':>8} {'N_TPC*':>8}")
rows = []
for N in (60, 128, 320):
    cl = build_cloud(N, 0.0)
    for op_name, fn in (("LSFVP облако", lam_cloud), ("FV донор (TempaFV)", lam_fv)):
        for br_name, br in (("сеть v13", branch_state), ("TempaFV", tempa_state)):
            ts, w = tstar_of(fn, cl, br)
            rows.append((N, op_name, br_name, ts, 2 * np.pi / w, ntpc_at(ts)))
            print(f"    {N:5d} {op_name:<22} {br_name:<10} {ts:9.2f} {2*np.pi/w:8.3f} {ntpc_at(ts):8.4f}")

print("\n    разница схем при одинаковых N и ветви:")
for N in (60, 128, 320):
    a = [r for r in rows if r[0] == N and r[1].startswith("LSFVP") and r[2] == "сеть v13"][0]
    b = [r for r in rows if r[0] == N and r[1].startswith("FV") and r[2] == "сеть v13"][0]
    print(f"      N={N:4d}: LSFVP {a[3]:.2f} с vs FV {b[3]:.2f} с  →  Δ = {b[3]-a[3]:+.2f} с,"
          f" ΔN_TPC = {b[5]-a[5]:+.4f}")

# ------------------------------------------------------- (B) линейный порог -> видимый onset
print(SEP)
print("(B) от линейного порога α=0 к ВИДИМОМУ onset бейзлайна (детектор onset_time: p-p > 1e-3 кг/с)")
cl = build_cloud(320, 0.0)
t_star, w_star = tstar_of(lam_cloud, cl, branch_state)
print(f"    линейный порог (LSFVP, N=320, ветвь сети): t* = {t_star:.2f} с, период {2*np.pi/w_star:.3f} с")

t_grid = np.arange(t_star, 1860.0, 2.0)
alp = np.array([lam_cloud(t, cl, branch_state).real for t in t_grid])
cum = np.concatenate([[0.0], np.cumsum(0.5 * (alp[1:] + alp[:-1]) * np.diff(t_grid))])   # ∫α dt

t_vis_baseline = 1760.0
A_vis = 0.5e-3                                    # половина p-p порога детектора, кг/с
g_at = lambda t: float(np.interp(t, tb, fib))
growth = float(np.exp(np.interp(t_vis_baseline, t_grid, cum)))
print(f"    рост амплитуды exp(∫α dt) от t* до {t_vis_baseline:.0f} с: {growth:.3e}")
print(f"    порог видимости A_vis = {A_vis:.1e} кг/с = {100*A_vis/g_at(t_vis_baseline):.2f} % расхода")
seed = A_vis / growth
print(f"    ⇒ подразумеваемая затравка A0 = {seed:.3e} кг/с = {100*seed/g_at(t_star):.3e} % расхода при t*")

print("\n    обратная задача: при каких затравках предсказанный видимый onset совпадает с 1760 с")
for s_rel in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    A0 = s_rel * g_at(t_star)
    need = np.log(A_vis / A0)
    if cum[-1] < need:
        print(f"      A0 = {s_rel:.0e}·G: не достигает видимости до {t_grid[-1]:.0f} с")
        continue
    t_pred = float(np.interp(need, cum, t_grid))
    print(f"      A0 = {s_rel:.0e}·G(t*) = {A0:.2e} кг/с  →  видимый onset {t_pred:7.1f} с"
          f"  (бейзлайн 1760 с, Δ {t_pred-t_vis_baseline:+.1f} с)")

np.savez("v20_stage1b.npz", t_grid=t_grid, alpha=alp, cum=cum, t_star=t_star,
         rows=np.array([(r[0], r[3], r[4], r[5]) for r in rows]),
         labels=np.array([f"{r[1]}|{r[2]}" for r in rows]))
print("\nсохранено в v20_stage1b.npz")
