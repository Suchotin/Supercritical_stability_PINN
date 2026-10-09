"""Сколько зависимости от режима вообще доходит до сети?

Замер без всякой сети: строим КВАЗИСТАЦИОНАРНУЮ ветвь в разных режимах и смотрим,
насколько разъезжаются НОРМИРОВАННЫЕ поля при одинаковой мощности.

Квазистационар решается точно: при ∂/∂t = 0 неразрывность даёт G(z) = const, тогда
энергия G·dh/dz = NQ интегрируется в h(z) = h_in + (NQ/G)·z (строго линейно по z), а
импульс даёт одно скалярное уравнение на G:  dpc(G, h) = Δπ*.

Проверяем:
  (1) насколько нормированные величины G_hat = G/G0*(p) и h_hat = (h−h_in)/(N_SPC·z)
      зависят от режима при фиксированной Q;
  (2) насколько истинная ветвь (транзиент TempaFV) отличается от квазистационара —
      то есть законно ли вообще закладывать эту структуру в анзац.
"""
import json
import math
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
import param_regime as pr
from param_branch import rho_of, Lambda_dyn, build_cloud, dtype, device

SEP = "=" * 94
NZ = 200
_z = torch.tensor((np.arange(NZ) + 0.5) / NZ, dtype=dtype, device=device)
_dz = 1.0 / NZ


def qs_profile(Q, nspc, kout):
    """Квазистационар при мощности Q [Вт]: возвращает G* (скаляр) и h*(z)."""
    r = pr.regime(nspc, kout)
    NQ = pr.BETA_PC / pr.CP_PC * Q / (pr.RHO_PC * r["w0"] * pr.A)
    h_in = -nspc
    rho_in = float(rho_of(torch.tensor([h_in], dtype=dtype, device=device))[0])
    w0 = torch.tensor([[r["w0"]]], dtype=dtype, device=device)

    def dpc_minus(Gs):
        Gt = torch.full((1, NZ), Gs, dtype=dtype, device=device)
        h = h_in + (NQ / Gs) * _z.reshape(1, -1)
        rho = rho_of(h)
        lam = Lambda_dyn(Gt, h, w0)
        grav = (rho / r["Fr"]).sum() * _dz
        fric = (lam * Gt * Gt.abs() / rho).sum() * _dz
        loc = 0.5 * pr.K_IN * Gs * abs(Gs) / rho_in + 0.5 * kout * Gs * abs(Gs) / float(rho[0, -1])
        return float(grav + fric + loc) - r["dpi_star"]

    Gs = brentq(dpc_minus, 1e-3, 50.0, xtol=1e-12)
    h = (h_in + (NQ / Gs) * _z).cpu().numpy()
    return Gs, h, NQ, r


# ------------------------------------------------------------------ (1) разброс по режимам
print(SEP)
print("(1) нормированные величины квазистационара при одинаковой мощности")
print("    G_hat = G*/G0*(p);   h_hat = (h−h_in)/(N_SPC·z) = NQ/(G*·N_SPC)  — по построению константа по z")

REGIMES = ([(n, 20.0) for n in (0.5, 1.0, 1.5, 2.0, 2.5)]
           + [(1.5, k) for k in (2.0, 5.0, 10.0)])
Q_LIST = [20e3, 50e3, 80e3, 110e3]

for Q in Q_LIST:
    print(f"\n    Q = {Q/1e3:5.0f} кВт")
    print(f"      {'N_SPC':>6} {'K_out':>6} {'G* ':>9} {'G_hat':>9} {'h_hat':>9} {'h*_out':>9} {'N_TPC':>8}")
    gh, hh = [], []
    for n, k in REGIMES:
        Gs, h, NQ, r = qs_profile(Q, n, k)
        G_hat = Gs / r["G0_star"]
        h_hat = NQ / (Gs * n)
        mdot = Gs * pr.RHO_PC * r["w0"] * pr.A
        ntpc = Q * pr.BETA_PC / pr.CP_PC / mdot
        gh.append(G_hat); hh.append(h_hat)
        print(f"      {n:6.1f} {k:6.0f} {Gs:9.4f} {G_hat:9.4f} {h_hat:9.4f} {h[-1]:9.4f} {ntpc:8.3f}")
    gh, hh = np.array(gh), np.array(hh)
    print(f"      разброс по режимам: G_hat × {gh.max()/gh.min():.3f}   h_hat × {hh.max()/hh.min():.3f}")

print(SEP)
print("(2) разброс G_hat по всему прямоугольнику параметров при фиксированной Q")
NS = np.linspace(0.5, 2.5, 9)
KS = np.exp(np.linspace(math.log(2.0), math.log(20.0), 7))
for Q in (20e3, 80e3):
    M = np.array([[qs_profile(Q, n, k)[0] / pr.regime(n, k)["G0_star"] for k in KS] for n in NS])
    print(f"    Q={Q/1e3:5.0f} кВт: G_hat ∈ [{M.min():.4f}, {M.max():.4f}], размах × {M.max()/M.min():.3f};"
          f"  по N_SPC × {(M.max(1)/M.min(1)).max():.3f}, по K_out × {(M.max(0)/M.min(0)).max():.3f}")

# ------------------------------------------------------------------ (3) квазистационар против транзиента
print(SEP)
print("(3) истинная ветвь (транзиент TempaFV, реф. режим N_SPC=2.0 K_out=20) против квазистационара")
t0 = time.time()
nb = json.load(open("pinn_v19b_subspace_power.ipynb"))
G = {"__name__": "__main__"}
for i in range(1, 25):
    c = nb["cells"][i]
    if c["cell_type"] == "code":
        exec(compile("".join(c["source"]), f"<v19b {i}>", "exec"), G)
print(f"    [TempaFV прогнан за {time.time()-t0:.0f} s]")

ref, tb, Pb, fib = G["ref"], G["tb"], G["Pb"], G["fib"]
t_sec, gin_kgs = ref["t_sec"], ref["Gin_kgs"]
rows = []
for t_probe in (200.0, 600.0, 1000.0, 1400.0, 1600.0, 1700.0):
    Q = float(np.interp(t_probe, tb, Pb))
    Gs, _, _, r = qs_profile(Q, 2.0, 20.0)
    mdot_qs = Gs * pr.RHO_PC * r["w0"] * pr.A
    mdot_fv = float(np.interp(t_probe, t_sec, gin_kgs))
    mdot_bl = float(np.interp(t_probe, tb, fib))
    rows.append((t_probe, Q, mdot_qs, mdot_fv, mdot_bl))
print(f"    {'t [с]':>7} {'Q [кВт]':>9} {'квазистац.':>12} {'TempaFV':>12} {'бейзлайн':>12}"
      f" {'кс/FV':>9} {'кс/бейзл':>10}")
for t_probe, Q, a, b, c in rows:
    print(f"    {t_probe:7.0f} {Q/1e3:9.1f} {a:12.6f} {b:12.6f} {c:12.6f}"
          f" {100*(a/b-1):+8.2f}% {100*(a/c-1):+9.2f}%")
e = np.array([100 * (a / b - 1) for _, _, a, b, _ in rows])
print(f"\n    отклонение квазистационара от транзиента TempaFV: среднее |e| = {np.abs(e).mean():.2f} %,"
      f" макс {np.abs(e).max():.2f} %")
