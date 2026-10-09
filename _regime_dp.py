"""Δp канала по холодному стационарному балансу для всех восьми режимов TEMPA-SC.

Рабочая точка при t=0 задаётся ДОКУМЕНТИРОВАННЫМ холодным расходом из файла; Δp —
результат стационарного баланса импульса, а не подгоночный параметр. Дальше по
переходному процессу Δp держится постоянным (физика Ambrosini: imposed Δp, свободный
расход — не меняется).

Холодный баланс (канал весь при h0 = −N_SPC·Cp_pc/beta_pc, плотность однородна):

    Δp = ρ0·g·L  +  f(Re)·(L/Dh)·G²/(2ρ0)  +  (K_in + K_out)/2 · G²/ρ0
"""
import glob
import math
import re
import warnings

import numpy as np
import pandas as pd
from iapws import IAPWS97

warnings.filterwarnings("ignore")
from eos_iapws_spline import IAPWSDensitySpline
from read_strict_xlsx import read_strict_xlsx

# --- геометрия и опорное состояние (из Case.build) -------------------------------
L, Dh = 4.2672, 8.36e-3
A = math.pi * Dh ** 2 / 4
p_ref = 25.0e6
rho_pc, h_pc, Cp_pc, beta_pc = 317.0348, 2152539.0, 76444.66, 0.1285075
K_IN, ROUGH, GRAV = 20.0, 2.5e-5, 9.81

eos = IAPWSDensitySpline.load("iapws_density_spline_25mpa.npz")

f_blasius = lambda Re: 0.3164 / Re ** 0.25
f_swamee = lambda Re: 0.25 / np.log10(ROUGH / (3.7 * Dh) + 5.74 / Re ** 0.9) ** 2


def load(path):
    try:
        df = pd.read_excel(path)
        if df.shape[1] == 0:
            raise ValueError
    except Exception:
        df = read_strict_xlsx(path)
    return df


def cold_state(nspc):
    """h0, ρ0, μ0 холодного канала для данного N_SPC."""
    h0 = h_pc + Cp_pc / beta_pc * (-nspc)
    rho0 = float(np.asarray(eos.eval(p_ref, h0)["rho"]))
    mu0 = IAPWS97(P=p_ref / 1e6, h=h0 / 1e3).mu
    return h0, rho0, mu0


def cold_dp(mdot, nspc, kout, fmodel=f_blasius):
    """Δp [Па], нужный для прокачки расхода mdot через холодный канал."""
    _, rho0, mu0 = cold_state(nspc)
    G = mdot / A
    Re = G * Dh / mu0
    f = fmodel(Re)
    grav = rho0 * GRAV * L
    fric = f * L / Dh * G ** 2 / (2 * rho0)
    loc = (K_IN + kout) / 2 * G ** 2 / rho0
    return grav + fric + loc, dict(grav=grav, fric=fric, loc=loc, Re=Re, f=f, rho0=rho0, G=G)


# --- сбор восьми режимов ----------------------------------------------------------
rows = []
for path in sorted(glob.glob("Churkin-Kout*-Nspc*-Transient-Water-Vertical.xlsx")):
    m = re.search(r"Kout(\d+)-Nspc([\d.]+)", path)
    kout, nspc = int(m.group(1)), float(m.group(2))
    df = load(path)[["Time [s]", "Flow-in [kg/s]", "Power [W]"]].apply(pd.to_numeric, errors="coerce").dropna()
    pre = df[(df["Time [s]"] >= 1.0) & (df["Time [s]"] <= 1.8) & (df["Power [W]"].abs() < 1e-12)]
    mdot0 = float(pre["Flow-in [kg/s]"].mean())
    dp_b, c = cold_dp(mdot0, nspc, kout, f_blasius)
    dp_s, _ = cold_dp(mdot0, nspc, kout, f_swamee)
    rows.append(dict(kout=kout, nspc=nspc, n=len(pre), mdot0=mdot0, dp_b=dp_b, dp_s=dp_s, **c))

rows.sort(key=lambda r: (r["kout"], r["nspc"]))
SEP = "=" * 96

print(SEP)
print("холодный расход из файлов и Δp из стационарного баланса (Blasius)")
print(f"{'K_out':>6} {'N_SPC':>6} {'ṁ0 [кг/с]':>12} {'ρ0':>8} {'Re':>9} {'f':>8}"
      f" {'грав':>8} {'трение':>8} {'местн.':>8} {'Δp [кПа]':>10} {'Δp/120':>8}")
for r in rows:
    print(f"{r['kout']:6d} {r['nspc']:6.1f} {r['mdot0']:12.6f} {r['rho0']:8.2f} {r['Re']:9.0f} {r['f']:8.5f}"
          f" {r['grav']/1e3:8.2f} {r['fric']/1e3:8.2f} {r['loc']/1e3:8.2f} {r['dp_b']/1e3:10.2f}"
          f" {r['dp_b']/0.12e6:8.3f}")

print(SEP)
ax_k = [r for r in rows if r["nspc"] == 1.5]
ax_n = [r for r in rows if r["kout"] == 20]
sp = lambda v: 100 * (max(v) / min(v) - 1)
print(f"ось K_out (N_SPC=1.5), K_out = {[r['kout'] for r in ax_k]}")
print(f"   ṁ0 : " + ", ".join(f"{r['mdot0']:.6f}" for r in ax_k) + f"   → разброс {sp([r['mdot0'] for r in ax_k]):.4f} %")
print(f"   Δp : " + ", ".join(f"{r['dp_b']/1e3:.1f}" for r in ax_k) + f" кПа → разброс {sp([r['dp_b'] for r in ax_k]):.2f} %")
print(f"ось N_SPC (K_out=20), N_SPC = {[r['nspc'] for r in ax_n]}")
print(f"   ṁ0 : " + ", ".join(f"{r['mdot0']:.6f}" for r in ax_n) + f"   → разброс {sp([r['mdot0'] for r in ax_n]):.4f} %")
print(f"   Δp : " + ", ".join(f"{r['dp_b']/1e3:.1f}" for r in ax_n) + f" кПа → разброс {sp([r['dp_b'] for r in ax_n]):.2f} %")

print(SEP)
print("что было бы при жёстком Δp = 0.12 МПа: холодный расход из того же баланса")
from scipy.optimize import brentq
for r in rows:
    g = brentq(lambda md: cold_dp(md, r["nspc"], r["kout"], f_blasius)[0] - 0.12e6, 0.01, 0.5)
    print(f"   K_out={r['kout']:3d} N_SPC={r['nspc']:.1f}: ṁ(Δp=0.12) = {g:.6f} кг/с"
          f"  против файла {r['mdot0']:.6f}  → ошибка {100*(g/r['mdot0']-1):+6.2f} %")

print(SEP)
print("чувствительность Δp к корреляции трения (Blasius против Swamee)")
for r in rows:
    print(f"   K_out={r['kout']:3d} N_SPC={r['nspc']:.1f}: Δp = {r['dp_b']/1e3:7.2f} (Blasius)"
          f" / {r['dp_s']/1e3:7.2f} (Swamee) кПа  → {100*(r['dp_s']/r['dp_b']-1):+5.2f} %")

np.savez("regime_dp.npz",
         kout=np.array([r["kout"] for r in rows], float),
         nspc=np.array([r["nspc"] for r in rows], float),
         mdot0=np.array([r["mdot0"] for r in rows]),
         dp_blasius=np.array([r["dp_b"] for r in rows]),
         dp_swamee=np.array([r["dp_s"] for r in rows]))
print("\nсохранено в regime_dp.npz")
