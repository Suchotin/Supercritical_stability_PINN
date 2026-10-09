"""Параметрический режим TEMPA-SC: (N_SPC, K_out) -> холодная точка, Δp, закон мощности.

Всё выводится, свободных параметров нет:

    ṁ0(N_SPC)         решение холодного баланса при Δp = 0.12 МПа, K_out = 20
    Δp(N_SPC, K_out)  холодный баланс при этом ṁ0 и данном K_out
    Q(t; N_SPC,K_out) общий линейный закон рампы, уровень задаётся режимом

Холодный баланс (канал однороден при h0 = h_pc − N_SPC·Cp_pc/beta_pc):

    Δp = ρ0·g·L + f(Re)·(L/Dh)·G²/(2ρ0) + (K_in + K_out)/2 · G²/ρ0

Корреляция трения — Blasius: она согласуется и с документированным Δp = 0.12 МПа
(118.8–121.7 кПа против 129–131.5 у Swamee), и с холодным расходом (+0.00 % против −5.02 %).
"""
import glob
import math
import re
import warnings

import numpy as np
import pandas as pd
from iapws import IAPWS97
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
from eos_iapws_spline import IAPWSDensitySpline
from read_strict_xlsx import read_strict_xlsx

# --- геометрия и опорное состояние (из Case.build) --------------------------------
L, Dh = 4.2672, 8.36e-3
A = math.pi * Dh ** 2 / 4
P_REF = P_OUT = 25.0e6
RHO_PC, H_PC, CP_PC, BETA_PC = 317.0348, 2152539.0, 76444.66, 0.1285075
K_IN, ROUGH, GRAV = 20.0, 2.5e-5, 9.81
DP_REF, KOUT_REF = 0.12e6, 20.0          # документированная точка бенчмарка

_eos = IAPWSDensitySpline.load("iapws_density_spline_25mpa.npz")

f_blasius = lambda Re: 0.3164 / Re ** 0.25
f_swamee = lambda Re: 0.25 / np.log10(ROUGH / (3.7 * Dh) + 5.74 / Re ** 0.9) ** 2
FRICTION = f_blasius


def cold_state_exact(nspc):
    """h0 [Дж/кг], ρ0 [кг/м³], μ0 [Па·с] холодного канала — прямой вызов IAPWS97."""
    h0 = H_PC + CP_PC / BETA_PC * (-nspc)
    rho0 = float(np.asarray(_eos.eval(P_REF, h0)["rho"]))
    mu0 = IAPWS97(P=P_REF / 1e6, h=h0 / 1e3).mu
    return h0, rho0, mu0


# Холодное состояние зависит ТОЛЬКО от N_SPC, но внутри brentq пересчитывалось на
# каждой итерации корня — это давало 12.8 мс на вызов regime() и съедало 79 % времени
# обучения. Табулируем один раз и интерполируем: функции гладкие, ошибка ~1e-12.
from scipy.interpolate import CubicSpline as _CS

_NS_LO, _NS_HI, _NS_N = 0.3, 2.7, 3841
_NS_GRID = np.linspace(_NS_LO, _NS_HI, _NS_N)
_RHO0_SP = _CS(_NS_GRID, np.array([cold_state_exact(n)[1] for n in _NS_GRID]))
_MU0_SP = _CS(_NS_GRID, np.array([cold_state_exact(n)[2] for n in _NS_GRID]))


def cold_state(nspc):
    """То же, но по табуляции (в обучении зовётся сотни раз за итерацию)."""
    if not (_NS_LO <= nspc <= _NS_HI):
        return cold_state_exact(nspc)
    return (H_PC + CP_PC / BETA_PC * (-nspc), float(_RHO0_SP(nspc)), float(_MU0_SP(nspc)))


def cold_dp(mdot, nspc, kout, fmodel=None):
    """Δp [Па] для прокачки расхода mdot через холодный канал."""
    fmodel = FRICTION if fmodel is None else fmodel
    _, rho0, mu0 = cold_state(nspc)
    G = mdot / A
    Re = G * Dh / mu0
    return (rho0 * GRAV * L
            + fmodel(Re) * L / Dh * G ** 2 / (2 * rho0)
            + (K_IN + kout) / 2 * G ** 2 / rho0)


def cold_mdot(nspc, kout=KOUT_REF, dp=DP_REF, fmodel=None):
    """Расход, который даёт заданный Δp (обращение холодного баланса)."""
    return brentq(lambda m: cold_dp(m, nspc, kout, fmodel) - dp, 1e-3, 1.0)


# ṁ0 в рабочей точке зависит только от N_SPC (K_out=20, Δp=0.12 МПа) — тоже табулируем
_MDOT0_SP = _CS(_NS_GRID, np.array([cold_mdot(n) for n in _NS_GRID]))


def cold_mdot_fast(nspc):
    if not (_NS_LO <= nspc <= _NS_HI):
        return cold_mdot(nspc)
    return float(_MDOT0_SP(nspc))


def regime(nspc, kout, fmodel=None):
    """Рабочая точка режима: ṁ0 задаётся только N_SPC, Δp следует из K_out."""
    mdot0 = cold_mdot(nspc, KOUT_REF, DP_REF, fmodel) if fmodel is not None else cold_mdot_fast(nspc)
    dp_ch = cold_dp(mdot0, nspc, kout, fmodel)
    h0, rho0, mu0 = cold_state(nspc)
    G0 = mdot0 / A
    w0 = G0 / rho0
    return dict(nspc=nspc, kout=kout, mdot0=mdot0, dp_ch=dp_ch, h0=h0, rho0=rho0, mu0=mu0,
                G0=G0, w0=w0, Re0=G0 * Dh / mu0,
                G0_star=G0 / (RHO_PC * w0), dpi_star=dp_ch / (RHO_PC * w0 ** 2),
                Fr=w0 ** 2 / (GRAV * L), rho0_star=rho0 / RHO_PC, h0_star=-nspc,
                K_TIME=L / w0, K_FLOW=RHO_PC * w0 * A)


# --- чтение эталонных файлов ------------------------------------------------------
def load_xlsx(path):
    try:
        df = pd.read_excel(path)
        if df.shape[1] == 0:
            raise ValueError
    except Exception:
        df = read_strict_xlsx(path)
    return df


def benchmark_files():
    out = {}
    for path in sorted(glob.glob("Churkin-Kout*-Nspc*-Transient-Water-Vertical.xlsx")):
        m = re.search(r"Kout(\d+)-Nspc([\d.]+)", path)
        out[(float(m.group(2)), float(m.group(1)))] = path
    return out


def read_regime(path):
    df = load_xlsx(path)[["Time [s]", "Flow-in [kg/s]", "Flow-out [kg/s]", "Power [W]", "NTPC"]]
    df = df.apply(pd.to_numeric, errors="coerce").dropna().sort_values("Time [s]")
    pre = df[(df["Time [s]"] >= 1.0) & (df["Time [s]"] <= 1.8) & (df["Power [W]"].abs() < 1e-12)]
    return df, float(pre["Flow-in [kg/s]"].mean())


if __name__ == "__main__":
    SEP = "=" * 92
    files = benchmark_files()

    print(SEP)
    print("правило Δp: ṁ0 из Δp=0.12 МПа при K_out=20, затем Δp из холодного баланса при данном K_out")
    print(f"{'N_SPC':>6} {'K_out':>6} {'ṁ0 правило':>12} {'ṁ0 файл':>12} {'ошибка':>9}"
          f" {'Δp [кПа]':>10} {'w0 [м/с]':>10} {'K_TIME [с]':>11} {'Δπ*':>9} {'Fr':>10}")
    err = []
    for (nspc, kout), path in sorted(files.items()):
        r = regime(nspc, kout)
        _, mdot_file = read_regime(path)
        e = 100 * (r["mdot0"] / mdot_file - 1)
        err.append(e)
        print(f"{nspc:6.1f} {kout:6.0f} {r['mdot0']:12.6f} {mdot_file:12.6f} {e:+8.3f}%"
              f" {r['dp_ch']/1e3:10.2f} {r['w0']:10.5f} {r['K_TIME']:11.3f} {r['dpi_star']:9.2f} {r['Fr']:10.3e}")
    print(f"\n   ошибка холодного расхода по 8 режимам: max |e| = {max(abs(np.array(err))):.3f} %,"
          f" rms = {np.sqrt(np.mean(np.array(err)**2)):.3f} %")

    print(SEP)
    print("закон мощности: линейная рампа Q(t) = s·(t − t0), проверка общего наклона по всем файлам")
    slopes = []
    for (nspc, kout), path in sorted(files.items()):
        df, _ = read_regime(path)
        t, P = df["Time [s]"].to_numpy(), df["Power [W]"].to_numpy()
        m = (t > 20) & (t < 1000)
        s, b = np.polyfit(t[m], P[m], 1)
        resid = P[m] - (s * t[m] + b)
        slopes.append(s)
        print(f"   N_SPC={nspc:.1f} K_out={kout:2.0f}: наклон {s:9.4f} Вт/с, свободный член {b:12.2f} Вт,"
              f" сдвиг нуля t0 = {-b/s:7.2f} с, rms остатка {np.sqrt(np.mean(resid**2)):.3e} Вт")
    slopes = np.array(slopes)
    print(f"\n   наклон: среднее {slopes.mean():.4f} Вт/с, разброс {100*(slopes.max()/slopes.min()-1):.4f} %")

    print(SEP)
    print("разброс масштабов по континууму (важно для нормировки сети)")
    for name, vals in (("N_SPC ∈ [0.5, 2.5] при K_out=20", [regime(n, 20.0) for n in np.linspace(0.5, 2.5, 5)]),
                       ("K_out ∈ [2, 20] при N_SPC=1.5", [regime(1.5, k) for k in (2.0, 5.0, 10.0, 20.0)])):
        w = np.array([r["w0"] for r in vals]); dpi = np.array([r["dpi_star"] for r in vals])
        fr = np.array([r["Fr"] for r in vals]); g0 = np.array([r["G0_star"] for r in vals])
        print(f"   {name}:")
        print(f"      w0   × {w.max()/w.min():.3f}   K_TIME × {w.max()/w.min():.3f}"
              f"   Δπ* × {dpi.max()/dpi.min():.3f}   Fr × {fr.max()/fr.min():.3f}   G0* × {g0.max()/g0.min():.3f}")
