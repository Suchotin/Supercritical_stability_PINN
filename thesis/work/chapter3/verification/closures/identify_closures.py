"""Какое сочетание замыканий воспроизводит квазистационарный расход ТЕМПА-СК до начала колебаний.

Рабочий скрипт (не текст ВКР). Лёгкий расчёт: стационарные решения, без интегрирования по времени.

В каждой точке рампы ТЕМПА-СК (мощность Q(t) и h_in из книги XLSX, Δp из табл. 1 S14) решается
стационарный баланс импульса одномерного канала с равномерным нагревом при прямом течении:
    Δp = ∫ρg dz + ∫λ/(2D)·G²/ρ dz + K_in·G²/(2ρ_in) + K_out·G²/(2ρ_out)
         + (G²/ρ_out − G²/ρ_in)                         поток импульса
         + c_pl·(G²/(2ρ_in) − G²/(2ρ_out))               камеры: c_pl = 1 (±1, TECDOC-1746 с. 419) или 0
Берётся корень с наибольшим расходом (ветвь, на которой идёт рампа от холодного состояния).

Варианты (2×2×2):
    f0:       Блазиус 0,3164/Re^0,25 (код проекта) | Филоненко (1,82 lg Re − 1,64)^−2
              (EX01, табл. 1.5: для ТЕМПА-СК «Филоненко с учётом поправки Кириллова»)
    поправка: нет | Кириллов (ρ̄/ρ)^0,74, T_w по Диттусу–Болтеру — класс Kirillov74 пакета PINN-К
              (TECDOC-1746, (9-1), (9-7)); тот же код, что в обучении PINN-К
    камеры:   ±1 | 0
Свойства — таблицы проекта IAPWS-95/R12-08 при 25 МПа (PhysicalEOS25), как в PINN и интеграторе.
Расход ТЕМПА-СК в уравнения не входит — только в сравнение.

Проверка инструмента: вариант «Блазиус, без поправки, ±1» = модель V5 интегратора; его стационарный
расход сравнивается с траекторией интегратора (128 КО) до начала колебаний.

Запуск:  /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/closures/identify_closures.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tempa"))
import verify_tempa as vt  # noqa: E402

PROJ = Path("/Users/suchotin/pinn/Supercritical_stability_PINN")
KB = PROJ / "churkin_matrix_20260929" / "K20_N1p5" / "kirillov"     # таблицы и класс поправки PINN-К
sys.path.insert(0, str(KB))
from physical_eos import PhysicalEOS25  # noqa: E402
from kirillov_friction import Kirillov74  # noqa: E402

INTEG = PROJ / "independent_integrator_v5_20261004" / "results"
TAG = "Radau_rtol1e-10_atol1e-12_ms0.05"
DATA, TABLES = HERE / "data", HERE / "tables"
torch.set_default_dtype(torch.float64)

L, D, G_ACC, K_IN = 4.2672, 8.36e-3, 9.81, 20.0
A = math.pi * D ** 2 / 4
DP_TABLE1 = {2: 87e3, 5: 93e3, 10: 100e3, 20: 120e3}        # S14, табл. 1
NZ = 513
CONFIGS = [(f0, corr, pl) for f0 in ("blasius", "filonenko") for corr in ("none", "kirillov") for pl in (1, 0)]
NAME = {"blasius": "Блазиус", "filonenko": "Филоненко", "none": "без поправки", "kirillov": "Кириллов 0,74"}

eos = PhysicalEOS25(KB / "water25_iapws95.npz")
kir = Kirillov74(eos, diameter=D, length=L)
M = eos.meta
H_PC, CP_PC, BETA_PC, RHO_PC = M["h_pc"], M["Cp_pc"], M["beta_pc"], M["rho_pc"]


def hstar(h):
    return BETA_PC / CP_PC * (h - H_PC)


def f0_law(re, law):
    s = torch.sigmoid((re - 2300.0) / 200.0)
    if law == "blasius":
        turb = 0.3164 / re ** 0.25
    else:
        turb = (1.82 * torch.log10(re) - 1.64) ** -2
    return (1 - s) * 64.0 / re + s * turb


def pressure_terms(mdot, q, h_in, kout, cfg):
    """mdot, q — тензоры [B]; возвращает словарь членов, Па, [B]. Сетка z — NZ узлов, трапеции."""
    f0, corr, pl = cfg
    z = torch.linspace(0.0, 1.0, NZ)
    G = (mdot / A)[:, None]
    h = h_in + (q / mdot)[:, None] * z[None, :]
    hs = hstar(h)
    rho = eos.guarded_rho_chi(hs)[0] * RHO_PC
    mu = eos.guarded_viscosity(hs)
    re = (G * D / mu).clamp_min(1.0)
    lam = f0_law(re, f0)
    extra = {}
    if corr == "kirillov":
        _, a = kir.evaluate(G.expand_as(hs), hs, q[:, None].expand_as(hs))
        lam = lam * a["multiplier"]
        extra = dict(tw_max_C=a["wall_temperature_K"].max(1).values - 273.15,
                     mult_min=a["multiplier"].min(1).values)
    rin, rout = rho[:, 0], rho[:, -1]
    Gs = G[:, 0] ** 2
    t = dict(gravity=L * torch.trapezoid(rho * G_ACC, z, dim=1),
             friction=L * torch.trapezoid(lam / (2 * D) * G ** 2 / rho, z, dim=1),
             local_in=K_IN * Gs / (2 * rin), local_out=kout * Gs / (2 * rout),
             convection=Gs / rout - Gs / rin,
             plena=pl * (Gs / (2 * rin) - Gs / (2 * rout)))
    t["total"] = sum(t.values())
    t["h_out_star"] = hs[:, -1]
    t.update(extra)
    return t


def steady_flow(q, h_in, kout, dp, cfg, m_lo=0.01, m_hi=0.2, nscan=240, nbis=60):
    """Наибольший корень Δp(ṁ) = dp при каждой мощности q[B]; dp — число или тензор [B]."""
    q = torch.as_tensor(q, dtype=torch.float64).reshape(-1)
    dp = torch.as_tensor(dp, dtype=torch.float64).expand_as(q)
    B = q.numel()
    grid = torch.logspace(math.log10(m_lo), math.log10(m_hi), nscan)
    res = torch.stack([pressure_terms(torch.full((B,), float(m)), q, h_in, kout, cfg)["total"] - dp
                       for m in grid], 1)                      # [B, nscan]
    sc = (res[:, :-1] * res[:, 1:]) <= 0
    idx = torch.where(sc.any(1), (sc * torch.arange(nscan - 1)).argmax(1), torch.full((B,), -1))
    ok = idx >= 0
    lo = torch.where(ok, grid[idx.clamp_min(0)], torch.nan)
    hi = torch.where(ok, grid[(idx + 1).clamp_min(0)], torch.nan)
    flo = pressure_terms(lo.nan_to_num(0.05), q, h_in, kout, cfg)["total"] - dp
    for _ in range(nbis):
        mid = 0.5 * (lo + hi)
        fm = pressure_terms(mid.nan_to_num(0.05), q, h_in, kout, cfg)["total"] - dp
        left = (flo * fm) <= 0
        hi = torch.where(left, mid, hi)
        lo = torch.where(left, lo, mid)
        flo = torch.where(left, flo, fm)
    root = 0.5 * (lo + hi)
    return root, pressure_terms(root.nan_to_num(0.05), q, h_in, kout, cfg)


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(mean=None, maxabs=None, at_end=None)
    return dict(mean=float(x.mean()), maxabs=float(x[np.argmax(np.abs(x))]), at_end=float(x[-1]))


def main():
    DATA.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    S = vt.load_series()
    out = dict(configs=[list(c) for c in CONFIGS], regimes={}, validation={})
    for key, kout, nspc, _ in vt.REGIMES:
        T = S[(key, "tempa")]
        h_in = float(T.h_in)
        onset = T.onset_first_max()
        t_hi = (onset["t"] - 5.0) if onset else T.t_end
        tt = np.arange(20.0, t_hi + 1e-9, 10.0)
        q = np.interp(tt, T.t, T.power)
        m_in = np.interp(tt, T.t, T.m_in)
        m_mean = 0.5 * (m_in + np.interp(tt, T.t, T.m_out))
        k_cold = (T.t > 1.0) & (T.t < 1.85)
        m_cold = float(np.mean(0.5 * (T.m_in[k_cold] + T.m_out[k_cold])))
        dp = DP_TABLE1[kout]
        R = dict(kout=kout, nspc=nspc, h_in=h_in, dp=dp, m_cold_tempa=m_cold, t_from=float(tt[0]),
                 t_to=float(tt[-1]), n=int(len(tt)), configs={})
        for cfg in CONFIGS:
            cname = "|".join(map(str, cfg))
            mc, _ = steady_flow([0.0], h_in, kout, dp, cfg)
            m, terms = steady_flow(q, h_in, kout, dp, cfg)
            # Δp, при котором холодный расход модели равен холодному расходу ТЕМПА-СК
            dp_c = float(pressure_terms(torch.tensor([m_cold]), torch.tensor([0.0]), h_in, kout, cfg)["total"])
            m2, _ = steady_flow(q, h_in, kout, dp_c, cfg)
            d1 = 100 * (m.numpy() / m_mean - 1)
            d2 = 100 * (m2.numpy() / m_mean - 1)
            row = dict(cold_rel_pct=float(100 * (mc.item() / m_cold - 1)), dp_cold_matched=dp_c,
                       table1=stats(d1), cold_matched=stats(d2),
                       table1_series=d1.tolist(), cold_matched_series=d2.tolist())
            if "tw_max_C" in terms:
                row["tw_max_C"] = float(terms["tw_max_C"].nan_to_num(0).max())
                row["mult_min"] = float(terms["mult_min"].nan_to_num(1).min())
            R["configs"][cname] = row
        R["t"] = tt.tolist()
        R["m_tempa_mean"] = m_mean.tolist()
        R["in_vs_mean_pct"] = stats(100 * (m_in / m_mean - 1))
        out["regimes"][key] = R
        # проверка инструмента: V5 (Блазиус, без поправки, ±1) против интегратора 128 КО
        f = INTEG / f"{key}_n128_{TAG}.npz"
        if f.exists():
            z = np.load(f)
            ti = z["grid_tau"] + 2.0
            mi = 0.5 * (z["grid_mdot_in"] + z["grid_mdot_out"])
            sel = tt <= ti[-1] - 60
            m, _ = steady_flow(q[sel], h_in, kout, dp, ("blasius", "none", 1))
            d = 100 * (m.numpy() / np.interp(tt[sel], ti, mi) - 1)
            mc, _ = steady_flow([0.0], h_in, kout, dp, ("blasius", "none", 1))
            meta = json.loads(str(z["meta"]))
            out["validation"][key] = dict(cold_rel_pct=float(100 * (mc.item() / meta["mdot_cold"] - 1)),
                                          ramp=stats(d), t_to=float(tt[sel][-1]))
        print(key, "done", flush=True)
    (DATA / "closures.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    write_tables(out)


def f(x, nd=2, sign=True):
    if x is None:
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def write_tables(out):
    keys = list(out["regimes"])
    short = {k: k.replace("K20_", "").replace("_N1p5", "").replace("p", ",") for k in keys}
    L_ = ["# Квазистационарный расход: модель при разных замыканиях против ТЕМПА-СК\n",
          "Рабочая таблица. δ = ṁ_модели/ṁ_ТЕМПА − 1, %, ṁ_ТЕМПА — среднее входа и выхода. "
          "Участок — от 20 с до первого максимума N_TPC ТЕМПА-СК минус 5 с, шаг 10 с.\n",
          "## 0. Проверка инструмента: V5 (Блазиус, без поправки, ±1) против интегратора 128 КО\n",
          "| Режим | Холодный расход, % | Рампа: среднее; макс. |δ|, % | до, с |", "|---|---|---|---|"]
    for k, v in out["validation"].items():
        L_.append(f"| {k} | {f(v['cold_rel_pct'], 4)} | {f(v['ramp']['mean'], 3)}; {f(v['ramp']['maxabs'], 3)} | "
                  f"{f(v['t_to'], 0, False)} |")
    for mode, title in [("table1", "Δp из табл. 1 S14"), ("cold_matched", "Δp подобран под холодный расход ТЕМПА-СК")]:
        L_.append(f"\n## {'1' if mode == 'table1' else '2'}. {title}: среднее δ; [в конце участка], %\n")
        L_.append("| f0 | Поправка | Камеры | " + " | ".join(keys) + " | RMS средних |")
        L_.append("|---|---|---|" + "---|" * (len(keys) + 1))
        for cfg in out["configs"]:
            cname = "|".join(map(str, cfg))
            cells, means = [], []
            for k in keys:
                r = out["regimes"][k]["configs"][cname][mode]
                cells.append(f"{f(r['mean'])} [{f(r['at_end'])}]")
                if r["mean"] is not None:
                    means.append(r["mean"])
            rms = float(np.sqrt(np.mean(np.square(means)))) if means else None
            L_.append(f"| {NAME[cfg[0]]} | {NAME[cfg[1]]} | {'±1' if cfg[2] else '0'} | " + " | ".join(cells)
                      + f" | {f(rms, 2, False)} |")
    L_.append("\n## 3. Холодное состояние (Q = 0): δ холодного расхода при Δp из табл. 1, %\n")
    L_.append("| f0 | " + " | ".join(keys) + " |")
    L_.append("|---|" + "---|" * len(keys))
    for f0 in ("blasius", "filonenko"):
        cname = f"{f0}|none|1"
        L_.append(f"| {NAME[f0]} | " + " | ".join(f(out['regimes'][k]['configs'][cname]['cold_rel_pct'])
                                                    for k in keys) + " |")
    L_.append("\n## 4. Участки и Δp\n")
    L_.append("| Режим | Участок, с | Δp табл. 1, кПа | Δp под холодный расход (Блазиус / Филоненко), кПа | Кириллов: T_w max, °C; мин. множитель |")
    L_.append("|---|---|---|---|---|")
    for k in keys:
        r = out["regimes"][k]
        b, fl = r["configs"]["blasius|none|1"], r["configs"]["filonenko|none|1"]
        kk = r["configs"]["blasius|kirillov|1"]
        L_.append(f"| {k} | {f(r['t_from'], 0, False)}–{f(r['t_to'], 0, False)} | {f(r['dp']/1e3, 1, False)} | "
                  f"{f(b['dp_cold_matched']/1e3, 2, False)} / {f(fl['dp_cold_matched']/1e3, 2, False)} | "
                  f"{f(kk.get('tw_max_C'), 0, False)}; {f(kk.get('mult_min'), 3, False)} |")
    (TABLES / "closures.md").write_text("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
    print((TABLES / "closures.md").read_text())
