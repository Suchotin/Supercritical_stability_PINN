"""Числа таблиц главы 3 к верификации колебаний (07.10.2026; внутренний сценарий): печать строк LaTeX и ch3_osc.json.

Источники — verify_osc.py (sliding_<режим>.npz), onset_analysis.py (onset.json), stationary_analysis.py
(stationary.json), restart_analysis.py на cvh100 (data/restart/restart_<режим>.npz), dense_scan.py, lag_eigs.py.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B ch3_osc_tables.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/"tempa"))
import verify_osc as vo  # noqa: E402

CASES = vo.CASES
KN = {"K20_N0p5": (20, 0.5), "K20_N1p0": (20, 1.0), "K20_N1p5": (20, 1.5), "K20_N2p0": (20, 2.0),
      "K20_N2p5": (20, 2.5), "K10_N1p5": (10, 1.5), "K05_N1p5": (5, 1.5), "K02_N1p5": (2, 1.5)}
ON = json.load(open(HERE/"onset.json"))
ST = json.load(open(HERE/"stationary.json"))
OUT = {}


def f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "---"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", "{,}").replace("-", "$-$").replace("+", "$+$")


def e(x, nd=1):
    if x is None or not np.isfinite(x) or x <= 0:
        return "---"
    m, p = f"{x:.{nd}e}".split("e")
    return f"${m.replace('.', '{,}')}\\cdot10^{{{int(p)}}}$"


def kn(c):
    k, n = KN[c]
    return (f"{k}" if k >= 10 else f"\\hphantom{{0}}{k}") + " & " + f"{n:.1f}".replace(".", ",")


def sl(c):
    z = np.load(vo.DATA/"verify"/f"sliding_{c}.npz")
    return lambda r, q: z[f"{r}__{q}"]


# ------------------------------------------------------------------ 1. эталон по численному решению
import verify_tempa as vt  # noqa: E402
SER = vt.load_series()


def off_kink(c, t_c, ref):
    """Окно оценки (3 местных периода) не захватывает излом мощности в конце таблицы ТЕМПА-СК."""
    t_end = float(SER[(c, "tempa")].t_power[-1])
    return np.abs(t_c - t_end) > 1.5*ref.period(t_c)


print("% === tab:ch3-ramp-ref")
rows = {}
for c in CASES:
    ref = vo.Reference(c)
    g = sl(c)
    # величина поправок на участке t ≥ 100 с (без начального быстрого изменения мощности)
    k = ref.t >= 100
    if c == "K20_N2p5":
        k &= ref.t >= 1317
    corr = (ref.dlag - ref.kappa)[k]
    r = dict(corr_re=float(np.abs(corr.real).max()), corr_im=float(np.abs(corr.imag).max()))
    line = kn(c) + f" & {f(r['corr_re'], 4)} & {f(r['corr_im'], 4)}"
    for run in ("num", "slow"):
        v = g(run, "valid").astype(bool) & off_kink(c, g(run, "t_eq"), ref)
        if c == "K20_N2p5":
            v &= g(run, "t_eq") >= 1405
        A = g(run, "rel_amp")
        w = v & (A >= 1e-6) & (A <= 1e-2)
        ds = np.abs(g(run, "sigma") - g(run, "sigma_ref"))[w]
        dw = np.abs(g(run, "omega")/g(run, "omega_ref") - 1)[w]
        r[run] = dict(n=int(v.sum()), n_mid=int(w.sum()), ds_med=float(np.median(ds)) if w.any() else None,
                      ds_q90=float(np.quantile(ds, .9)) if w.any() else None,
                      ds_max=float(ds.max()) if w.any() else None, dw_med=float(np.median(dw)) if w.any() else None,
                      dw_q90=float(np.quantile(dw, .9)) if w.any() else None, dw_max=float(dw.max()) if w.any() else None,
                      A_lo=float(A[v].min()) if v.any() else None, A_hi=float(A[v].max()) if v.any() else None)
        q = r[run]
        line += f" & {q['n_mid']} & {e(q['ds_med'])} & {e(q['ds_q90'])} & {e(q['dw_med'])}"
    rows[c] = r
    print(line + r" \\ \hline")
OUT["ramp_ref"] = rows

# ------------------------------------------------------------------ 2. возникновение колебаний, две скорости
print("% === tab:ch3-onset-num")
rows = {}
for c in CASES:
    R = ON[c]
    if R.get("t_th") is None:
        print(kn(c) + r" & \multicolumn{9}{c|}{границы устойчивости нет} \\ \hline")
        continue
    n, s = R["num"], R["slow"]
    d1 = n["confirmed"] - R["t_dyn"]
    d2 = s["confirmed"] - R["t_dyn_slow"]
    rows[c] = dict(t_th=R["t_th"], ntpc_th=R["ntpc_th"], dyn_shift=R["t_dyn"] - R["t_th"], t_on=n["confirmed"],
                   n_on=n["confirmed_ntpc"], t_on2=s["confirmed"], n_on2=s["confirmed_ntpc"], ratio=d2/d1,
                   A_th=n.get("A_th"), A_th2=s.get("A_th"), t1=n.get("t_A1e-2"), t1f=n.get("t_A1e-2_formula"),
                   t2=s.get("t_A1e-2"), t2f=s.get("t_A1e-2_formula"))
    q = rows[c]
    print(kn(c) + f" & {f(q['t_th'], 1)} & {f(q['ntpc_th'], 3)} & {f(q['dyn_shift'], 1, True)} & {f(q['t_on'], 1)} & "
          f"{f(q['n_on'], 3)} & {e(q['A_th'])} & {f(q['t_on2'], 1)} & {f(q['n_on2'], 3)} & {e(q['A_th2'])} & "
          f"{f(q['ratio'], 2)}" + r" \\ \hline")
    print(f"%   t(A=1 %): {q['t1']} формула {q['t1f']}; при v/2: {q['t2']} формула {q['t2f']}")
OUT["onset"] = rows

# ------------------------------------------------------------------ 3. ТЕМПА-СК и сетка 61 объём при той же мощности
print("% === tab:ch3-tempa-osc (новые столбцы)")
rows = {}
for c in CASES:
    g = sl(c)
    r = {}
    for run in ("tempa", "num61"):
        v = g(run, "valid").astype(bool)
        A = g(run, "rel_amp")
        w = v & (A >= 1e-4) & (A <= 1e-2)
        r[run] = dict(n=int(w.sum()),
                      ds=float(np.median((g(run, "sigma") - g(run, "sigma_ref"))[w])) if w.any() else None,
                      dw=float(np.median((g(run, "omega")/g(run, "omega_ref") - 1)[w]))*100 if w.any() else None)
    rows[c] = r
    print(kn(c) + f" & {f(r['tempa']['ds'], 3, True)} & {f(r['num61']['ds'], 3, True)} & "
          f"{f(r['tempa']['dw'], 1, True)} & {f(r['num61']['dw'], 1, True)}" + r" \\ \hline"
          + f"   % n {r['tempa']['n']}, {r['num61']['n']}")
OUT["tempa"] = rows

# ------------------------------------------------------------------ 4. постоянная мощность
print("% === tab:ch3-fixed")
for r in ST:
    c = r["case"]
    P, Pn, Pp = r["period"], 2*np.pi/r["num"]["omega"], 2*np.pi/r["pinn"]["omega"]
    print(kn(c) + f" & {f(r['t'], 1)} & {f(r['sigma'], 3, True)} & {f(P, 3)} & {f(r['num']['sigma'], 3, True)} & "
          f"{f(r['pinn']['sigma'], 3, True)} & {f(Pn, 3)} & {f(Pp, 3)} & {f(r['DR'], 3)} & {f(r['DR_pinn'], 3)} & "
          f"{f(r['C'], 3)} & {f(100*r['dm_max_rel'], 1)}" + r" \\ \hline" + f"   % [2, {r['t_A']:.1f}] с")
OUT["fixed"] = ST

# ------------------------------------------------------------------ 5. нейросетевое решение на всём расчёте
print("% === tab:ch3-ramp-pinn")
CL = [(1e-3, 1e-2), (1e-2, 3e-2), (3e-2, 1.0)]
rows = {}
for c in CASES:
    g = sl(c)
    v = g("pinn", "valid").astype(bool)
    A = g("pinn", "rel_amp")
    r = []
    for lo, hi in CL:
        w = v & (A >= lo) & (A < hi)
        r.append(dict(n=int(w.sum()), ds=float(np.median((g("pinn", "sigma") - g("pinn", "sigma_ref"))[w])) if w.sum() >= 3 else None,
                      dw=float(np.median((g("pinn", "omega")/g("pinn", "omega_ref") - 1)[w]))*100 if w.sum() >= 3 else None))
    rows[c] = r
    print(kn(c) + "".join(f" & {f(q['ds'], 3, True)} & {f(q['dw'], 2, True)}" for q in r) + r" \\ \hline"
          + "   % n " + ", ".join(str(q["n"]) for q in r))
OUT["ramp_pinn"] = rows

# ------------------------------------------------------------------ 6. расчёты от состояния нейросетевого решения
print("% === tab:ch3-restart (по классам амплитуды, все режимы)")
CL2 = [(0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 3e-2), (3e-2, 1.0)]
agg = {i: dict(C=[], er=[], ds=[], dw=[], reg=set()) for i in range(len(CL2))}
for c in CASES:
    z = np.load(vo.DATA/"restart"/f"restart_{c}.npz")
    kf = float(z["K_FLOW"])
    h = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
    A = 2*h["m_amp_N"]*kf/h["mstar"]
    okN = (h["m_snr_N"] >= 30) & (h["m_se_N"] <= 3e-3)
    okP = (h["m_snr_P"] >= 30) & (h["m_se_P"] <= 3e-3)
    if c == "K20_N2p5":
        okN &= h["tau0"] + 2 >= 1317
    for i, (lo, hi) in enumerate(CL2):
        k = okN & (A >= lo) & (A < hi)
        if k.any():
            agg[i]["reg"].add(c)
        agg[i]["C"] += list(h["m_C"][k])
        agg[i]["er"] += list(h["m_erel_end"][k])
        kb = k & okP
        agg[i]["ds"] += list((h["m_sigma_P"] - h["m_sigma_N"])[kb])
        agg[i]["dw"] += list((h["m_omega_P"]/h["m_omega_N"] - 1)[kb]*100)
rows = []
for i, (lo, hi) in enumerate(CL2):
    a = agg[i]
    q = dict(lo=lo, hi=hi, n=len(a["C"]), regimes=len(a["reg"]), C_med=float(np.median(a["C"])),
             C_q=[float(np.quantile(a["C"], .1)), float(np.quantile(a["C"], .9))],
             er_med=float(np.median(a["er"])), nb=len(a["ds"]),
             ds_med=float(np.median(a["ds"])) if a["ds"] else None,
             ds_q=[float(np.quantile(a["ds"], .1)), float(np.quantile(a["ds"], .9))] if a["ds"] else None,
             dw_med=float(np.median(a["dw"])) if a["dw"] else None,
             dw_q=[float(np.quantile(a["dw"], .1)), float(np.quantile(a["dw"], .9))] if a["dw"] else None)
    rows.append(q)
    print(f"{lo:g}–{hi:g}: пусков {q['n']} ({q['regimes']} режимов), C мед {q['C_med']:.3f} [{q['C_q'][0]:.3f}; {q['C_q'][1]:.3f}], "
          f"|e|/|a| мед {q['er_med']:.2f}; оба годны {q['nb']}: Δσ мед {q['ds_med']} {q['ds_q']}, Δω/ω мед {q['dw_med']} {q['dw_q']}")
OUT["restart"] = rows

# ------------------------------------------------------------------ 7. дефекты окон и затравка
print("% === tab:ch3-modal")
rows = {}
for c in CASES:
    z = np.load(vo.DATA/"restart"/f"restart_{c}.npz")
    kf = float(z["K_FLOW"])
    dn = np.load(vo.DATA/"dense"/f"dense_FK_{c}.npz")
    ms = lambda t: np.interp(t, dn["t"], dn["mdot"])
    t1 = z["tau1"] + 2
    dt = z["tau1"] - z["tau0"]
    da = 2*np.abs(z["da"])*kf/ms(t1)
    et = z["e_act_t"]
    ea = 2*np.abs(z["e_act"])*kf/ms(et)
    ep = 2*np.abs(z["e_pred"])*kf/ms(t1)
    epi = np.interp(et, t1, ep)
    k = et > 60
    ratio = ea[k]/np.maximum(epi[k], 1e-300)
    R = ON[c]
    tth = R.get("t_th")
    r = dict(da_short=float(np.nanmedian(da[dt <= 1 + 1e-9])), da_long=float(np.nanmedian(da[dt > 1 + 1e-9])),
             ratio_q=[float(x) for x in np.nanquantile(ratio, [.1, .5, .9])],
             e_th=float(np.interp(tth, et, ea)) if tth else None, A_th=R["num"].get("A_th"),
             on_num=R["num"].get("confirmed"), on_pinn=R["pinn"].get("confirmed"),
             t1_num=R["num"].get("t_A1e-2"), t1_pinn=R["pinn"].get("t_A1e-2"))
    # формула запаздывания для момента A = 1 %: ∫σ_ref dt = ln(0,01/A_th) от момента t_dyn с затравкой PINN
    if tth and r["e_th"] and c != "K20_N2p5":
        ref = vo.Reference(c)
        grid = np.arange(R["t_dyn"], ref.t[-1], 0.05)
        cum = np.cumsum(ref.at(grid, 1.0)["sigma_ref"])*0.05
        kk = np.flatnonzero(cum >= np.log(1e-2/r["e_th"]))
        r["t1_pinn_formula"] = float(grid[kk[0]]) if len(kk) else None
    rows[c] = r
    print(kn(c) + f" & {e(r['da_short'])} & {e(r['e_th'])} & {e(r['A_th'])} & "
          f"{f(r['ratio_q'][1], 2)} & {f(r['ratio_q'][0], 2)}--{f(r['ratio_q'][2], 2)} & "
          f"{f(r['t1_pinn'], 1)} & {f(r.get('t1_pinn_formula'), 1)} & {f(r['t1_num'], 1)}" + r" \\ \hline")
OUT["modal"] = rows
(HERE/"ch3_osc.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
