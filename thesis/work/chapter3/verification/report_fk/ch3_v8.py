"""Числа главы 3, восьмая редакция (06.10.2026; внутренний отчёт, не текст ВКР). Только единые прогоны обучения.

Один скрипт — одни определения, те же, что записаны в тексте главы формулами:
  mms      — метод изготовленных решений, восемь режимов, сетки 32–512: наблюдаемый порядок по каждой паре соседних
             сеток p = ln(e_N/e_2N)/ln 2; среднее и среднеквадратичное отклонение по 8 режимам × 4 парам (32 значения);
  grid     — численное решение на 61, 64, 128, 256, 512 КО: средний расход 20–1000 с, граница устойчивости N_TPC,th,
             момент t_th, период P_th, момент t_on и N_TPC(t_on); наблюдаемый порядок по 128–256–512 и оценка
             погрешности при 128 КО экстраполяцией Ричардсона;
  fixed    — 15 стационарных режимов при постоянной мощности: σ, P по собственным значениям; σ̂, P̂ по амплитуде моды
             численного решения при возмущении собственным вектором и импульсом мощности;
  tol      — заданная точность интегрирования (K20, N_SPC = 1,5 и 2,5);
  onset    — возникновение колебаний в численном решении: t_th, σ′, a_th (пересчёт назад по инкрементам), a_on,
             запаздывание и его оценка; отклонение нейросетевого решения вдоль моды (e, амплитуда моды a_θ) с
             фактическим моментом перехода на окна ≤ 1 с (по длинам принятых окон, а не по параметру запуска);
  windows  — расписание окон нейросетевого решения: фактический t_cap, доли времени по длинам окон.
Остальные числа (обучение, расход до колебаний, циклы, экстремумы N_SPC = 2,5, сравнение с ТЕМПА-СК) — ch3_numbers.json,
ch3_tables.json (их определения совпадают с текстом главы); здесь они собираются в одну сводку.
Результат — печать и ch3_v8.json. Запуск: /Users/suchotin/pinn/.venv/bin/python -B ch3_v8.py
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402

CASES = br.CASES
OSC = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5"]
SUB = {c: ("results_v2_fresh" if c in ("K20_N2p0", "K20_N2p5") else "results_v2") for c in CASES}
ON_P = {"K20_N0p5": None, "K20_N1p0": 1463.1, "K20_N1p5": 972.7, "K20_N2p0": 1658.6, "K20_N2p5": 1428.6,
        "K10_N1p5": 870.9, "K05_N1p5": 1187.7, "K02_N1p5": None}
OUT = {}
DATA_P = br.DATA


def pair_orders(vals):
    return [float(np.log(vals[i]/vals[i + 1])/np.log(2.0)) for i in range(len(vals) - 1)]


# ------------------------------------------------------------------------------------------- метод изготовленных решений
MMS_Q = [  # (ключ, test, equation, quantity, norm, подпись)
    ("psi_m", "residual", "mass", "interior_cv", "L2", "аппроксимация, баланс массы, объёмы 2…N"),
    ("psi_E", "residual", "energy", "interior_cv", "L2", "аппроксимация, баланс энергии, объёмы 2…N"),
    ("psi_m32", "residual", "mass", "coarse32_average", "L2", "аппроксимация, баланс массы, среднее по 32 объёмам"),
    ("psi_E32", "residual", "energy", "coarse32_average", "L2", "аппроксимация, баланс энергии, среднее по 32 объёмам"),
    ("psi_p", "residual", "momentum", "integral", "L2", "аппроксимация, уравнение импульса"),
    ("psi_m1", "residual", "mass", "first_cv", "abs_max", "аппроксимация, баланс массы, первый объём"),
    ("psi_E1", "residual", "energy", "first_cv", "abs_max", "аппроксимация, баланс энергии, первый объём"),
    ("eps_G", "steady_solution", "G", "all_cv", "L2", "решение, массовая скорость"),
    ("eps_Gin", "steady_solution", "G_in", "inlet_flux", "abs", "решение, массовая скорость на входе"),
    ("eps_h", "steady_solution", "h", "all_cv", "L2", "решение, энтальпия"),
    ("eps_h1", "steady_solution", "h", "first_cv", "abs", "решение, энтальпия в первом объёме"),
]


def mms():
    res = {k: dict(label=lab, orders=[], per_case={}) for k, *_, lab in MMS_Q}
    for c in CASES:
        rows = list(csv.DictReader(open(br.DATA/"mms"/c/"mms_errors.csv")))
        for k, test, eq, q, norm, lab in MMS_Q:
            sel = sorted([r for r in rows if (r["test"], r["equation"], r["quantity"], r["norm"]) == (test, eq, q, norm)],
                         key=lambda r: int(r["N"]))
            e = [float(r["error"]) for r in sel]
            p = pair_orders(e)
            res[k]["orders"] += p
            res[k]["per_case"][c] = dict(N=[int(r["N"]) for r in sel], err=e, orders=p)
    print("MMS: величина | p̃ среднее ± ср.кв. (32 значения) | min…max")
    for k, v in res.items():
        o = np.array(v["orders"])
        v.update(mean=float(o.mean()), std=float(o.std(ddof=1)), min=float(o.min()), max=float(o.max()), n=len(o))
        print(f"  {v['label']}: {v['mean']:.3f} ± {v['std']:.3f} ({v['min']:.3f}…{v['max']:.3f}, n={v['n']})")
    OUT["mms"] = res


# ------------------------------------------------------------------------------------------- сходимость по сетке
def richardson(v128, v256, v512):
    p, mono = br.order(v128, v256, v512)
    if not mono or p is None or p <= 0.5:
        return None, None, None
    ext = v512 + (v512 - v256)/(2**p - 1)
    return p, ext, v128 - ext


def grid():
    res = {}
    print("Сетка: режим | величина | 61, 64, 128, 256, 512 | p̃ (128–256–512) | ε_128 (Ричардсон)")
    for c in CASES:
        rows = br.grid_runs(c)
        r = {}
        for key in ("mean", "on_t", "on_n"):
            r[key] = {n: rows[n][key] for n in br.GRIDS if n in rows}
        for n in br.GRIDS:
            th = br.eig_threshold(c, n)
            th = th.get("threshold") if isinstance(th, dict) else None
            r.setdefault("t_th", {})[n] = th["t"] if th else None
            r.setdefault("ntpc_th", {})[n] = th["ntpc"] if th else None
            r.setdefault("P_th", {})[n] = th["period"] if th else None
            r.setdefault("sig_slope", {})[n] = th["sigma_slope_per_s"] if th else None
        out = {}
        for key, vals in r.items():
            v = [vals.get(n) for n in br.GRIDS]
            if any(x is None for x in v):
                out[key] = dict(vals=v)
                continue
            p, ext, err = richardson(vals[128], vals[256], vals[512])
            out[key] = dict(vals=v, p=p, ext=ext, err128=err,
                            err128_rel=(100*err/ext if err is not None and ext not in (0, None) else None))
            if key in ("mean", "ntpc_th", "P_th", "t_th", "on_t"):
                ps = "—" if p is None else f"{p:.2f}"
                es = "—" if err is None else (f"{100*err/ext:+.3f} %" if key in ("mean", "ntpc_th", "P_th") else f"{err:+.1f} с")
                print(f"  {br.NAME[c]} | {key} | " + ", ".join(f"{x:.6g}" for x in v) + f" | {ps} | {es}")
        if all(out["t_th"]["vals"]) and all(out["on_t"]["vals"]):
            out["delay"] = dict(vals=[a - b for a, b in zip(out["on_t"]["vals"], out["t_th"]["vals"])])
            print(f"  {br.NAME[c]} | t_on − t_th | " + ", ".join(f"{x:.1f}" for x in out["delay"]["vals"]))
        res[c] = out
    OUT["grid"] = res


# ------------------------------------------------------------------------------------------- постоянная мощность
def fixed():
    res = []
    print("Постоянная мощность: режим | t | N_TPC | σ, P (128) | собств. вектор: max|σ̂−σ|, max|P̂−P| по сеткам | "
          "импульс: σ̂ − σ, P̂ − P (128) | |σ128−σ256|, |P128−P256| | max δṁ/ṁ на интервале, %")
    for case, tag, regf in br.fixed_positions():
        I, z = br.fixed_load(case, tag)
        Iev, zev = br.fixed_load(case, tag, "_ev")
        lam = I[128]
        t1 = 12.0 if lam["sigma"] > 0 else 7.0
        fit = br.modal_fit(z[128]["tau"], z[128]["a_re"] + 1j*z[128]["a_im"], 2.0, min(t1, I[128]["tau_stop"]))
        fev = {n: br.modal_fit(zev[n]["tau"], zev[n]["a_re"] + 1j*zev[n]["a_im"], 0.0, 10.0) for n in zev}
        dse = max(abs(fev[n][0] - Iev[n]["sigma"]) for n in fev)
        dpe = max(abs(fev[n][2] - Iev[n]["period"]) for n in fev)
        kf = (z[128]["tau"] >= 2.0) & (z[128]["tau"] <= t1)
        amp = 100*float(np.max(np.abs(z[128]["mdot_in"][kf] - z[128]["mdot_in"][0]))/z[128]["mdot_in"][0])
        row = dict(case=case, t=regf, ntpc=lam["ntpc"], sigma=lam["sigma"], period=lam["period"], ev_dsig=dse, ev_dP=dpe,
                   pulse_sig=fit[0], pulse_P=fit[2], grid_dsig=abs(I[128]["sigma"] - I[256]["sigma"]),
                   grid_dP=abs(I[128]["period"] - I[256]["period"]), amp=amp, interval=[2.0, t1],
                   sig_grids=[I[n]["sigma"] for n in (64, 128, 256)], P_grids=[I[n]["period"] for n in (64, 128, 256)])
        res.append(row)
        print(f"  {br.NAME[case]} | {regf:.1f} | {lam['ntpc']:.3f} | {lam['sigma']:+.4f}, {lam['period']:.3f} | "
              f"{dse:.1e}, {dpe:.1e} | {fit[0] - lam['sigma']:+.4f}, {fit[2] - lam['period']:+.3f} | "
              f"{row['grid_dsig']:.4f}, {row['grid_dP']:.3f} | {amp:.2f}")
    OUT["fixed"] = res


# ------------------------------------------------------------------------------------------- точность интегрирования
def tol():
    from onset_cause import amp as amp_series, eig as eig_case
    res = {}
    for case in ("K20_N1p5", "K20_N2p5"):
        te, se, pe, th = eig_case(case)
        t_th, P = th["t"], th["period"]
        runs = []
        for f in sorted((br.DATA/"tol").glob(f"FK_{case}_n128_Radau_*.npz")):
            zz = np.load(f)
            m = json.loads(str(zz["meta"]))
            t = zz["grid_tau"] + 2.0
            mi = zz["grid_mdot_in"]
            X = br.series_from(case, t, mi, zz["grid_mdot_out"], case)
            o = br.describe(case, X)["onset"]
            runs.append(dict(rtol=m["rtol"], max_step=m["max_step_s"], onset=o["t"] if o else None, stop=m["tau_stop"] + 2.0,
                             steps=m["stats"]["steps"]))
        base = br.integ(case, 128)
        runs.sort(key=lambda r: (r["max_step"] > 1, -r["rtol"]))
        res[case] = dict(t_th=t_th, runs=runs)
        print(f"Точность интегрирования, {br.NAME[case]}: rtol | шаг ≤ | шагов | t_on | остановка (обратное течение)")
        for r in runs:
            print(f"  {r['rtol']:g} | {r['max_step']:g} | {r['steps']} | {r['onset']} | {r['stop']:.2f}")
    OUT["tol"] = res


# ------------------------------------------------------------------------------------------- окна нейросетевого решения
def windows():
    res = {}
    print("Окна: режим | фактический t_cap (конец последнего окна > 1 с) | окон | доля времени: > 1 с, 1 с, < 1 с | "
          "наименьшее окно | длина окна до t_cap: медиана последних 60 с")
    for c in CASES:
        d = br.DATA/"pinn_ramp"/c/SUB[c]
        dg = json.load(open(d/"diagnostics.json"))
        acc = [x for x in dg if x.get("accepted")]
        t0 = np.array([x["t0"] + 2 for x in acc])
        L = np.array([x["t1"] - x["t0"] for x in acc])
        big = np.flatnonzero(L > 1 + 1e-9)
        t_switch = float(t0[big[-1]] + L[big[-1]])          # конец последнего окна длиннее 1 с
        man = json.load(open(d/"manifest.json"))
        t_cap = float(min(1402.0, man["window_policy"]["cap_start_tau_s"] + 2.0))   # правило п. 2.3.4
        tot = L.sum()
        k60 = (t0 + L > t_cap - 60) & (t0 + L <= t_cap + 1e-9)
        res[c] = dict(t_cap=t_cap, t_switch=t_switch, n=len(acc), share_long=float(L[L > 1 + 1e-9].sum()/tot),
                      share_1=float(L[np.abs(L - 1) < 1e-6].sum()/tot), share_short=float(L[L < 1 - 1e-6].sum()/tot),
                      min_L=float(L.min()), max_L=float(L.max()), median_L_before_cap=float(np.median(L[k60])) if k60.any() else None,
                      t_end=float(t0[-1] + L[-1]))
        r = res[c]
        print(f"  {br.NAME[c]} | {t_cap:.2f} (конец длинного окна {t_switch:.2f}) | {r['n']} | {r['share_long']:.3f}, {r['share_1']:.3f}, {r['share_short']:.3f} | "
              f"{r['min_L']:.4f} | {r['median_L_before_cap']}")
    OUT["windows"] = res


# ------------------------------------------------------------------------------------------- возникновение колебаний, мода
def onset():
    w = OUT["windows"]
    res = {}
    print("Мода: режим | t_th | σ′ | a_th (числ., пересчёт; разброс ln) | a_on | t_on − t_th | оценка | "
          "|e|, |a_θ| при t_th | |e| при t_cap | рост ln|e| и средняя σ: [t_cap или начало данных; t_on,θ (или t_on)]")
    for c in OSC:
        z = np.load(br.DATA/"ramp_modal_all"/f"{c}.npz")
        t = z["tau"] + 2.0
        dt = t[1] - t[0]
        et, lam, YL, US = z["eig_t"], z["lam"], z["YL"], z["US"]
        eig = json.load(open(br.DATA/"eigs"/f"FK_{c}.json"))
        th, sp, P_th = eig["threshold"]["t"], eig["threshold"]["sigma_slope_per_s"], eig["threshold"]["period"]
        yl = np.array([np.interp(t, et, YL[:, j].real) + 1j*np.interp(t, et, YL[:, j].imag) for j in range(YL.shape[1])]).T
        us = np.array([np.interp(t, et, US[:, j]) for j in range(US.shape[1])]).T
        sig = np.interp(t, et, lam.real)
        a = np.sum(np.conj(yl)*(z["U_int"] - us), 1)
        n = max(3, int(round(P_th/dt)))
        k = np.ones(n)/n
        ak = a - (np.convolve(a.real, k, "same") + 1j*np.convolve(a.imag, k, "same"))
        ok = (t > t[0] + P_th) & (t < t[-1] - P_th)
        cum = np.concatenate([[0], np.cumsum(0.5*(sig[1:] + sig[:-1])*dt)])
        I_th = np.interp(th, t, cum)
        direct = float(np.abs(np.interp(th, t[ok], ak[ok].real) + 1j*np.interp(th, t[ok], ak[ok].imag)))
        sel = ok & (t > th) & (np.abs(ak) > 1e-5) & (np.abs(ak) < 1e-3)
        if direct > 1e-5:
            a_th, spread, how = direct, 0.0, "прямо"
        else:
            est = np.log(np.abs(ak[sel])) - (cum[sel] - I_th)
            a_th, spread, how = float(np.exp(np.median(est))), float(np.std(est)), "пересчёт"
        on = br.integ(c, 128)
        t_on = OUT["grid"][c]["on_t"]["vals"][2]
        a_on = float(np.interp(t_on, t[ok], np.abs(ak[ok])))
        est_delay = float(np.sqrt(2*np.log(a_on/a_th)/sp))
        # отклонение нейросетевого решения: расчёт с 1390 с, если он есть (N_SPC = 0,5 и 2,0 — от момента перехода на
        # окна ≤ 1 с), иначе тот же файл; величины численного решения (a_th, a_on) — по основному файлу
        t_num, et_num, lam_num = t, et, lam          # ряды численного решения (основной файл)
        p2 = br.DATA/"ramp_modal_all"/f"{c}_from1390.npz"
        if p2.exists():
            z = np.load(p2)
            t = z["tau"] + 2.0
            et, lam, YL, US = z["eig_t"], z["lam"], z["YL"], z["US"]
            yl = np.array([np.interp(t, et, YL[:, j].real) + 1j*np.interp(t, et, YL[:, j].imag)
                           for j in range(YL.shape[1])]).T
            us = np.array([np.interp(t, et, US[:, j]) for j in range(US.shape[1])]).T
            sig = np.interp(t, et, lam.real)
        have = np.isfinite(z["U_P"][:, 0])
        e = np.full(len(t), np.nan + 0j)
        e[have] = np.sum(np.conj(yl[have])*(z["U_P"][have] - z["U_int"][have]), 1)
        a_p = np.full(len(t), np.nan + 0j)
        a_p[have] = np.sum(np.conj(yl[have])*(z["U_P"][have] - us[have]), 1)
        f_ = np.full(len(t), np.nan + 0j)
        f_[have] = np.sum(np.conj(yl[have])*z["R"][have], 1)/float(z["K_TIME"])
        absint = lambda arr, x: float(np.abs(np.interp(x, t[have], arr[have].real) + 1j*np.interp(x, t[have], arr[have].imag))) \
            if t[have][0] <= x <= t[have][-1] else None
        t_cap = w[c]["t_cap"]
        t_start = max(t_cap, t[have][0])
        t_stop = ON_P[c] if ON_P[c] else t_on
        kk = have & (t >= t_start) & (t <= t_stop)
        g_short = float(np.polyfit(t[kk], np.log(np.abs(e[kk])), 1)[0]) if kk.sum() > 20 else None
        s_short = float(np.mean(sig[kk])) if kk.sum() else None
        k30 = have & (t >= t_stop - 30) & (t <= t_stop)
        g30 = float(np.polyfit(t[k30], np.log(np.abs(e[k30])), 1)[0]) if k30.sum() > 20 else None
        s30 = float(np.mean(sig[k30])) if k30.sum() else None
        kl = have & (t >= t_cap - 60) & (t < t_cap)
        g_long = float(np.polyfit(t[kl], np.log(np.abs(e[kl])), 1)[0]) if kl.sum() > 20 else None
        s_long = float(np.mean(sig[kl])) if kl.sum() else None
        kap = {}
        for name, kmask in (("long", kl), ("short", kk), ("last30", k30)):
            if kmask.sum() > 20:
                kv = complex(np.sum(f_[kmask]*np.conj(e[kmask]))/np.sum(np.abs(e[kmask])**2))
                kap[name] = [kv.real, kv.imag]
        res[c] = dict(t_th=th, sigma_slope=sp, P_th=P_th, a_th=a_th, a_th_spread=spread, a_th_how=how, a_on=a_on,
                      t_on=t_on, delay=t_on - th, delay_est=est_delay, ln_gain=float(np.log(a_on/a_th)),
                      t_cap=t_cap, data_from=float(t[have][0]), e_th=absint(e, th), a_theta_th=absint(a_p, th),
                      e_cap=absint(e, t_cap), t_on_pinn=ON_P[c], seg_short=[t_start, t_stop], grow_short=g_short,
                      sigma_short=s_short, grow_last30=g30, sigma_last30=s30, grow_long=g_long, sigma_long=s_long, kappa=kap,
                      e_series=dict(t=t[have][::10].round(2).tolist(), abs_e=np.abs(e[have][::10]).tolist(),
                                    abs_a_theta=np.abs(a_p[have][::10]).tolist()),
                      a_series=dict(t=t_num[ok][::10].round(2).tolist(), abs_a=np.abs(ak[ok][::10]).tolist()),
                      a_growth_fit=None,
                      sigma_series=dict(t=et_num.tolist(), sigma=lam_num.real.tolist(), omega=lam_num.imag.tolist()))
        r = res[c]
        fmt = lambda x, s=".1e": "—" if x is None else format(x, s)
        print(f"  {br.NAME[c]} | {th:.1f} | {sp:.2e} | {a_th:.1e} ({how}, {spread:.3f}) | {a_on:.1e} | {t_on - th:.1f} | "
              f"{est_delay:.1f} | {fmt(r['e_th'])}, {fmt(r['a_theta_th'])} | {fmt(r['e_cap'])} | "
              f"[{t_start:.0f}; {t_stop:.0f}]: {fmt(g_short, '+.3f')} / σ {fmt(s_short, '+.3f')}; "
              f"последние 30 с: {fmt(g30, '+.3f')} / σ {fmt(s30, '+.3f')}; до t_cap 60 с: {fmt(g_long, '+.3f')} / σ {fmt(s_long, '+.3f')}")
    OUT["onset"] = res


# ------------------------------------------------------------------------------------------- три расчёта N_SPC = 2,5
SEEDS = [("42", "results_v2_fresh"), ("1001", "results_v2_seed1001"), ("2002", "results_v2_seed2002")]


def _ext(t, y, a, b):
    k = (t >= a) & (t <= b)
    t, y = t[k], y[k]
    i = np.flatnonzero(np.sign(np.diff(y))[1:] != np.sign(np.diff(y))[:-1]) + 1
    out = []
    for j in i:
        kind = "max" if y[j] > y[j - 1] else "min"
        if out and out[-1][2] == kind:
            continue
        out.append((float(t[j]), float(y[j]), kind))
    return out


def seeds():
    c = "K20_N2p5"
    tn, mn, _, _ = br.integ(c, 128)
    t5, m5, _, _ = br.integ(c, 512)
    res = {}
    print("N_SPC = 2,5, три расчёта: база | t_on, N_TPC(t_on) | конец | окон, попыток, отклонено %, случайный старт % | ч |"
          " до 1415 с: среднее |δ| %, max |δ| % | экстремумы после 1415 с")
    for seed, sub in SEEDS:
        d = br.DATA/"pinn_ramp"/c/sub
        tr = np.load(d/"trace.npz")["trace"]
        tp, ii = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
        mp = tr[ii, 1]
        X = br.series_from(c, tp, mp, mp, c)
        on = br.describe(c, X)["onset"]
        dg = json.load(open(d/"diagnostics.json"))
        acc = [x for x in dg if x.get("accepted")]
        g = np.arange(20.0, 1415.0, 0.1)
        dd = 100*np.abs(np.interp(g, tp, mp)/np.interp(g, tn, mn) - 1)
        ex = _ext(tp, mp, 1415, tp[-1])
        res[seed] = dict(t_on=on["t"] if on else None, n_on=on["ntpc"] if on else None, t_end=float(tp[-1]),
                         windows=len(acc), attempts=len(dg), rejected=100*(len(dg) - len(acc))/len(dg),
                         random=100*sum(1 for x in acc if x.get("start") == "random")/len(acc),
                         hours=sum(float(x.get("seconds") or 0) for x in dg)/3600,
                         mean_abs=float(dd.mean()), max_abs=float(dd.max()), t_max=float(g[np.argmax(dd)]), extrema=ex,
                         t=tp.tolist()[::5], m=mp.tolist()[::5])
        r = res[seed]
        print(f"  {seed} | {r['t_on']}, {r['n_on']} | {r['t_end']:.1f} | {r['windows']}, {r['attempts']}, {r['rejected']:.1f}, "
              f"{r['random']:.1f} | {r['hours']:.1f} | {r['mean_abs']:.4f}, {r['max_abs']:.3f} ({r['t_max']:.0f} с) | "
              + "; ".join(f"{a:.2f} {1e3*b:.2f} {k}" for a, b, k in ex[:6]))
    exn = _ext(tn, mn, 1415, tn[-1])
    print("  численное: " + "; ".join(f"{a:.2f} {1e3*b:.2f} {k}" for a, b, k in exn[:6]))
    res["numerical"] = dict(extrema=exn)
    OUT["seeds"] = res


# ------------------------------------------------------------------------------------------- постоянная мощность: нейросетевое решение
def _pinn_modal(path, us, yl):
    s = np.load(path)
    t, ix = np.unique(np.round(s["t"], 9), return_index=True)
    return t, (np.c_[s["h"][ix], s["G"][ix].mean(1)] - us[None, :]) @ yl.conj()


def fixed_pinn():
    res = []
    print("Постоянная мощность, нейросетевое решение: опыт | интервал | σ, P (собств.) | σ̂, P̂ численное | σ̂, P̂ нейросетевое | "
          "конец расчёта, с")
    runs = [("K20_N2p0", "1500", DATA_P/"pinn_fixed"/"1500", 5e-3, "окна до 1 с", (2.0, 7.0)),
            ("K20_N2p0", "1760", DATA_P/"pinn_fixed"/"1760", 5e-3, "окна до 1 с", (2.0, 12.0)),
            ("K20_N1p5", "960", DATA_P/"pinn_fixed_960"/"p0.005", 5e-3, "окна до 1 с", (2.0, 10.0)),
            ("K20_N1p5", "960", DATA_P/"pinn_fixed_960"/"p0.005", 5e-3, "окна до 1 с", (50.0, 60.0)),
            ("K20_N1p5", "960", DATA_P/"pinn_fixed_960"/"p5e-5", 5e-5, "окна до 1 с", (5.0, 25.0)),
            ("K20_N1p5", "960", DATA_P/"pinn_fixed_960"/"p5e-5_w0.5", 5e-5, "окна до 0,5 с", (5.0, 25.0)),
            ("K20_N1p5", "960", DATA_P/"pinn_fixed_960"/"p5e-5_w0.25", 5e-5, "окна до 0,25 с", (5.0, 25.0))]
    for case, tag, d, ap, wn, (a, b) in runs:
        z = np.load(br.DATA/"fixed"/f"FK_{case}_{tag}_n128.npz")
        I = json.load(open(br.DATA/"fixed"/f"FK_{case}_{tag}_n128.json"))
        us, yl = z["u_s"], z["yl_re"] + 1j*z["yl_im"]
        fn = br.modal_fit(z["tau"], z["a_re"] + 1j*z["a_im"], a, b)
        tp, ap_ = _pinn_modal(d/"state_trace.npz", us, yl)
        fp = br.modal_fit(tp, ap_, a, min(b, tp[-1]))
        row = dict(case=case, t=float(tag), ap=ap, windows=wn, interval=[a, b], sigma=I["sigma"], period=I["period"],
                   num_sig=fn[0], num_P=fn[2], pinn_sig=fp[0], pinn_P=fp[2], pinn_end=float(tp[-1]))
        res.append(row)
        print(f"  {case} {tag} a_p={ap:g} {wn} | {a:g}–{b:g} | {I['sigma']:+.4f}, {I['period']:.3f} | {fn[0]:+.4f}, {fn[2]:.3f} | "
              f"{fp[0]:+.4f}, {fp[2]:.3f} | {tp[-1]:.1f}")
    OUT["fixed_pinn"] = res


# ------------------------------------------------------------------------------------------- затраты
def costs():
    res = {}
    print("Затраты: режим | время оптимизации, ч | доля времени отклонённых попыток, % | интегрирование 128 КО, мин")
    for c in CASES:
        dg = json.load(open(br.DATA/"pinn_ramp"/c/SUB[c]/"diagnostics.json"))
        tot = sum(float(x.get("seconds") or 0) for x in dg)
        rej = sum(float(x.get("seconds") or 0) for x in dg if not x.get("accepted"))
        meta = json.load(open(br.DATA/"grid"/f"FK_{c}_n128_{br.TAG}.json"))
        res[c] = dict(hours=tot/3600, rejected_share=100*rej/tot, integ_min=meta["stats"]["wall_s"]/60)
        r = res[c]
        print(f"  {br.NAME[c]} | {r['hours']:.1f} | {r['rejected_share']:.1f} | {r['integ_min']:.1f}")
    OUT["costs"] = res


if __name__ == "__main__":
    mms()
    grid()
    fixed()
    tol()
    windows()
    onset()
    seeds()
    fixed_pinn()
    costs()
    json.dump(OUT, open(br.HERE/"ch3_v8.json", "w"), ensure_ascii=False, default=float)
