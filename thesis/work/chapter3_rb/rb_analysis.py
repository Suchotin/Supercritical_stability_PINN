"""Числа для документа «Глава 3 по РБ-166-20» (07.10.2026; рабочий сценарий, не текст ВКР).

Только простые характеристики решений, без разложения по модам:
  1. численное решение на сетках из 128, 256 и 512 объёмов — GCI и стандартная неопределённость u_num
     (РБ-166-20, прил. 4, (8)–(12)) для среднего расхода на участке 20–1000 с, момента возникновения колебаний
     t_on (первый максимум N_TPC), значения N_TPC(t_on) и периода колебаний P (среднее трёх первых интервалов
     между максимумами N_TPC после t_on);
  2. численное решение относительно выполненных ранее расчётов по программе ТЕМПА-СК — отклонения тех же
     величин по режимам и их обобщение по (16)–(21);
  3. нейросетевое решение (прогон V5, 08–10.10.2026) относительно численного (опорное значение) — расход до
     колебаний, t_on, N_TPC(t_on), период; обобщение по (16)–(21);
  4. постоянная мощность (15 стационарных режимов, импульс мощности 0,5 %, и малый импульс 5·10⁻⁵ при мощности
     момента 960 с): период и коэффициент затухания за период по полуволнам расхода — численное решение на 64, 128,
     256 объёмах (GCI) и нейросетевое (тот же способ обучения V5, расчёты ch3_fixed_power_v5_20261010 на cvh100).
Данные — копии расчётов в ../chapter3/verification/report_fk/data и data_v5 (не версионируются): data_v5/v5_inlet.npz
— расход на входе из итоговых траекторий V5 (вся история от начала расчёта; τ = t − 2 с), data_v5/fixed/<состояние>/
state_trace.npz — расчёты при постоянной мощности.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B rb_analysis.py  ->  rb_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RF = HERE.parent/"chapter3/verification/report_fk"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RF))
sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402
import verify_tempa as vt  # noqa: E402
import rb_lib as rb  # noqa: E402

CASES = br.CASES
OUT: dict = {}


def jdump(o):
    if isinstance(o, dict):
        return {str(k): jdump(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jdump(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ------------------------------------------------------------------ 1. численное решение: сетки
def numerical_grids():
    res = {}
    for c in CASES:
        rows = br.grid_runs(c)
        r = {n: {k: rows[n][k] for k in ("mean", "on_t", "on_n", "period", "stop", "status")} for n in rows}
        g, g61, g256, g512 = {}, {}, {}, {}
        for key in ("mean", "on_t", "on_n", "period"):
            v = [r.get(n, {}).get(key) for n in (512, 256, 128)]
            w = [r.get(n, {}).get(key) for n in (256, 128, 61)]
            if any(x is None for x in v + w):
                g[key] = g61[key] = g256[key] = g512[key] = None
                continue
            g[key] = rb.gci(*v, target="coarse")
            g256[key] = rb.gci(*v, target="mid")
            g512[key] = rb.gci(*v, target="fine")
            # сетка 61 объём (как в расчётах по программе ТЕМПА-СК): тройка 256–128–61, r32 = 128/61
            g61[key] = rb.gci(*w, target="coarse", r21=2.0, r32=128/61)
        res[c] = dict(values=r, gci=g, gci61=g61, gci256=g256, gci512=g512)
        gm = g["mean"]
        print(f"{br.NAME[c]}: ⟨ṁ⟩ p={gm['p_obs']:.2f} u={gm['u_rel']*100:.4f} % | " + " | ".join(
            f"{k}: " + (f"{g[k]['S']:.4g} p_obs={g[k]['p_obs'] if g[k]['p_obs'] is None else round(g[k]['p_obs'], 2)} "
                        f"{'монот.' if g[k]['monotone'] else 'осцил.'} u={g[k]['u_num']:.3g}" if g[k] else "—")
            for k in ("on_t", "on_n", "period")))
    OUT["grids"] = res
    return res


# ------------------------------------------------------------------ 2. ТЕМПА-СК
def tempa(grids, n=61):
    """Численное решение на сетке из n объёмов относительно выполненных ранее расчётов по программе ТЕМПА-СК
    (n = 61, как в этих расчётах). Неопределённость численного решения — GCI для сетки из 61 объёма."""
    res = {}
    for c in CASES:
        T = br.S[(c, "tempa")]
        tc = br.tempa_char(c)
        t1, m1, _, _ = br.integ(c, n)
        vals = grids[c]["values"][n]
        on_n = vals["on_t"]
        on_t = tc.get("on_t")
        t_end = min(x for x in (on_n, on_t, float(T.t[-1]), float(t1[-1])) if x)
        k = (T.t >= 20) & (T.t <= t_end)
        tt = T.t[k]
        dT = 100*(np.interp(tt, t1, m1)/T.m_in[k] - 1)
        st = vt.time_stats(tt, dT)
        mean_ratio = 100*(np.trapezoid(np.interp(tt, t1, m1), tt)/np.trapezoid(T.m_in[k], tt) - 1)
        rms = float(np.sqrt(st["std"]**2 + st["mean"]**2))
        absmean = float(np.trapezoid(np.abs(dT), tt)/(tt[-1] - tt[0]))
        res[c] = dict(n=n, t_end=float(t_end), mean_dev=float(mean_ratio), time_mean=st["mean"], rms=rms,
                      absmean=absmean, min=float(dT.min()), max=float(dT.max()), tempa=tc,
                      num=dict(on_t=vals["on_t"], on_n=vals["on_n"], period=vals["period"]))
        print(f"ТЕМПА-СК ({n} об.) {br.NAME[c]}: 20–{t_end:.0f} с, разность средних {mean_ratio:+.2f} %, ср.кв. {rms:.2f} % | "
              f"t_on Ч {res[c]['num']['on_t']} Т {tc.get('on_t')} | N_TPC Ч {res[c]['num']['on_n']} Т {tc.get('on_n')} | "
              f"P Ч {res[c]['num']['period']} Т {tc.get('period')}")
    OUT["tempa" if n == 61 else f"tempa{n}"] = res
    return res


# ------------------------------------------------------------------ 3. нейросетевое решение на увеличении мощности
V5 = HERE/"data_v5"


def k_flow(c):
    """Масштаб расхода ρ_pc·w0·A режима (тот же пакет констант, что у численного решения)."""
    return float(np.load(RF/"data/verify"/f"states_{c}.npz")["K_FLOW"])


def pinn_series(c):
    """Расход на входе нейросетевого решения V5, кг/с."""
    z = np.load(V5/"v5_inlet.npz")
    tau, ix = np.unique(np.round(z[f"{c}__tau"], 9), return_index=True)
    return tau + 2.0, z[f"{c}__Gin"][ix]*k_flow(c)


def pinn_ramp(grids):
    """Момент возникновения колебаний, N_TPC в этот момент и период — та же функция, что для численного решения
    (build_report.describe на сетке 0,01 с, как в grid_runs: первый максимум N_TPC, период — среднее трёх первых
    интервалов между максимумами N_TPC). Расход сравнивается от 20 с до более раннего из моментов возникновения
    колебаний в двух решениях или до конца нейросетевого решения."""
    meta = json.load(open(V5/"v5_inlet_meta.json"))
    res = {}
    for c in CASES:
        t, m = pinn_series(c)
        dsc = br.describe(c, br.series_from(c, t, m, m, f"{c} pinn"))
        on = dsc["onset_raw"] if dsc["onset"] else None
        per = (dsc.get("period") or {}).get("mean3")
        conf = dict(t=on["t"], ntpc=on["ntpc"]) if on else None
        t1, m1, _, _ = br.integ(c, 128)
        on_num = grids[c]["values"][128]["on_t"]
        on_p = conf["t"] if conf else None
        T_end = min(x for x in (on_p, on_num, float(t[-1]), float(t1[-1])) if x)
        k = (t >= 20) & (t <= T_end)
        d = 100*(m[k]/np.interp(t[k], t1, m1) - 1)
        # стандартная неопределённость численного решения в каждый момент: GCI по паре 128–256 с p = 1
        t2, m2, _, _ = br.integ(c, 256)
        n1 = np.interp(t[k], t1, m1)
        u_t = 100*rb.FS*2*np.abs(n1 - np.interp(t[k], t2, m2))/n1/rb.K_COV
        res[c] = dict(on_t=on_p, on_n=conf["ntpc"] if conf else None, period=per, t_end_traj=float(t[-1]),
                      status=meta[c]["status"], T_end=float(T_end), mean=float(d.mean()),
                      rms=float(np.sqrt((d**2).mean())), maxabs=float(np.abs(d).max()),
                      t_maxabs=float(t[k][np.argmax(np.abs(d))]), absmean=float(np.abs(d).mean()),
                      share_band=float(np.mean(np.abs(d) <= u_t)), u_t_max=float(u_t.max()),
                      num=dict(on_t=on_num, on_n=grids[c]["values"][128]["on_n"],
                               period=grids[c]["values"][128]["period"]))
        print(f"PINN {br.NAME[c]}: до {t[-1]:.1f} с ({meta[c]['status']}) | 20–{T_end:.0f} с δ ср. {res[c]['mean']:+.5f} "
              f"ср.кв. {res[c]['rms']:.5f} |δ| {res[c]['absmean']:.5f} max {res[c]['maxabs']:.4f} % при "
              f"{res[c]['t_maxabs']:.0f} с, в полосе {100*res[c]['share_band']:.0f} % | t_on {on_p} N_TPC "
              f"{res[c]['on_n']} P {per} | Ч: {on_num} {res[c]['num']['on_n']} {res[c]['num']['period']}")
    OUT["pinn_ramp"] = res
    return res


# ------------------------------------------------------------------ 4. постоянная мощность
STATES = [("K20_N0p5", "1869"), ("K20_N0p5", "2410"), ("K20_N1p0", "1084"), ("K20_N1p0", "1581"),
          ("K20_N1p5", "708"), ("K20_N1p5", "1113"), ("K20_N2p0", "1500"), ("K20_N2p0", "1760"),
          ("K20_N2p5", "1364"), ("K20_N2p5", "1427"), ("K10_N1p5", "476"), ("K10_N1p5", "1019"),
          ("K05_N1p5", "648"), ("K05_N1p5", "1345"), ("K02_N1p5", "3259")]
FLOOR = 1e-4      # экстремумы с отклонением меньше 0,01 % расхода не учитываются


def fixed_power():
    """Период и коэффициент затухания за период по полуволнам расхода (rb.decay_by_halfwaves) на интервале от 2 с
    (после импульса) до 12 с у нарастающих и до 20 с у затухающих колебаний; нейросетевое решение рассчитано до 20 с,
    оба решения сравниваются на одном интервале (если нейросетевое решение окончено раньше — на общем).
    Для проверки самого способа оценки — значения по собственным числам стационарного режима (meta: sigma, period)."""
    res = {}
    for c, tag in STATES:
        row = {}
        meta = {}
        tr = {}
        for n in (64, 128, 256):
            f = np.load(RF/"data/fixed"/f"FK_{c}_{tag}_n{n}.npz", allow_pickle=True)
            meta[n] = json.loads(str(f["meta"]))
            tr[n] = (f["tau"], f["mdot_in"]/meta[n]["steady_mdot"] - 1)
        m = meta[128]
        grow = m["sigma"] > 0
        t1 = 12.0 if grow else 20.0
        for n in (64, 128, 256):
            row[n] = rb.decay_by_halfwaves(*tr[n], 2.0, t1, FLOOR)
        z = np.load(V5/"fixed"/f"{c}_{tag}"/"state_trace.npz")
        tp, ix = np.unique(np.round(z["t"], 9), return_index=True)
        row["status"] = json.load(open(V5/"fixed"/f"{c}_{tag}"/"state.json"))["status"]
        yp = z["Gin"][ix]*m["K_FLOW"]/m["steady_mdot"] - 1
        tc = min(t1, float(tp[-1]))
        row["pinn"] = rb.decay_by_halfwaves(tp, yp, 2.0, tc, FLOOR)
        row["num_same"] = rb.decay_by_halfwaves(*tr[128], 2.0, tc, FLOOR)
        # интегральная относительная мера отклонения временной зависимости (как в методике ИБРАЭ РАН):
        # ε = ∫|δ_θ − δ| dt / ∫|δ| dt на интервале от 1 с до конца общего интервала
        g = np.arange(1.0, tc + 1e-9, 0.01)
        yn = np.interp(g, *tr[128])
        ypp = np.interp(g, tp, yp)
        row["nrmse"] = float(np.sqrt(np.mean((ypp - yn)**2))/np.sqrt(np.mean(yn**2)))
        row["eps_int"] = float(np.trapezoid(np.abs(ypp - yn), g)/np.trapezoid(np.abs(yn), g))
        row["t_cmp"] = tc
        # то же на всём рассчитанном интервале нейросетевого решения (до 20 с), в том числе при нарастании
        tf = min(20.0, float(tp[-1]))
        gf = np.arange(1.0, tf + 1e-9, 0.01)
        ynf, ypf = np.interp(gf, *tr[128]), np.interp(gf, tp, yp)
        row.update(t_pinn_end=float(tp[-1]), t_full=tf, amp_full=float(np.abs(ynf).max()),
                   eps_int_full=float(np.trapezoid(np.abs(ypf - ynf), gf)/np.trapezoid(np.abs(ynf), gf)))
        row["eig"] = dict(sigma=m["sigma"], P=m["period"], DR=float(np.exp(m["sigma"]*m["period"])))
        gg = {}
        for key in ("P", "DR"):
            ok = all(row[n].get("ok") for n in (64, 128, 256))
            gg[key] = rb.gci(row[256][key], row[128][key], row[64][key], target="mid") if ok else None
        row["gci"] = gg
        row["grow"] = bool(grow)
        row["N_TPC"] = m["ntpc"]
        row["dm_max"] = float(np.abs(tr[128][1][(tr[128][0] >= 0) & (tr[128][0] <= tc)]).max())
        res[f"{c}_{tag}"] = row
        a, b, e = row["num_same"], row["pinn"], row["eig"]
        fmt = lambda r: (f"P={r['P']:.3f} DR={r['DR']:.3f} n={r['n_half']}{'' if r['ok'] else ' (не опр.)'}"
                         if "P" in r else f"n={r['n_half']} (не опр.)")
        print(f"{c} {tag} {'рост' if grow else 'зат.'}: собств. P={e['P']:.3f} DR={e['DR']:.3f} | Ч128 2–{t1:.0f}: {fmt(row[128])} | "
              f"общий 2–{tc:.1f}: Ч {fmt(a)}; Н {fmt(b)} | НСКО {row['nrmse']:.3f} | u_num P "
              f"{gg['P']['u_num'] if gg['P'] else None} DR {gg['DR']['u_num'] if gg['DR'] else None}")
    OUT["fixed"] = res
    # малый импульс 5·10⁻⁵ при мощности момента 960 с (K_out = 20, N_SPC = 1,5): численное решение рассчитано с
    # импульсом 5·10⁻³ и уменьшено в 100 раз (отклик линеен: при 5·10⁻³ отклонение расхода не больше 1,2 %)
    f = np.load(RF/"data/fixed"/"FK_K20_N1p5_960_n128.npz", allow_pickle=True)
    m = json.loads(str(f["meta"]))
    tn, yn = f["tau"], 1e-2*(f["mdot_in"]/m["steady_mdot"] - 1)
    z = np.load(V5/"fixed"/"K20_N1p5_960_small"/"state_trace.npz")
    tp, ix = np.unique(np.round(z["t"], 9), return_index=True)
    yp = z["Gin"][ix]*m["K_FLOW"]/m["steady_mdot"] - 1
    tc = min(60.0, float(tp[-1]), float(tn[-1]))
    g = np.arange(1.0, tc + 1e-9, 0.01)
    a_, b_ = np.interp(g, tp, yp), np.interp(g, tn, yn)
    small = dict(t_cmp=tc, num=rb.decay_by_halfwaves(tn, yn, 2.0, tc, 1e-6), pinn=rb.decay_by_halfwaves(tp, yp, 2.0, tc, 1e-6),
                 eps_int=float(np.trapezoid(np.abs(a_ - b_), g)/np.trapezoid(np.abs(b_), g)),
                 amp_num=[float(np.abs(b_[(g >= x - 1) & (g <= x)]).max()) for x in (5, 20, 40, 60) if x <= tc],
                 amp_pinn=[float(np.abs(a_[(g >= x - 1) & (g <= x)]).max()) for x in (5, 20, 40, 60) if x <= tc],
                 eig=dict(sigma=m["sigma"], P=m["period"], DR=float(np.exp(m["sigma"]*m["period"]))))
    print(f"малый импульс 960 с: Ч P={small['num']['P']:.3f} DR={small['num']['DR']:.3f}; Н P={small['pinn']['P']:.3f} "
          f"DR={small['pinn']['DR']:.3f}; ε_инт {small['eps_int']:.4f}; |δ_ст| Ч {small['amp_num']} Н {small['amp_pinn']}")
    OUT["fixed_small"] = small
    return res


def main():
    grids = numerical_grids()
    tempa(grids, 61)
    tempa(grids, 128)
    pinn_ramp(grids)
    fixed_power()
    (HERE/"rb_results.json").write_text(json.dumps(jdump(OUT), ensure_ascii=False, indent=1, default=float))
    print("ok")


if __name__ == "__main__":
    main()
