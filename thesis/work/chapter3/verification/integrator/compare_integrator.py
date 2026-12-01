"""PINN и ТЕМПА-СК против независимого интегратора той же полудискретной системы V5 (K_out = 20, Блазиус).

Рабочий скрипт (не текст ВКР). Только чтение; запись — в каталог этого скрипта (data/, tables/).

Разложение расхождения PINN с ТЕМПА-СК:
  PINN − ТЕМПА-СК = (PINN − интегратор)        погрешность обучения: та же дискретная система, 128 КО
                  + (интегратор − ТЕМПА-СК)    различие моделей и численных схем двух программ.
Интегратор: scipy Radau, rtol 1e-10, atol 1e-12, шаг не длиннее 0,05 с; правая часть — функции пакета
обучения (Lambda_dyn, pressure_terms, IAPWS-95/R12-08), см. independent_integrator_v5_20261004/v5_system.py;
трение и все члены импульса совпадают с кодом обучения до 1e-15 (results/momentum_terms_*.json).

Все критерии (первый максимум N_TPC, подтверждённое начало колебаний, амплитудный критерий, период,
инкремент) — функции verify_tempa.py без изменений; ряд интегратора обрабатывается как ряд PINN
(равномерная сетка 0,1 с, мощность — из книги ТЕМПА-СК, за концом книги удерживается).

Запуск:
    /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/integrator/compare_integrator.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tempa"))
import verify_tempa as vt  # noqa: E402

DATA = HERE / "data"
TABLES = HERE / "tables"
INTEG = Path("/Users/suchotin/pinn/Supercritical_stability_PINN/independent_integrator_v5_20261004/results")
TAG = "Radau_rtol1e-10_atol1e-12_ms0.05"
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5"]
GRID_CASES = ["K20_N1p5", "K20_N2p5"]
GRIDS = [61, 64, 128, 256, 512]
RNAME = {"K20_N0p5": "N0,5", "K20_N1p0": "N1,0", "K20_N1p5": "N1,5", "K20_N2p0": "N2,0", "K20_N2p5": "N2,5"}
PROBE_T = [500.0, 1000.0]


def load_integrator(case, n, T):
    f = INTEG / f"{case}_n{n}_{TAG}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    t = z["grid_tau"] + 2.0
    S = vt.Series(f"{case}/интегратор n{n}", t, z["grid_mdot_in"], z["grid_mdot_out"], T.t_power, T.power,
                  float(t[-1]), T.h_in)
    S.meta = meta
    return S


def describe(X, period_ref, ramp_logic=True):
    """Та же обработка ряда, что в verify_tempa.analyse() для PINN."""
    d = {}
    raw = X.onset_first_max()
    conf, _ = X.onset_confirmed()
    d.update(t_end=X.t_end, onset_raw=raw, onset=conf, n_formal_maxima=int(len(X.maxima())),
             ntpc_end=X.ntpc_at(X.t_end), t_ramp_end=X.t_ramp_end)
    if ramp_logic:
        if conf and conf["t"] <= X.t_ramp_end + 1e-6 and not vt._is_ramp_kink(conf, X):
            d["onset_ramp"] = conf
        else:
            d["onset_ramp"] = None
            d["ramp_bound"] = dict(t=min(X.t_ramp_end, X.t_end), ntpc=X.ntpc_at(min(X.t_ramp_end, X.t_end)))
    period = conf["step"] if conf else (period_ref or vt.T_FALLBACK_K02)
    d["period_for_amplitude"] = period
    amp_on, amp = X.onset_amplitude(period, vt.F_LIST)
    d["onset_amp"] = {f"{f:g}": v for f, v in amp_on.items()}
    t_cut = conf["t"] if conf else X.t_end
    sel = amp["t"] <= t_cut
    d["a_max_before_onset"] = float(amp["a"][sel].max()) if sel.any() else 0.0
    if conf:
        d["amplitude_at_onset"] = float(np.interp(conf["t"], amp["t"], amp["a"])) if len(amp["t"]) else None
        d["period"] = vt.period_near_onset(X, conf, amp)
        d["increment"] = vt.increment(amp, conf["t"], period, X.t_end)
        om = amp_on[vt.F_MAIN]
        if om["reached"]:
            d["increment_at_main"] = vt.increment(amp, om["t"] - 3 * period, period, X.t_end)
    d["amp_series"] = dict(t=amp["t"].tolist(), a=amp["a"].tolist())
    return d


def compare_flows(A, B, t0, t1, dt=0.1):
    """Отклонение A от B на [t0; t1], равномерная сетка dt: относительное, %, и абсолютное, г/с."""
    g = np.round(np.arange(t0, t1 + 1e-9, dt), 10)
    out = dict(t_from=float(g[0]), t_to=float(g[-1]), n=int(len(g)))
    for side, col in [("inlet", "m_in"), ("outlet", "m_out")]:
        a = np.interp(g, A.t, getattr(A, col))
        b = np.interp(g, B.t, getattr(B, col))
        out[side] = dict(rel_pct=vt.time_stats(g, 100 * (a / b - 1)), abs_g_s=vt.time_stats(g, 1e3 * (a - b)),
                         at_end_rel_pct=float(100 * (a[-1] / b[-1] - 1)),
                         probes_rel_pct={f"{tp:g}": float(100 * (np.interp(tp, A.t, getattr(A, col))
                                                               / np.interp(tp, B.t, getattr(B, col)) - 1))
                                         for tp in PROBE_T if t0 <= tp <= t1})
    return out


def onset_t(d):
    return d["onset"]["t"] if d.get("onset") else None


def scalar_set(X, d):
    """Скалярные величины ряда для сходимости по сетке."""
    out = dict(t_stop=X.t_end, status=X.meta["status"])
    for tp in PROBE_T:
        if tp <= X.t_end:
            out[f"m_in_{tp:g}"] = float(np.interp(tp, X.t, X.m_in))
    g = np.round(np.arange(20.0, 1000.0 + 1e-9, 0.1), 10)
    out["m_in_mean_20_1000"] = float(np.mean(np.interp(g, X.t, X.m_in)))
    if d.get("onset_raw"):
        out["first_max_t"] = d["onset_raw"]["t"]
        out["first_max_ntpc"] = d["onset_raw"]["ntpc"]
    if d.get("onset"):
        out["onset_t"] = d["onset"]["t"]
        out["onset_ntpc"] = d["onset"]["ntpc"]
        out["period_mean3"] = d["period"]["mean3"]
        if "alpha" in d["increment"]:
            out["alpha"] = d["increment"]["alpha"]
    a1 = d["onset_amp"]["0.01"]
    if a1["reached"]:
        out["amp1_t"] = a1["t"]
        out["amp1_ntpc"] = a1["ntpc"]
    return out


def observed_order(f1, f2, f3, r=2.0):
    """f1 — грубая, f3 — подробная сетка, отношение шагов r. p, экстраполяция Ричардсона, ошибка f3."""
    e12, e23 = f1 - f2, f2 - f3
    if e23 == 0 or e12 == 0 or np.sign(e12) != np.sign(e23):
        return dict(p=None, monotone=False, d12=e12, d23=e23)
    p = float(np.log(abs(e12 / e23)) / np.log(r))
    fext = f3 - e23 / (r ** p - 1)       # f_h = f* + C h^p  =>  f* = f3 - (f2 - f3)/(r^p - 1)
    return dict(p=p, monotone=True, d12=e12, d23=e23, f_ext=float(fext),
                err_fine=float(f3 - fext), err_mid=float(f2 - fext))


def main():
    DATA.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    S = vt.load_series()
    res = dict(settings=dict(integrator=str(INTEG), tag=TAG, probes=PROBE_T), cases={}, grids={})
    for case in CASES:
        T, P = S[(case, "tempa")], S[(case, "blasius")]
        I = load_integrator(case, 128, T)
        dT = describe(T, None, ramp_logic=False)
        T_ref = dT["onset"]["step"] if dT["onset"] else None
        dI = describe(I, T_ref)
        dP = describe(P, T_ref)
        R = dict(tempa=dT, integrator=dI, pinn=dP,
                 integrator_meta={k: I.meta[k] for k in ("status", "t_stop_tempa_axis", "stats", "checks",
                                                         "physics_id", "loader")},
                 pinn_t_reliable=P.t_end, pinn_t_accepted=P.t_accepted)
        # общий участок PINN — интегратор и участок до начала колебаний
        t_common = min(P.t_end, I.t_end)
        ons = [x for x in (onset_t(dP), onset_t(dI)) if x is not None]
        t_pre = min([t_common] + ons)
        R["pinn_vs_int"] = dict(common=compare_flows(P, I, 2.0, t_common),
                                pre_onset=compare_flows(P, I, 2.0, t_pre))
        # интегратор против ТЕМПА-СК: те же моменты выдачи ТЕМПА-СК, что в таблицах PINN
        ons = [x for x in (onset_t(dT), onset_t(dI)) if x is not None]
        t_pre_T = min([T.t_end, I.t_end] + ons)
        R["int_vs_tempa"] = dict(pre_onset=vt.mean_flow(T, I, 2.0, t_pre_T))
        # PINN против ТЕМПА-СК на том же участке (для разложения)
        t_pre_3 = min(t_pre_T, P.t_end, *([onset_t(dP)] if onset_t(dP) else []))
        R["decomposition"] = dict(t_to=t_pre_3,
                                  pinn_vs_tempa=vt.mean_flow(T, P, 2.0, t_pre_3)["inlet"]["rel_pct"],
                                  int_vs_tempa=vt.mean_flow(T, I, 2.0, t_pre_3)["inlet"]["rel_pct"],
                                  pinn_vs_int=compare_flows(P, I, 2.0, t_pre_3)["inlet"]["rel_pct"])
        res["cases"][case] = R
    # сходимость по сетке
    for case in GRID_CASES:
        T = S[(case, "tempa")]
        dT = describe(T, None, ramp_logic=False)
        T_ref = dT["onset"]["step"] if dT["onset"] else None
        G = {}
        series = {}
        for n in GRIDS:
            X = load_integrator(case, n, T)
            if X is None:
                continue
            d = describe(X, T_ref)
            series[n] = X
            G[n] = dict(scalars=scalar_set(X, d), describe=d,
                        stats={k: X.meta["stats"][k] for k in ("steps", "nfev", "njev", "nlu", "wall_s")})
        finest = max(series)
        for n, X in series.items():
            # только до начала колебаний: после него малый сдвиг фазы даёт сотни процентов
            ons = [onset_t(G[m]["describe"]) for m in (n, finest)]
            t1 = min([X.t_end, series[finest].t_end] + [x for x in ons if x is not None])
            G[n]["vs_finest"] = compare_flows(X, series[finest], 2.0, t1)
            G[n]["vs_finest"]["finest"] = finest
            if 61 in series and n == 64:
                G[n]["vs_61"] = compare_flows(series[61], X, 2.0, min(X.t_end, series[61].t_end))
        orders = {}
        for trip in [(64, 128, 256), (128, 256, 512)]:
            if not all(n in G for n in trip):
                continue
            keys = set.intersection(*(set(G[n]["scalars"]) for n in trip)) - {"status"}
            orders[f"{trip[0]}-{trip[1]}-{trip[2]}"] = {
                k: observed_order(*(G[n]["scalars"][k] for n in trip)) for k in sorted(keys)}
        res["grids"][case] = dict(runs=G, orders=orders)
    (DATA / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=vt._json) + "\n")
    write_tables(res)
    return res


# ============================================================================ таблицы
def f(x, nd=3, sign=False):
    if x is None:
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def onset_cell(d, key="onset"):
    o = d.get(key)
    if o:
        return f"{f(o['t'], 1)}; {f(o['ntpc'])}"
    return f"нет до {f(d['t_end'], 1)}: > {f(d['ntpc_end'])}"


def amp_cell(d, frac="0.01"):
    a = d["onset_amp"][frac]
    if a["reached"]:
        return f"{f(a['t'], 1)}; {f(a['ntpc'])}"
    return f"> {f(a['t_bound'], 1)}; > {f(a['ntpc_bound'])}"


def per_cell(d):
    if d.get("onset") and d["period"]["mean3"]:
        return f"{f(d['period']['mean3'], 2)} (n = {d['period']['n']})"
    return "—"


def inc_cell(d):
    if d.get("onset") and "alpha" in d["increment"]:
        return f(d["increment"]["alpha"], 3)
    return "—"


def write_tables(res):
    L = []
    L.append("# PINN, интегратор той же дискретной системы и ТЕМПА-СК (K_out = 20, Блазиус, 128 КО)\n")
    L.append("Рабочая таблица, не текст ВКР. Время — ось ТЕМПА-СК, t = τ + 2 с.\n")
    L.append("## 1. Где кончается каждый расчёт\n")
    L.append("| Режим | Интегратор: остановка, с (причина) | PINN: надёжная часть (L ≤ 1·10⁻⁷) до, с | ТЕМПА-СК: конец записи, с |")
    L.append("|---|---|---|---|")
    for case, R in res["cases"].items():
        L.append(f"| {RNAME[case]} | {f(R['integrator']['t_end'], 2)} ({R['integrator_meta']['status']}) | "
                 f"{f(R['pinn_t_reliable'], 2)} | {f(R['tempa']['t_end'], 1)} |")
    L.append("\n## 2. Разложение отклонения среднего расхода на входе до начала колебаний, %\n")
    L.append("δ = среднее по времени относительного отклонения; в скобках — СКО; [наибольший модуль].\n")
    L.append("| Режим | Участок, с | PINN − ТЕМПА-СК | интегратор − ТЕМПА-СК (модель) | PINN − интегратор (обучение) |")
    L.append("|---|---|---|---|---|")
    for case, R in res["cases"].items():
        D = R["decomposition"]

        def c(s):
            return f"{f(s['mean'], 2, True)} ({f(s['std'], 2)}) [{f(s['maxabs'], 2, True)}]"
        L.append(f"| {RNAME[case]} | 2–{f(D['t_to'], 1)} | {c(D['pinn_vs_tempa'])} | {c(D['int_vs_tempa'])} | "
                 f"{c(D['pinn_vs_int'])} |")
    L.append("\n## 3. PINN против интегратора на всём общем участке (вход), %\n")
    L.append("| Режим | Общий участок, с | δ: среднее; СКО; макс. |δ| (t, с) | Δ: макс. |Δ|, г/с | δ при 500 / 1000 с | δ в конце участка |")
    L.append("|---|---|---|---|---|---|")
    for case, R in res["cases"].items():
        C = R["pinn_vs_int"]["common"]["inlet"]
        s = C["rel_pct"]
        pr = " / ".join(f(C["probes_rel_pct"].get(k), 3, True) for k in ("500", "1000"))
        L.append(f"| {RNAME[case]} | 2–{f(R['pinn_vs_int']['common']['t_to'], 1)} | {f(s['mean'], 3, True)}; "
                 f"{f(s['std'], 3)}; {f(s['maxabs'], 3, True)} ({f(s['t_maxabs'], 1)}) | "
                 f"{f(C['abs_g_s']['maxabs'], 3, True)} | {pr} | {f(C['at_end_rel_pct'], 3, True)} |")
    L.append("\n## 4. Начало колебаний и параметры колебаний\n")
    L.append("Первый максимум — критерий ТЕМПА-СК в исходном виде; подтверждённое — первый максимум регулярной серии "
             "с ростом амплитуды (verify_tempa.onset_confirmed); амплитудный — a = 1 % среднего уровня.\n")
    L.append("| Режим | Расчёт | Первый максимум N_TPC: t, с; N_TPC | Подтверждённое начало: t, с; N_TPC* | Амплитуда 1 %: t, с; N_TPC | Период (среднее трёх), с | α, 1/с |")
    L.append("|---|---|---|---|---|---|---|")
    for case, R in res["cases"].items():
        for who, name in [("tempa", "ТЕМПА-СК"), ("integrator", "интегратор"), ("pinn", "PINN-Б")]:
            d = R[who]
            fm = d["onset_raw"]
            fm_s = f"{f(fm['t'], 1)}; {f(fm['ntpc'])}" if fm else "—"
            L.append(f"| {RNAME[case]} | {name} | {fm_s} | {onset_cell(d)} | {amp_cell(d)} | {per_cell(d)} | {inc_cell(d)} |")
    L.append("\n## 5. Сходимость интегратора по сетке\n")
    for case, Gc in res["grids"].items():
        L.append(f"### {RNAME[case]}\n")
        L.append("| КО | Остановка, с | ṁ(500 с), кг/с | ṁ(1000 с), кг/с | ⟨ṁ⟩ 20–1000 с, кг/с | Первый максимум: t; N_TPC | Начало: t; N_TPC* | Амплитуда 1 %: t; N_TPC | Период, с | α, 1/с | δ к самой подробной до начала колебаний: среднее; макс. |δ|, % | Шагов; время, с |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n, G in sorted(Gc["runs"].items(), key=lambda kv: int(kv[0])):
            s, d = G["scalars"], G["describe"]
            fm = d["onset_raw"]
            fm_s = f"{f(fm['t'], 1)}; {f(fm['ntpc'])}" if fm else "—"
            v = G["vs_finest"]["inlet"]["rel_pct"]
            v_to = G["vs_finest"]["t_to"]
            L.append(f"| {n} | {f(s['t_stop'], 2)} | {f(s.get('m_in_500'), 6)} | {f(s.get('m_in_1000'), 6)} | "
                     f"{f(s['m_in_mean_20_1000'], 6)} | {fm_s} | {onset_cell(d)} | {amp_cell(d)} | {per_cell(d)} | "
                     f"{inc_cell(d)} | {f(v['mean'], 4, True)}; {f(v['maxabs'], 4, True)} (к {G['vs_finest']['finest']}, 2–{f(v_to, 0)} с) | "
                     f"{G['stats']['steps']}; {f(G['stats']['wall_s'], 0)} |")
        for trip, od in Gc["orders"].items():
            L.append(f"\nНаблюдаемый порядок по тройке {trip}:\n")
            L.append("| Величина | p | Экстраполяция Ричардсона | Ошибка средней сетки | Ошибка подробной сетки |")
            L.append("|---|---|---|---|---|")
            for k, o in od.items():
                if o["p"] is None:
                    L.append(f"| {k} | немонотонно (Δ₁₂ = {o['d12']:.3g}, Δ₂₃ = {o['d23']:.3g}) | — | — | — |")
                else:
                    L.append(f"| {k} | {f(o['p'], 2)} | {o['f_ext']:.6g} | {o['err_mid']:.3g} | {o['err_fine']:.3g} |")
        L.append("")
    (TABLES / "integrator_summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
    print((TABLES / "integrator_summary.md").read_text())
