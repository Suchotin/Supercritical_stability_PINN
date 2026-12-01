"""Сравнение элементов оконной схемы с альтернативами при прочих равных условиях: числа для п. 3.4 главы 3
(07.10.2026; внутренний сценарий). Режим K_out = 20, N_SPC = 2,0; расчёты cvh100 K20_N2p0/ablation/<вариант>_<опыт>
(launch_ablation.sh, ablation_variants.py), копии — data/ablation/.

Постоянная мощность (f1500 — затухание, f1760 — нарастание): λ̂ по амплитуде моды ŵᴴ(U − U(0)) (U(0) — начальное
состояние своего решения) способом eq:ch3-lsq на интервале, где колебания расхода численного решения не меньше 0,1 %
(как stationary_analysis.py); метрика C_SG отклонений расхода от своего начального значения относительно численного
решения на [1 с, конец]. Увеличение мощности (r100, 2–100 с): среднее |δ| относительно численного решения на 128 и
512 объёмах — из ablation.json (ablation_analysis.py). Результат: ablation_tables.json и строки таблицы.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import osc_lib as ol  # noqa: E402

D = HERE/"data"
AB = json.load(open(HERE/"ablation.json"))
VAR = [("baseline", "Основной"), ("pointwise", "Поточечные невязки"), ("ic1", "Штраф, $\\lambda_0=1$"),
       ("ic1000", "Штраф, $\\lambda_0=1000$"), ("mlp", "Полносвязная сеть"), ("lbfgs", "Без NNCG")]
out = {}
for v, name in VAR:
    row = {}
    for test, tag in (("f1500", "1500"), ("f1760", "1760")):
        f = np.load(D/"fixed"/f"FK_K20_N2p0_{tag}_n128.npz", allow_pickle=True)
        meta = json.loads(str(f["meta"]))
        yl = f["yl_re"] + 1j*f["yl_im"]
        lam = complex(meta["sigma"], meta["omega"])
        tn, un, mn = f["tau"], f["u"], f["mdot_in"]
        an = (un - un[0]) @ yl.conj()
        z = np.load(D/"ablation"/f"{v}_{test}"/"state_trace.npz")
        tp, ix = np.unique(np.round(z["t"], 9), return_index=True)
        up = np.c_[z["h"][ix], z["G"][ix].mean(1)]
        ap = (up - up[0]) @ yl.conj()
        mp = z["Gin"][ix]*meta["K_FLOW"]
        t_end = min(tp[-1], tn[-1])
        P = 2*np.pi/lam.imag
        env = np.array([np.abs(mn[(tn >= x - P/2) & (tn <= x + P/2)] - mn[0]).max() for x in tn])/mn[0]
        big = np.flatnonzero((env >= 1e-3) & (tn >= 2.0) & (tn <= t_end))
        t_A = max(min(float(tn[big[-1]]) if len(big) else 2.0, t_end), min(2.0 + P, t_end))
        k = (tp >= 2.0) & (tp <= t_A + 1e-9)
        g = ol.complex_chirp_fit(tp[k], ap[k], lam, deg=0)
        kp = (tp >= 1.0) & (tp <= t_end + 1e-9)
        dmn = np.interp(tp, tn, mn) - mn[0]
        dmp = mp - mp[0]
        sg = ol.sprague_geers(tp, dmp, dmn, 1.0, t_end)
        row[test] = dict(sigma=g["sigma"], period=2*np.pi/g["omega"], C=sg["C"], t_A=t_A,
                         offset=float(mp[0]/mn[0] - 1))
    ab = {t: AB[f"{v}_{t}"] for t in ("f1500", "f1760", "r100")}
    rm = ab["r100"]["metrics"]
    row["r100"] = dict(status=ab["r100"]["status"], tau=ab["r100"]["tau"],
                       d128_mean=rm.get("n128_fast", {}).get("mean_abs"), d128_max=rm.get("n128_fast", {}).get("max_abs"),
                       d512_mean=rm.get("n512_fast", {}).get("mean_abs"), d128_slow=rm.get("n128_slow", {}).get("mean_abs"))
    row["hours"] = {t: ab[t]["hours"] for t in ab}
    row["windows"] = {t: (ab[t]["windows"], ab[t]["attempts"], ab[t]["rejected"]) for t in ab}
    row["jump"] = max(max(ab[t]["ic_jump_max"]) for t in ab)
    row["balance"] = {t: ab[t]["balance_max"] for t in ab}
    out[v] = row
    print(f"{name:28s} f1500 σ̂ {row['f1500']['sigma']:+.4f} P̂ {row['f1500']['period']:.3f} C {row['f1500']['C']:.3f} "
          f"смещ. {row['f1500']['offset']*100:+.3f} % | f1760 σ̂ {row['f1760']['sigma']:+.4f} P̂ {row['f1760']['period']:.3f} "
          f"C {row['f1760']['C']:.3f} | r100 {row['r100']['status']} {row['r100']['tau']:.1f} δ128 {row['r100']['d128_mean']} "
          f"δ512 {row['r100']['d512_mean']} | ч {sum(row['hours'].values()):.2f} {row['hours']} | скачок {row['jump']:.1e}")
(HERE/"ablation_tables.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
