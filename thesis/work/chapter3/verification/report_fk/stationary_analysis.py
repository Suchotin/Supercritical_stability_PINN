"""Колебания при постоянной мощности: нейросетевое и численное решения с одним и тем же импульсом мощности
(ВКР, глава 3; 07.10.2026; внутренний сценарий).

15 стационарных режимов (таблица собственных значений главы 3): численное решение — data/fixed/FK_<режим>_<t>_n128.npz
(импульс 0,5 % за 1 с, 20 с, состояние через 0,01 с), нейросетевое — data/stationary/<режим>_f<t>/state_trace.npz
(тот же импульс, единая настройка, окна ≤ 1 с; состояние через 0,05 с).
Для каждого режима:
  a(t) = ŵᴴ(u − u_s) — амплитуда моды (ŵ — левый собственный вектор, ŵᴴv = 1);
  λ̂ — по a(t) на интервале [2 с, конец] методом наименьших квадратов (osc_lib.complex_chirp_fit, тренд — постоянная);
  DR = exp(2πσ̂/ω̂);
  метрика Sprague–Geers δṁ_in нейросетевого решения относительно численного на [1 с, конец];
  ε_a = max|a_θ − a|/max|a| — наибольшее отклонение амплитуды моды, отнесённое к наибольшей амплитуде.
Результат: stationary.json. Запуск: /Users/suchotin/pinn/.venv/bin/python -B stationary_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import osc_lib as ol  # noqa: E402

DATA = HERE/"data"
STATES = [("K20_N0p5", "1869"), ("K20_N0p5", "2410"), ("K20_N1p0", "1084"), ("K20_N1p0", "1581"),
          ("K20_N1p5", "708"), ("K20_N1p5", "1113"), ("K20_N2p0", "1500"), ("K20_N2p0", "1760"),
          ("K20_N2p5", "1364"), ("K20_N2p5", "1427"), ("K10_N1p5", "476"), ("K10_N1p5", "1019"),
          ("K05_N1p5", "648"), ("K05_N1p5", "1345"), ("K02_N1p5", "3259")]


def fit(t, a, t1, t2, lam0):
    k = (t >= t1 - 1e-9) & (t <= t2 + 1e-9)
    return ol.complex_chirp_fit(t[k], a[k], lam0, deg=0)


def main():
    out = []
    for case, tag in STATES:
        pf = DATA/"stationary"/f"{case}_f{tag}"/"state_trace.npz"
        nf = DATA/"fixed"/f"FK_{case}_{tag}_n128.npz"
        if not pf.exists():
            print(case, tag, "нет нейросетевого решения")
            continue
        f = np.load(nf, allow_pickle=True)
        meta = json.loads(str(f["meta"]))
        yl = f["yl_re"] + 1j*f["yl_im"]
        us = f["u_s"]
        lam = complex(meta["sigma"], meta["omega"])
        tn, un = f["tau"], f["u"]
        an = (un - us) @ yl.conj()
        mn = f["mdot_in"]
        z = np.load(pf)
        tp = z["t"]
        up = np.c_[z["h"], z["G"].mean(1)]
        ap = (up - us) @ yl.conj()
        mp = z["Gin"]*meta["K_FLOW"]
        t_end = min(tp[-1], tn[-1])
        # σ̂, ω̂ — на интервале [2 с, t_A], где колебания расхода численного решения не меньше 0,1 % (огибающая —
        # наибольшее |δṁ| за период), и на всём общем интервале [2 с, t_end]
        Pm = 2*np.pi/lam.imag
        env = np.array([np.abs(mn[(tn >= x - Pm/2) & (tn <= x + Pm/2)] - meta["steady_mdot"]).max() for x in tn])/meta["steady_mdot"]
        big = np.flatnonzero((env >= 1e-3) & (tn >= 2.0) & (tn <= t_end))
        t_A = float(tn[big[-1]]) if len(big) else 2.0
        t_A = max(min(t_A, t_end), min(2.0 + Pm, t_end))
        gn = fit(tn, an, 2.0, t_A, lam)
        gp = fit(tp, ap, 2.0, t_A, lam)
        gn_all = fit(tn, an, 2.0, t_end, lam)
        gp_all = fit(tp, ap, 2.0, t_end, lam)
        # сравнение траекторий на сетке нейросетевого решения
        k = (tp >= 1.0) & (tp <= t_end + 1e-9)
        an_p = np.interp(tp, tn, an.real) + 1j*np.interp(tp, tn, an.imag)
        dmn = np.interp(tp, tn, mn) - meta["steady_mdot"]
        dmp = mp - meta["steady_mdot"]
        sg = ol.sprague_geers(tp, dmp, dmn, 1.0, t_end)
        ea = float(np.abs(ap[k] - an_p[k]).max()/np.abs(an_p[k]).max())
        rel_amp_max = float(np.abs(dmn[k]).max()/meta["steady_mdot"])
        row = dict(case=case, t=float(meta["regime_churkin_s"]), sigma=lam.real, omega=lam.imag, period=2*np.pi/lam.imag,
                   t_end=float(t_end), t_A=t_A, num=dict(sigma=gn["sigma"], omega=gn["omega"], snr=gn["snr"]),
                   pinn=dict(sigma=gp["sigma"], omega=gp["omega"], snr=gp["snr"]),
                   num_all=dict(sigma=gn_all["sigma"], omega=gn_all["omega"]),
                   pinn_all=dict(sigma=gp_all["sigma"], omega=gp_all["omega"]),
                   DR=float(ol.decay_ratio(lam.real, lam.imag)), DR_num=float(ol.decay_ratio(gn["sigma"], gn["omega"])),
                   DR_pinn=float(ol.decay_ratio(gp["sigma"], gp["omega"])), M=sg["M"], P=sg["P"], C=sg["C"], eps_a=ea,
                   dm_max_rel=rel_amp_max)
        out.append(row)
        print(f"{case} {tag}: [2, {t_A:.1f}] σ {lam.real:+.4f} P {2*np.pi/lam.imag:.3f} | числ. σ̂ {gn['sigma']:+.4f} P̂ {2*np.pi/gn['omega']:.3f} | "
              f"PINN σ̂ {gp['sigma']:+.4f} P̂ {2*np.pi/gp['omega']:.3f} | DR {row['DR']:.4f}/{row['DR_num']:.4f}/{row['DR_pinn']:.4f} | "
              f"M {sg['M']:+.3f} P {sg['P']:.3f} C {sg['C']:.3f} | ε_a {ea:.3f} | δṁ_max {rel_amp_max*100:.2f} % | весь интервал: числ. {gn_all['sigma']:+.4f}, PINN {gp_all['sigma']:+.4f}")
    (HERE/"stationary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
