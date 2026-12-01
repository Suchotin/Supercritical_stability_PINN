"""Помогает ли укорочение окон вместо модальной невязки (внутренний отчёт, не текст ВКР).
Постоянная мощность N_SPC = 1,5 (мощность момента 960 с, σ = −0,0514 1/с, P = 4,127 с), импульс 5e-5: модальная
амплитуда PINN против интегратора (импульс 0,005, приведён к 5e-5) при окнах ≤ 1; 0,5; 0,25 с без модальной невязки и
при окнах ≤ 1 с с модальной невязкой (вес 1e5). Данные — data/pinn_fixed_960, data/fixed.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B window_length_test.py
"""
import json

import numpy as np

from build_report import DATA

z = np.load(DATA/"fixed"/"FK_K20_N1p5_960_n128.npz")
m = json.load(open(DATA/"fixed"/"FK_K20_N1p5_960_n128.json"))
us, yl = z["u_s"], z["yl_re"] + 1j*z["yl_im"]
ai = (z["a_re"] + 1j*z["a_im"])*(5e-5/0.005)
ti = z["tau"]


def fit(t, a, t0, t1):
    k = (t >= t0) & (t <= t1)
    return np.polyfit(t[k], np.log(np.abs(a[k])), 1)[0], 2*np.pi/abs(np.polyfit(t[k], np.unwrap(np.angle(a[k])), 1)[0])


print(f"модель σ = {m['sigma']:+.4f} 1/с, P = {m['period']:.3f} с; столбцы: |a_PINN|/|a_инт| (σ̂, P̂) на 2–5 | 5–10 | 10–15 | 15–20 | 20–26 с")
for p, name in [("p5e-5", "окна ≤ 1 с"), ("p5e-5_w0.5", "окна ≤ 0,5 с"), ("p5e-5_w0.25", "окна ≤ 0,25 с"),
                ("p5e-5_modal1e5", "окна ≤ 1 с + модальная невязка 1e5")]:
    s = np.load(DATA/"pinn_fixed_960"/p/"state_trace.npz")
    t, ix = np.unique(np.round(s["t"], 9), return_index=True)
    a = (np.c_[s["h"][ix], s["G"][ix].mean(1)] - us[None, :]) @ yl.conj()
    out = []
    for t0, t1 in [(2, 5), (5, 10), (10, 15), (15, 20), (20, 26)]:
        k, kk = (t >= t0) & (t < t1), (ti >= t0) & (ti < t1)
        sg, P = fit(t, a, t0, t1)
        out.append(f"{np.median(np.abs(a[k]))/np.median(np.abs(ai[kk])):5.2f} ({sg:+.3f}, {P:4.1f})")
    sg, P = fit(t, a, 2, 26)
    print(f"{name:36s} | " + " | ".join(out) + f" || 2–26 с: σ̂ {sg:+.4f}, P̂ {P:.3f}")
