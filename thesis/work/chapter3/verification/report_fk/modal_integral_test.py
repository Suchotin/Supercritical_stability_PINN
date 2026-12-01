"""Интегральная модальная невязка при постоянной мощности (внутренний отчёт, не текст ВКР).

N_SPC = 1,5, мощность момента 960 с (σ = −0,0514 1/с, P = 4,127 с), окна ≤ 1 с. Модальная амплитуда PINN против
интегратора (импульс 0,005, приведён к 5e-5): без модальной невязки, с поточечной (вес 1e5, остановка на 26,03 с) и с
интегральной (вес 1e5 и 1e6); без импульса — уплывание моды без невязки и с интегральной невязкой.
Данные — data/pinn_fixed_960 (копии с cvh100: fixed_power_960_<опыт>), data/fixed.
Запуск: /Users/suchotin/pinn/.venv/bin/python -B modal_integral_test.py
"""
import json

import numpy as np

from build_report import DATA

z = np.load(DATA/"fixed"/"FK_K20_N1p5_960_n128.npz")
m = json.load(open(DATA/"fixed"/"FK_K20_N1p5_960_n128.json"))
us, yl = z["u_s"], z["yl_re"] + 1j*z["yl_im"]
ai = (z["a_re"] + 1j*z["a_im"])*(5e-5/0.005)
ti = z["tau"]
SEG = [(2, 5), (5, 10), (10, 15), (15, 20), (20, 26), (26, 33), (33, 40)]


def load(p):
    s = np.load(DATA/"pinn_fixed_960"/p/"state_trace.npz")
    t, ix = np.unique(np.round(s["t"], 9), return_index=True)
    st = json.load(open(DATA/"pinn_fixed_960"/p/"state.json"))
    return t, (np.c_[s["h"][ix], s["G"][ix].mean(1)] - us[None, :]) @ yl.conj(), st


def fit(t, a, t0, t1):
    k = (t >= t0) & (t <= t1)
    return np.polyfit(t[k], np.log(np.abs(a[k])), 1)[0], 2*np.pi/abs(np.polyfit(t[k], np.unwrap(np.angle(a[k])), 1)[0])


def windows(p):
    d = json.load(open(DATA/"pinn_fixed_960"/p/"diagnostics.json"))
    acc = [x for x in d if x.get("accepted")]
    main = [2*x["parts"][0] + .5*x["parts"][1] + 20*x["parts"][2] for x in acc]
    return len(acc), len(d) - len(acc), sum(float(x.get("seconds") or 0) for x in d)/3600, np.median(main), max(main)


print(f"модель σ = {m['sigma']:+.4f} 1/с, P = {m['period']:.3f} с")
print("импульс 5e-5: |a_PINN|/|a_инт| (σ̂, P̂) по отрезкам | σ̂, P̂ на всём отрезке | окон принято/отклонено, ч | "
      "основной функционал окна: медиана, максимум | состояние")
for p, name in [("p5e-5", "без модальной невязки"), ("p5e-5_modal1e5", "поточечная, 1e5"),
                ("p5e-5_int1e5", "интегральная, 1e5"), ("p5e-5_int1e6", "интегральная, 1e6")]:
    if not (DATA/"pinn_fixed_960"/p/"state_trace.npz").exists():
        continue
    t, a, st = load(p)
    out = []
    for t0, t1 in SEG:
        if t[-1] < t1:
            break
        k, kk = (t >= t0) & (t < t1), (ti >= t0) & (ti < t1)
        sg, P = fit(t, a, t0, t1)
        out.append(f"{t0}–{t1}: {np.median(np.abs(a[k]))/np.median(np.abs(ai[kk])):4.2f} ({sg:+.3f}, {P:4.2f})")
    t_end = min(t[-1], ti[-1], 40)
    sg, P = fit(t, a, 2, t_end)
    na, nr, hours, med, mx = windows(p)
    print(f"{name:24s} | " + " | ".join(out) + f" || 2–{t_end:.0f} с: σ̂ {sg:+.4f}, P̂ {P:.3f} | {na}/{nr}, {hours:.1f} ч | "
          f"{med:.1e}, {mx:.1e} | {st['status']} до {st['accepted_tau_s']:.2f} с")
print("без импульса: |a_PINN| (уплывание моды)")
for p, name in [("p0", "без модальной невязки"), ("p0_int1e5", "интегральная, 1e5")]:
    if not (DATA/"pinn_fixed_960"/p/"state_trace.npz").exists():
        continue
    t, a, st = load(p)
    pts = [x for x in (1, 5, 10, 20, 30, 40, 60) if x <= t[-1]]
    print(f"{name:24s} | " + "  ".join(f"{x} с: {abs(np.interp(x, t, a.real) + 1j*np.interp(x, t, a.imag)):.1e}" for x in pts)
          + f" | {st['status']} до {st['accepted_tau_s']:.2f} с")
