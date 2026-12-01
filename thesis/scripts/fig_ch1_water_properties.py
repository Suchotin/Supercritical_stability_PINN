"""Рисунок главы 1: теплофизические свойства воды при p = 25 МПа по IAPWS-95.

Запуск (окружение проекта с пакетом iapws):
    /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch1_water_properties.py
Результат: figures/chapter1/water_properties_25MPa.pdf и сводка псевдокритических
параметров в figures/chapter1/water_properties_25MPa.json.
Используются только термодинамические свойства научной формуляции IAPWS-95
(класс IAPWS95 пакета iapws: плотность rho, удельная энтальпия h, изобарная
теплоёмкость cp, коэффициент объёмного расширения alfav). IAPWS-95 — основное
уравнение состояния модели работы (work/chapter2/implementation-facts-v2.md,
разд. 1 и 2.6); до 03.10.2026 рисунок строился по IAPWS-IF97 (класс IAPWS97).
Вязкость и теплопроводность здесь не строятся.

Оформление (06.10.2026) — модуль scripts/vkr_style.py (docs/formatting-requirements.md, строки
«Графики: ...»): рисунок строится сразу шириной поля текста 165 мм и вставляется в LaTeX без
масштабирования; оси подписаны «обозначение, единица» у середины шкалы («T, °С» под осью абсцисс,
«ρ, кг/м³» вдоль оси ординат) — решение автора от 06.10.2026, как в образце Баисова; числа у начала
и конца каждой шкалы (Р 50-77-88, п. 2.7), десятичная запятая; буквы полей «а)» … «г)» строкой под
обозначением абсциссы; без заголовков над полями. Данные и кривые рисунка прежние.
Температура оставлена в градусах Цельсия с символом T, как в тексте п. 1.1.1; в перечне обозначений
T — абсолютная температура, К (расхождение отмечено в отчёте 06.10.2026, решение за автором).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
from iapws import IAPWS95  # noqa: E402

from vkr_style import *  # noqa: E402,F401,F403  (plt, np, MM, TEXT_W, AUX, axis_quantity, ...)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "chapter1"
P_MPA = 25.0


def state(**kw):
    s = IAPWS95(P=P_MPA, **kw)
    # alfav — изобарный коэффициент объёмного расширения, 1/K; cp — кДж/(кг·К)
    return s.rho, s.h, s.cp, s.alfav


T = np.linspace(300.0, 450.0, 1201)
rho, h, cp, beta = map(np.array, zip(*(state(T=t + 273.15) for t in T)))
drho_dh = -rho * beta / cp  # (кг/м3)/(кДж/кг), т.к. cp в кДж/(кг·К)

# Псевдокритическая точка: максимум cp на изобаре, уточнение на мелкой сетке.
i = int(np.argmax(cp))
Tf = np.linspace(T[i] - 0.5, T[i] + 0.5, 2001)
cpf = np.array([state(T=t + 273.15)[2] for t in Tf])
T_pc = float(Tf[np.argmax(cpf)])
rho_pc, h_pc, cp_pc, beta_pc = state(T=T_pc + 273.15)

fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 132 * MM))
# (поле, x, y, обозначение x, единица x, пределы x, обозначение y, единица y, пределы y)
panels = [
    (ax[0, 0], T, rho, r"$T$", "°С", (300, 450, 50), r"$\rho$", r"кг/м$^3$", (0, 800, 200)),
    (ax[0, 1], T, cp, r"$T$", "°С", (300, 450, 50), r"$c_p$", "кДж/(кг·К)", (0, 80, 20)),
    (ax[1, 0], T, beta * 1e3, r"$T$", "°С", (300, 450, 50), r"$\beta$·10$^{3}$", r"К$^{-1}$", (0, 150, 50)),
    (ax[1, 1], h, -drho_dh, r"$h$", "кДж/кг", (1000, 3000, 500),
     r"$-(\partial\rho/\partial h)_p$", r"кг$^2$/(кДж·м$^3$)", (0.0, 0.8, 0.2)),
]
for k, (a, x, y, xs, xu, xl, ys, yu, yl) in enumerate(panels):
    a.plot(x, y, color="black")
    a.axvline(h_pc if xs == r"$h$" else T_pc, **AUX)   # псевдокритическая точка
    fixed_ticks(a, "x", *xl)
    fixed_ticks(a, "y", *yl)
    axis_quantity(a, "x", xs, xu)       # «T, °С» под осью абсцисс
    axis_quantity(a, "y", ys, yu)       # «ρ, кг/м³» вдоль оси ординат
    panel_letter(a, k)
for a in ax.flat:                       # «0» и «0,0» оси ординат не сливаются с первым числом оси абсцисс
    corner_ticks_apart(a)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "water_properties_25MPa.pdf")

# Максимум -(drho/dh)_p: уточнение на мелкой сетке около максимума на основной сетке.
k = int(np.argmax(-drho_dh))
Tm = np.linspace(T[k] - 0.5, T[k] + 0.5, 2001)
sm = [state(T=t + 273.15) for t in Tm]
dm = np.array([r * b / c for r, _, c, b in sm])
km = int(np.argmax(dm))
summary = dict(
    pressure_MPa=P_MPA, formulation="IAPWS-95 (пакет iapws, класс IAPWS95)",
    T_pc_C=round(T_pc, 3), h_pc_kJ_kg=round(h_pc, 2), rho_pc_kg_m3=round(rho_pc, 3),
    cp_pc_kJ_kgK=round(cp_pc, 3), beta_pc_1_K=round(beta_pc, 5),
    rho_300C=round(float(rho[0]), 2), rho_450C=round(float(rho[-1]), 2),
    max_minus_drho_dh=round(float(dm[km]), 4),
    h_at_max_minus_drho_dh_kJ_kg=round(float(sm[km][1]), 1),
    T_at_max_minus_drho_dh_C=round(float(Tm[km]), 2),
)
(OUT / "water_properties_25MPa.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print(json.dumps(summary, ensure_ascii=False, indent=1))
