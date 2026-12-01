"""Собственные рисунки главы 2 (построены автором ВКР).

1. figures/chapter2/eos_closure.pdf — свойства воды в модели работы при 25 МПа:
   безразмерная плотность rho*(h*), её производная chi = d rho*/d h* и динамическая
   вязкость mu(h*), как они заданы в действующей модели (таблица IAPWS-95 / IAPWS R12-08
   проекта, кусочно-кубические сплайны с непрерывными первой и второй производными),
   значения, вычисленные по самим формуляциям в состояниях между узлами таблицы,
   пробные продолжения за границами таблицы и входные энтальпии восьми режимов.
   Перестроен 03.10.2026 вместо рисунка по сплайну IAPWS-IF97 модели V1
   (work/chapter2/implementation-facts-v2.md, разд. 2.6 и 5.2).
2. figures/chapter2/tempa_k20n20.pdf — переходный процесс при K_out = 20, N_SPC = 2,0 по
   данным расчётов по программе ТЕМПА-СК (XLSX проекта): мощность, расход на входе и
   выходе, N_TPC. В тексте главы 2 с 03.10.2026 не используется (вертикальные линии
   1500 и 1760 с относятся к горячим тестам модели V1).
3. figures/chapter2/tempa_onset.pdf — те же данные на отрезке 1730–1800 с; отмечены
   локальные максимумы N_TPC(t).

Исходные данные (только чтение, в каталоге проекта ничего не изменяется):
  /Users/suchotin/pinn/Supercritical_stability_PINN/cold_plenum_iapws95_20260929/
      water25_iapws95.npz — таблица свойств действующей модели (узлы h*, коэффициенты
      сплайнов rho*(h*) и ln mu(h*), строки исходных состояний; построена
      eos_physical_20260928/build_eos.py, читается physical_eos.PhysicalEOS25);
  /Users/suchotin/pinn/Supercritical_stability_PINN/
      Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx — ряды ТЕМПА-СК
      (Strict OOXML, читаются read_strict_xlsx.py проекта).
Пробные продолжения повторяют PhysicalEOS25.guarded_rho_chi и guarded_viscosity
(cold_plenum_iapws95_20260929/physical_eos.py, стр. 56–76): выше таблицы —
rho* = rho*_e/(1 + a(h* - h*_e)), a = -chi_e/rho*_e, ниже — линейное продолжение rho*,
для ln mu — линейные продолжения с обеих сторон. Решения с энтальпией за границами
таблицы в модели не принимаются (run_cold.py, стр. 102, 220–222).
Контрольные значения: класс IAPWS95 пакета iapws (плотность, cp, коэффициент объёмного
расширения) и iapws._iapws._Viscosity (R12-08 без критического усиления), как в build_eos.py.

Запуск:
    /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch2_figures.py
Сводка чисел — figures/chapter2/ch2_figures_summary.json.

Оформление (06.10.2026) — модуль scripts/vkr_style.py (docs/formatting-requirements.md, строки
«Графики: ...»): рисунки строятся сразу шириной поля текста 165 мм и вставляются в LaTeX без
масштабирования; оси подписаны «обозначение, единица» у середины шкалы («t, с» под осью абсцисс,
«ṁ, кг/с» вдоль оси ординат) — решение автора от 06.10.2026, как в образце Баисова; числа у начала
и конца каждой шкалы (Р 50-77-88, п. 2.7), десятичная запятая; буквы полей строкой под обозначением
абсциссы; без заголовков над полями; кривые различаются типом линии и знаком. Данные и кривые
рисунков прежние; поля рисунка eos_closure по h* расширены до кратных шагу пределов (−5…5), серые
полосы доведены до краёв поля.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
from iapws import IAPWS95, IAPWS97  # noqa: E402
from iapws._iapws import _Viscosity  # noqa: E402

from vkr_style import *  # noqa: E402,F401,F403  (plt, np, MM, TEXT_W, AUX, DASHED, DOTTED, ...)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "chapter2"
PROJ = Path("/Users/suchotin/pinn/Supercritical_stability_PINN")
EOS_TABLE = PROJ / "cold_plenum_iapws95_20260929" / "water25_iapws95.npz"
sys.path.insert(0, str(PROJ))
from read_strict_xlsx import read_strict_xlsx  # noqa: E402

# Псевдокритические масштабы модели (ноутбук пакета, яч. 8, стр. 66–69) — значения NIST,
# совпадают с метаданными файлов ТЕМПА-СК, табл. 1 статьи Амброзини и метаданными таблицы.
RHO_PC, H_PC, CP_PC, BETA_PC = 317.0348, 2152539.0, 76444.66, 0.1285075
H_UNIT = CP_PC / BETA_PC  # Дж/кг на единицу h*

# Входные энтальпии восьми режимов (churkin_matrix_20260929/jobs.json, поле
# inlet_enthalpy_J_kg; для K20/N2,0 — номинальное N_SPC = 2, cases.json).
INLET_H = {"K02/N1,5": 1260397.241, "K05/N1,5": 1260395.799, "K10/N1,5": 1260393.4,
           "K20/N0,5": 1855277.566, "K20/N1,0": 1557825.966, "K20/N1,5": 1260388.632,
           "K20/N2,0": H_PC - 2.0 * H_UNIT, "K20/N2,5": 665626.7042}


def h_star(h_abs):
    return (np.asarray(h_abs) - H_PC) / H_UNIT


# ----------------------------------------------------------------------------- EOS
def load_table():
    with np.load(EOS_TABLE, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return meta, z["h_star"].copy(), z["rho_coeffs"].copy(), z["logmu_coeffs"].copy(), \
            z["reference_rows"].copy()


def poly(x, knots, coef):
    """Значение и первая производная кусочно-кубического полинома (как PhysicalEOS25._poly)."""
    x = np.asarray(x, dtype=float)
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    d = x - knots[i]
    a, b, c, e = coef[:, i]
    return ((a * d + b) * d + c) * d + e, (3 * a * d + 2 * b) * d + c


def closure(hs, knots, rc, mc):
    """rho*, chi, mu (Па·с): сплайны внутри таблицы и пробные продолжения guarded_* вне её."""
    hs = np.asarray(hs, dtype=float)
    lo, hi = knots[0], knots[-1]
    hc = np.clip(hs, lo, hi)
    rho, chi = poly(hc, knots, rc)
    r_e, c_e = poly([lo, hi], knots, rc)
    lm, _ = poly(hc, knots, mc)
    lm_e, lmd_e = poly([lo, hi], knots, mc)
    f = 1.0 / (1.0 - c_e[1] / r_e[1] * np.clip(hs - hi, 0, None))
    rho = np.where(hs > hi, r_e[1] * f, rho)
    chi = np.where(hs > hi, c_e[1] * f * f, chi)
    rho = np.where(hs < lo, r_e[0] + c_e[0] * (hs - lo), rho)
    chi = np.where(hs < lo, c_e[0], chi)
    lm = np.where(hs < lo, lm_e[0] + lmd_e[0] * (hs - lo), lm)
    lm = np.where(hs > hi, lm_e[1] + lmd_e[1] * (hs - hi), lm)
    return rho, chi, np.exp(lm)


def reference_states(temperatures):
    """h*, rho*, chi, mu по IAPWS-95 и R12-08 при 25 МПа (тот же способ, что в build_eos.py)."""
    rows = []
    for T in temperatures:
        s = IAPWS95(P=25.0, T=float(T))
        rows.append([(s.h * 1e3 - H_PC) / H_UNIT, s.rho / RHO_PC,
                     -s.rho * s.alfav / (s.cp * 1e3) * H_UNIT / RHO_PC,
                     _Viscosity(s.rho, s.T), s.T])
    return np.array(rows)


def if97_density(hs):
    """rho* и chi по IAPWS-IF97 при 25 МПа при той же энтальпии; chi — центральной разностью."""
    out = []
    for v in hs:
        h = (H_PC + v * H_UNIT) / 1e3
        dh = 1e-3 * H_UNIT / 1e3
        r = IAPWS97(P=25.0, h=h).rho
        rp, rm = IAPWS97(P=25.0, h=h + dh).rho, IAPWS97(P=25.0, h=h - dh).rho
        out.append((r / RHO_PC, (rp - rm) / 2e-3 / RHO_PC))
    return np.array(out)


def fig_eos(summary):
    meta, knots, rc, mc, rows = load_table()
    lo, hi = knots[0], knots[-1]
    # Контрольные состояния: температуры, сдвинутые относительно узлов таблицы (узлы по T
    # с шагом 1 К, 0,1 К и 0,02 К), с примерно равномерным шагом по h*.
    targets = np.linspace(lo + 0.12, hi - 0.12, 25)
    t_nodes = np.interp(targets, rows[:, 0], rows[:, 4])
    ref = reference_states(t_nodes + 0.37)
    rho_m, chi_m, mu_m = closure(ref[:, 0], knots, rc, mc)
    err = dict(rho=float(np.max(np.abs(rho_m / ref[:, 1] - 1))),
               chi=float(np.max(np.abs(chi_m / ref[:, 2] - 1))),
               mu=float(np.max(np.abs(mu_m / ref[:, 3] - 1))))

    hs = np.linspace(-4.1, 4.2, 2491)
    rho, chi, mu = closure(hs, knots, rc, mc)
    inside = (hs >= lo) & (hs <= hi)
    xx = np.linspace(-1.0, 0.5, 300001)
    _, chi_fine = poly(xx, knots, rc)
    k = int(np.argmin(chi_fine))
    r0, c0 = poly([0.0], knots, rc)
    r_e, c_e = poly([lo, hi], knots, rc)
    lm_e, _ = poly([lo, hi], knots, mc)

    # Сравнение с IAPWS-IF97 при одинаковой энтальпии (только для сводки, на рисунке нет).
    hcmp = np.linspace(lo + 1e-3, hi - 1e-3, 501)
    rho95, chi95 = poly(hcmp, knots, rc)
    r97 = if97_density(hcmp)
    if97_diff = dict(rho_percent=float(100 * np.max(np.abs(r97[:, 0] / rho95 - 1))),
                     chi_percent=float(100 * np.max(np.abs(r97[:, 1] / chi95 - 1))),
                     states=len(hcmp))

    h_in = {name: float(h_star(v)) for name, v in INLET_H.items()}
    summary["eos"] = dict(
        table=str(EOS_TABLE), density=meta["density"], viscosity=meta["viscosity"],
        knots=int(len(knots)), h_star_lo=round(float(lo), 5), h_star_hi=round(float(hi), 5),
        h_lo_kJkg=round(meta["enthalpy_J_kg"][0] / 1e3, 1), h_hi_kJkg=round(meta["enthalpy_J_kg"][1] / 1e3, 1),
        T_lo_K=meta["temperature_K"][0], T_hi_K=meta["temperature_K"][1],
        rho_star_lo=round(float(r_e[0]), 4), chi_lo=round(float(c_e[0]), 4),
        rho_star_hi=round(float(r_e[1]), 4), chi_hi=round(float(c_e[1]), 4),
        mu_lo_uPa_s=round(float(np.exp(lm_e[0])) * 1e6, 2), mu_hi_uPa_s=round(float(np.exp(lm_e[1])) * 1e6, 2),
        rho_star_0=round(float(r0[0]), 7), chi_0=round(float(c0[0]), 7),
        chi_min=round(float(chi_fine[k]), 4), h_star_at_chi_min=round(float(xx[k]), 4),
        h_at_chi_min_kJkg=round((H_PC + float(xx[k]) * H_UNIT) / 1e3, 1),
        reference_points=int(len(ref)), max_rel_error_vs_reference=err,
        if97_vs_iapws95_same_h=if97_diff,
        inlet_h_star={k2: round(v, 6) for k2, v in h_in.items()},
        h_unit_kJkg=round(H_UNIT / 1e3, 3),
    )

    fig, ax = plt.subplots(1, 3, figsize=(TEXT_W, 72 * MM))
    xl = (-5.0, 5.0, 2.5)               # пределы по h*, кратные шагу: числа у концов шкалы
    panels = [(ax[0], rho, ref[:, 1], r"$\rho^*$", None),
              (ax[1], chi, ref[:, 2], r"$\chi$", None),
              (ax[2], mu * 1e6, ref[:, 3] * 1e6, r"$\mu$", "мкПа·с")]
    for a, y, yr, sym, unit in panels:
        a.axvspan(xl[0], lo, color="0.88", lw=0)     # области вне таблицы свойств
        a.axvspan(hi, xl[1], color="0.88", lw=0)
        a.plot(hs[inside], y[inside], color="black")
        a.plot(hs[hs < lo], y[hs < lo], color="0.2", ls=DOTTED, lw=1.5)   # продолжение за таблицей
        a.plot(hs[hs > hi], y[hs > hi], color="0.2", ls=DOTTED, lw=1.5)
        a.plot(ref[:, 0], yr, "o", ms=3.5, mfc="white", mec="black", mew=0.8, ls="none")
        a.axvline(0.0, **AUX)                         # псевдокритическая точка
        fixed_ticks(a, "x", *xl)
    fixed_ticks(ax[0], "y", 0.0, 4.0, 1.0)
    fixed_ticks(ax[1], "y", -1.5, 0.0, 0.5)
    log_ticks(ax[2], "y", 1, 4)
    for k, (a, y, yr, sym, unit) in enumerate(panels):
        axis_quantity(a, "x", r"$h^*$")
        axis_quantity(a, "y", sym, unit)
        panel_letter(a, k)
    for v in sorted(set(round(x, 3) for x in h_in.values())):
        ax[0].plot([v], [0.06], marker="^", ms=4.5, color="black",
                   transform=ax[0].get_xaxis_transform(), clip_on=False)
    fig.savefig(OUT / "eos_closure.pdf")
    plt.close(fig)


# -------------------------------------------------------------------------- ТЕМПА-СК
def tempa_series():
    df = read_strict_xlsx(PROJ / "Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx")
    t = df["Time [s]"].astype(float).to_numpy()
    fi = df["Flow-in [kg/s]"].astype(float).to_numpy()
    fo = df["Flow-out [kg/s]"].astype(float).to_numpy()
    q = df["Power [W]"].astype(float).to_numpy()
    n = df["NTPC"].astype(float).to_numpy()
    ok = ~(np.isnan(t) | np.isnan(fi) | np.isnan(fo) | np.isnan(q) | np.isnan(n))
    return t[ok], fi[ok], fo[ok], q[ok], n[ok]


def local_maxima(t, y, t_from):
    i = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (t[1:-1] >= t_from)) + 1
    return i


def fig_tempa(summary):
    t, fi, fo, q, n = tempa_series()
    fig, ax = plt.subplots(3, 1, figsize=(TEXT_W, 175 * MM))
    ax[0].plot(t, q / 1e3, color="black")
    ax[1].plot(t, fi, color="black", label="на входе")
    ax[1].plot(t, fo, color="0.4", ls=DASHED, label="на выходе")
    ax[1].legend(loc="lower left")
    ax[2].plot(t, n, color="black")
    for tr in (1500.0, 1760.0):
        for a in ax:
            a.axvline(tr, **AUX)
        ax[2].text(tr - 12, 6.3, f"{tr:.0f} с", ha="right", va="top")
    for a in ax:
        fixed_ticks(a, "x", 0, 1800, 300)
    fixed_ticks(ax[0], "y", 0, 120, 20)
    fixed_ticks(ax[1], "y", 0.0, 0.1, 0.02)
    fixed_ticks(ax[2], "y", 0, 7, 1)
    for k, (a, sym, unit) in enumerate(zip(ax, [r"$\dot Q$", r"$G$", r"$N_{\mathrm{TPC}}$"],
                                           ["кВт", "кг/с", None])):
        axis_quantity(a, "x", r"$t$", "с")
        axis_quantity(a, "y", sym, unit)
        panel_letter(a, k)
    fig.savefig(OUT / "tempa_k20n20.pdf")
    plt.close(fig)

    # Отрезок около начала колебаний. 11.10.2026, по примечанию автора: цветные кривые (цвет — дополнительный
    # признак к типу линии), без выноски с числами (значения t_on и N_TPC(t_on) приведены в таблице 1.2);
    # момент возникновения колебаний t_on отмечен вертикальной штриховой линией на обоих полях.
    w = (t >= 1730) & (t <= t[-1])
    imax = local_maxima(t, n, 1740.0)
    c_in, c_out = "#D55E00", "#0072B2"
    fig, ax = plt.subplots(2, 1, figsize=(TEXT_W, 118 * MM))
    ax[0].plot(t[w], fi[w], color=c_in, label="на входе")
    ax[0].plot(t[w], fo[w], color=c_out, ls=DASHED, label="на выходе")
    ax[0].legend(loc="lower left")
    ax[1].plot(t[w], n[w], color=c_in)
    ax[1].plot(t[imax], n[imax], "o", ms=5.5, mfc="white", mec=c_in, mew=1.0, ls="none")
    ax[1].plot(t[imax[0]], n[imax[0]], "o", ms=5.5, color=c_in)
    for a in ax:
        a.axvline(t[imax[0]], **AUX)
    for a in ax:
        fixed_ticks(a, "x", 1730, 1800, 10)
    fixed_ticks(ax[0], "y", 0.02, 0.07, 0.01)
    fixed_ticks(ax[1], "y", 2, 7, 1)
    for k, (a, sym, unit) in enumerate(zip(ax, [r"$G$", r"$N_{\mathrm{TPC}}$"], ["кг/с", None])):
        axis_quantity(a, "x", r"$t$", "с")
        axis_quantity(a, "y", sym, unit)
        panel_letter(a, k)
    for a in ax:                        # числа у начала шкал не сливаются в углу поля
        corner_ticks_apart(a)
    fig.savefig(OUT / "tempa_onset.pdf")
    plt.close(fig)

    j = imax[0]
    trend = (t >= 1700) & (t <= 1755)
    cq = np.polyfit(t[trend] - t[j], fi[trend], 2)
    summary["tempa_k20n20"] = dict(
        t_end=round(float(t[-1]), 1), n_rows=int(len(t)),
        mdot_cold_1_1p8s=float(np.mean(fi[(t >= 1.0) & (t <= 1.8)])),
        q_12s_W=round(float(np.interp(12.0, t, q)), 1), q_end_W=round(float(q[-1]), 1),
        q_1500_W=round(float(np.interp(1500.0, t, q)), 1), q_1760_W=round(float(np.interp(1760.0, t, q)), 1),
        maxima_t=[round(float(v), 1) for v in t[imax]],
        maxima_ntpc=[round(float(v), 4) for v in n[imax]],
        first_max_mdot_in=round(float(fi[j]), 5), first_max_q_W=round(float(q[j]), 1),
        trend_slope_kg_s2=float(cq[1]), qdot_over_q=21.336 / float(q[j]),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    fig_eos(summary)
    fig_tempa(summary)
    (OUT / "ch2_figures_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
