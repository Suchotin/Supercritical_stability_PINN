"""Рисунки главы 3: расход на входе и выходе канала при K_out = 20 (трение Блазиуса) —
нейросетевой расчёт (PINN) и выполненные ранее расчёты по программе ТЕМПА-СК.

Данные берутся только из work/chapter3/data/ (их готовит work/chapter3/k20_analysis.py):
  tempa_k20.npz        — ряды ТЕМПА-СК из книг XLSX: время, расход на входе/выходе, мощность, N_TPC;
  pinn_k20_blasius.npz — принятые траектории PINN (снимок с кластера 03.10.2026 18:27 МСК),
                         время уже переведено на ось ТЕМПА-СК (t = tau + 2 с), и границы окон;
  k20_metrics.json     — общий интервал, конец надёжной части PINN, моменты начала колебаний.
Кривые PINN показаны до t_q — начала первого окна с невязкой выше 1e-7 (для N_SPC = 0,5 и 1,0
дальше принят ослабленный допуск 5e-4…5e-3, см. work/chapter3/results-k20.md), и не дальше конца
записи ТЕМПА-СК (общий интервал).

Запуск:
    /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_k20.py
Результат: figures/chapter3/k20_n0p5.pdf … k20_n2p5.pdf (по режиму) и k20_summary.pdf.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "work" / "chapter3" / "data"
OUT = ROOT / "figures" / "chapter3"

CASES = [("K20_N0p5", 0.5), ("K20_N1p0", 1.0), ("K20_N1p5", 1.5), ("K20_N2p0", 2.0), ("K20_N2p5", 2.5)]
# Окна укрупнения около начала колебаний, с. Для N_SPC = 0,5 расчёт PINN до участка колебаний
# не дошёл, поэтому показан участок начала колебаний ТЕМПА-СК; для остальных — конец общего интервала.
ZOOM = {"K20_N0p5": (2470.0, 2551.1), "K20_N1p0": (1440.0, 1485.5), "K20_N1p5": (1085.0, 1159.1),
        "K20_N2p0": (1645.0, 1723.2), "K20_N2p5": (1395.0, 1433.7)}
C_TEMPA, C_PINN = "black", "#2a78d6"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # порядковая шкала по N_SPC

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "font.size": 11,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
})
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def style(ax):
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    ax.grid(color="0.85", lw=0.5)


def num(v, digits=1):
    return f"{v:.{digits}f}".replace(".", ",")


def series(tz, pz, metrics, case):
    m = metrics["cases"][case]
    t_end = m["t_common_reliable_end"]
    tT = tz[f"{case}__t"]
    tP = pz[f"{case}__t"]
    k = tP <= t_end + 1e-9
    return (tT, tz[f"{case}__flow_in"], tz[f"{case}__flow_out"],
            tP[k], pz[f"{case}__flow_in"][k], pz[f"{case}__flow_out"][k], m)


def fig_case(tz, pz, metrics, case, nspc):
    tT, fiT, foT, tP, fiP, foP, m = series(tz, pz, metrics, case)
    # Высота 9 см (было 11 см): два рисунка по режимам помещаются на страницу ВКР, и рисунки
    # стоят ближе к их обсуждению в п. 3.1 (ГОСТ 7.32: сразу после упоминания или на следующей странице).
    fig, ax = plt.subplots(2, 2, figsize=(16.5 / 2.54, 9.0 / 2.54))
    z0, z1 = ZOOM[case]
    on_T = m["onset"]["tempa"]["full_record_first"]["t"]
    on_P = m["onset"]["pinn"]["t"] if m["onset"]["pinn"]["oscillation_confirmed"] else None
    # Обозначения расхода — как в тексте ВКР и перечне обозначений (индексы in/out).
    panels = [(ax[0, 0], fiT, fiP, r"$\dot m_{\mathrm{in}}$, кг/с", None, "а)"),
              (ax[0, 1], foT, foP, r"$\dot m_{\mathrm{out}}$, кг/с", None, "б)"),
              (ax[1, 0], fiT, fiP, r"$\dot m_{\mathrm{in}}$, кг/с", (z0, z1), "в)"),
              (ax[1, 1], foT, foP, r"$\dot m_{\mathrm{out}}$, кг/с", (z0, z1), "г)")]
    for a, yT, yP, ylab, zoom, tag in panels:
        if zoom is None:
            a.plot(tT, yT, color=C_TEMPA, lw=0.8, label="ТЕМПА-СК")
            a.plot(tP, yP, color=C_PINN, lw=0.9, label="PINN")
            a.set_xlim(0.0, tT[-1])
            if m["t_common_reliable_end"] < tT[-1] - 1e-6:
                a.axvline(m["t_common_reliable_end"], color="0.55", ls=":", lw=0.8)
        else:
            kT = (tT >= zoom[0]) & (tT <= zoom[1])
            kP = (tP >= zoom[0]) & (tP <= zoom[1])
            a.plot(tT[kT], yT[kT], color=C_TEMPA, lw=0.8, label="ТЕМПА-СК")
            if kP.any():
                a.plot(tP[kP], yP[kP], color=C_PINN, lw=0.9, label="PINN")
            a.set_xlim(*zoom)
            for t_on, c in [(on_T, C_TEMPA), (on_P, C_PINN)]:
                if t_on is not None and zoom[0] <= t_on <= zoom[1]:
                    a.axvline(t_on, color=c, ls="--", lw=0.9)
        a.set_ylabel(ylab)
        a.set_xlabel(r"$t$, с")
        style(a)
        if zoom is None:
            a.text(0.97, 0.94, tag, transform=a.transAxes, va="top", ha="right")
        else:
            a.text(0.03, 0.05, tag, transform=a.transAxes, va="bottom", ha="left")
    ax[0, 0].legend(loc="lower left", fontsize=10, handlelength=2.0)
    for a in ax[0]:
        lo = min(np.min(fiT[tT > 1]), np.min(foT[tT > 1]), np.min(fiP), np.min(foP))
        a.set_ylim(min(0.0, lo), 0.1)
    fig.tight_layout(pad=0.4, w_pad=1.0, h_pad=0.6)
    fig.savefig(OUT / f"k20_n{str(nspc).replace('.', 'p')}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_summary(tz, pz, metrics):
    fig = plt.figure(figsize=(16.5 / 2.54, 12.5 / 2.54))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    a0 = fig.add_subplot(gs[0, :])
    a1 = fig.add_subplot(gs[1, 0])
    a2 = fig.add_subplot(gs[1, 1])
    # а) относительное отклонение среднего расхода (вход + выход)/2 на участке до колебаний
    for (case, nspc), col in zip(CASES, RAMP):
        m = metrics["cases"][case]
        pre = m["pre_oscillation"]
        tT = tz[f"{case}__t"]
        k = (tT >= pre["t_from"]) & (tT <= pre["t_to"])
        g = tT[k]
        GT = (tz[f"{case}__flow_in"][k] + tz[f"{case}__flow_out"][k]) / 2
        tP = pz[f"{case}__t"]
        GP = (np.interp(g, tP, pz[f"{case}__flow_in"]) + np.interp(g, tP, pz[f"{case}__flow_out"])) / 2
        a0.plot(g, 100 * (GP - GT) / GT, color=col, lw=1.1,
                label=r"$N_{\mathrm{SPC}}$ = " + num(nspc))
    a0.axhline(0.0, color="0.4", lw=0.6)
    a0.set_xlabel(r"$t$, с")
    a0.set_ylabel("Отклонение среднего\nрасхода, %")
    a0.set_xlim(0, 1700)
    a0.legend(loc="lower left", fontsize=10, ncol=3, handlelength=1.6, columnspacing=1.2)
    style(a0)
    a0.text(0.985, 0.94, "а)", transform=a0.transAxes, va="top", ha="right")
    # б), в) начало колебаний по критерию dN_TPC/dt = 0 (первый максимум N_TPC): значение N_TPC и момент.
    # Подписи осей и легенды — по-русски, без англицизмов (замечание от 03.10.2026).
    xs = np.array([n for _, n in CASES])
    for a, key, ylab, tag in [(a1, "ntpc", "$N_{\\mathrm{TPC}}$ в момент\nначала колебаний", "б)"),
                              (a2, "t", "Момент начала\nколебаний, с", "в)")]:
        yT = [metrics["cases"][c]["onset"]["tempa"]["full_record_first"][key] for c, _ in CASES]
        a.plot(xs, yT, "-s", color=C_TEMPA, ms=5, lw=0.9, label="ТЕМПА-СК")
        xp, yp, xb, yb = [], [], [], []
        for c, n in CASES:
            m = metrics["cases"][c]
            o = m["onset"]["pinn"]
            if o["oscillation_confirmed"] and o["reliable"]:
                xp.append(n)
                yp.append(o[key])
            elif key == "t":
                xb.append(n)
                yb.append(m["t_common_reliable_end"])
            elif c == "K20_N1p5":
                # начала колебаний нет на общем интервале; N_TPC PINN растёт монотонно,
                # значение в конце интервала — нижняя граница
                xb.append(n)
                yb.append(m["ntpc_at_common_end"]["pinn"])
        a.plot(xp, yp, "o", color=C_PINN, ms=6, label="PINN")
        if xb:
            a.plot(xb, yb, "^", mfc="white", mec=C_PINN, mew=1.1, ms=6.5,
                   label="PINN: колебаний нет\nдо конца общего интервала")
        a.set_xlabel(r"$N_{\mathrm{SPC}}$")
        a.set_ylabel(ylab)
        style(a)
        a.set_xticks(xs)
        a.set_xticklabels([num(x) for x in xs])
        a.text(0.03, 0.05, tag, transform=a.transAxes, va="bottom", ha="left")
    # Легенда — в свободном верхнем левом углу панели б): в панели в) она задевала линию ТЕМПА-СК.
    a1.legend(loc="upper left", fontsize=10, handlelength=1.6)
    fig.tight_layout(pad=0.4, w_pad=1.2, h_pad=0.8)
    fig.savefig(OUT / "k20_summary.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tz = np.load(DATA / "tempa_k20.npz")
    pz = np.load(DATA / "pinn_k20_blasius.npz")
    metrics = json.loads((DATA / "k20_metrics.json").read_text())
    for case, nspc in CASES:
        fig_case(tz, pz, metrics, case, nspc)
    fig_summary(tz, pz, metrics)


if __name__ == "__main__":
    main()
