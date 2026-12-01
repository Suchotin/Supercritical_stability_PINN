"""Рисунки главы 3: модель «Филоненко × Кириллов + камеры ±1» (решение той же полудискретной системы
численным интегрированием) и выполненные ранее расчёты по программе ТЕМПА-СК, восемь режимов.

Данные:
  work/chapter3/verification/tempa/data/tempa_series.npz — ряды ТЕМПА-СК из книг XLSX (verify_tempa.py);
  /Users/suchotin/pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004/integrator/FK_*.npz —
      решения интегратора на пакетах прогонов PINN (Radau IIA, rtol 1e-10, atol 1e-12, шаг ≤ 0,05 с);
  work/chapter3/verification/integrator/data/fk_integrator.json — начало колебаний и периоды
      (summarize_fk_integrator.py); data/fk_flow_protocol.json — средний расход по протоколу п. 2.1.2
      (fk_flow_protocol.py).
Запуск:  /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_fk.py
Результат: figures/chapter3/fk_flows.pdf, figures/chapter3/fk_summary.pdf.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "chapter3"
TEMPA = ROOT / "work/chapter3/verification/tempa/data/tempa_series.npz"
SUMMARY = ROOT / "work/chapter3/verification/integrator/data/fk_integrator.json"
PROTOCOL = ROOT / "work/chapter3/verification/integrator/data/fk_flow_protocol.json"
FK = Path("/Users/suchotin/pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004/integrator")
TAG = "n128_Radau_rtol1e-10_atol1e-12_ms0.05"
CASES = [("K20_N0p5", 20, 0.5), ("K20_N1p0", 20, 1.0), ("K20_N1p5", 20, 1.5), ("K20_N2p0", 20, 2.0),
         ("K20_N2p5", 20, 2.5), ("K10_N1p5", 10, 1.5), ("K05_N1p5", 5, 1.5), ("K02_N1p5", 2, 1.5)]
C_TEMPA, C_MODEL = "black", "#2a78d6"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "font.size": 10, "axes.linewidth": 0.8, "lines.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
})
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def style(ax):
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    ax.grid(color="0.85", lw=0.5)


def num(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


def load():
    tz = np.load(TEMPA)
    S = json.loads(SUMMARY.read_text())
    data = {}
    for key, kout, nspc in CASES:
        z = np.load(FK / f"FK_{key}_{TAG}.npz")
        data[key] = dict(kout=kout, nspc=nspc, tT=tz[f"{key}__t"], miT=tz[f"{key}__m_in"], moT=tz[f"{key}__m_out"],
                         tM=z["grid_tau"] + 2.0, miM=z["grid_mdot_in"], moM=z["grid_mdot_out"], s=S[key])
    return data


def title(d):
    return rf"$K_{{\mathrm{{out}}}}={d['kout']}$, $N_{{\mathrm{{SPC}}}}={num(d['nspc'])}$"


def fig_flows(data):
    fig, axes = plt.subplots(4, 2, figsize=(6.7, 8.6))
    for ax, (key, _, _), letter in zip(axes.ravel(), CASES, "абвгдежз"):
        d = data[key]
        s = d["s"]
        oT = s["onset_tempa"]["t"] if s["onset_tempa"] else None
        oM = s["onset"]["t"] if s["onset"] else None
        t_end = max(d["tT"][-1], d["tM"][-1])  # каждый ряд рисуется там, где он есть
        if oT or oM:
            t0 = min(x for x in (oT, oM) if x) - 120.0
            t1 = min(t_end, max(x for x in (oT, oM) if x) + 30.0)
        else:                                   # K_out = 2: колебаний нет — последние 600 с записи
            t0, t1 = t_end - 600.0, t_end
        kT = (d["tT"] >= t0) & (d["tT"] <= t1)
        kM = (d["tM"] >= t0) & (d["tM"] <= t1)
        ax.plot(d["tT"][kT], d["miT"][kT], color=C_TEMPA, label="ТЕМПА-СК")
        ax.plot(d["tM"][kM], d["miM"][kM], color=C_MODEL, label="модель")
        if oT:
            ax.axvline(oT, color=C_TEMPA, ls="--", lw=0.7)
        if oM:
            ax.axvline(oM, color=C_MODEL, ls="--", lw=0.7)
        ax.set_xlim(t0, t1)
        ax.set_title(f"{letter}) " + title(d), fontsize=10)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\dot m_{\mathrm{in}}$, кг/с")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$t$, с")
    axes[0, 0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fk_flows.pdf")
    plt.close(fig)


def fig_summary(data):
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.7))
    xs = np.arange(len(CASES))
    labels = [f"{kout}/{num(nspc)}" for _, kout, nspc in CASES]
    proto = json.loads(PROTOCOL.read_text())              # протокол п. 2.1.2: средний расход, с 20 с
    mean = [proto[k]["rel_of_means"] for k, _, _ in CASES]
    end = [proto[k]["e_end"] for k, _, _ in CASES]
    axes[0].bar(xs, mean, width=0.6, color=C_MODEL, label="среднее")
    axes[0].plot(xs, end, "D", color=C_TEMPA, ms=3.5, mfc="white", label="перед началом колебаний")
    axes[0].axhline(0.0, color="0.3", lw=0.6)
    axes[0].set_ylabel(r"$\varepsilon_{\dot m}$, %")
    ko, nT, nM, pT, pM = [], [], [], [], []
    for i, (key, _, _) in enumerate(CASES):
        s = data[key]["s"]
        if s["onset"] and s["onset_tempa"]:
            ko.append(i)
            nT.append(s["onset_tempa"]["ntpc"]); nM.append(s["onset"]["ntpc"])
            pT.append(s["period_tempa"]); pM.append(s["period"])
    axes[1].plot(ko, nT, "s", color=C_TEMPA, ms=4, label="ТЕМПА-СК")
    axes[1].plot(ko, nM, "o", color=C_MODEL, ms=4, mfc="none", label="модель")
    axes[1].set_ylabel(r"$N_{\mathrm{TPC}}(t_{\mathrm{on}})$")
    axes[1].legend(loc="upper left", fontsize=7.5)
    axes[2].plot(ko, pT, "s", color=C_TEMPA, ms=4)
    axes[2].plot(ko, pM, "o", color=C_MODEL, ms=4, mfc="none")
    axes[2].set_ylabel("Период, с")
    for ax, letter in zip(axes, "абв"):
        style(ax)
        ax.set_title(f"{letter})", fontsize=10, loc="left")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_xlim(-0.6, len(CASES) - 0.4)
        ax.set_xlabel(r"$K_{\mathrm{out}}/N_{\mathrm{SPC}}$")
    fig.tight_layout()
    fig.savefig(OUT / "fk_summary.pdf")
    plt.close(fig)


if __name__ == "__main__":
    data = load()
    fig_flows(data)
    fig_summary(data)
    print("ok:", OUT / "fk_flows.pdf", OUT / "fk_summary.pdf")
