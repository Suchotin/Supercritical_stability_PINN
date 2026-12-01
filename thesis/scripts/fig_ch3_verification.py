"""Рисунки п. 3.3 (верификация): метод изготовленных решений, сходимость среднего расхода и порога по сетке,
PINN против интегратора той же системы (принятые замыкающие соотношения), проверочные расчёты при постоянной мощности,
и начало колебаний первых расчётов PINN (трение Блазиуса) при разных длинах окон.

Данные (только чтение):
  work/chapter3/verification/report_fk/fig_data.json — выгрузка build_report.py (внутренний отчёт, 04.10.2026):
      MMS (K20/N2,0), средний расход и порог N_TPC,th на 61–512 КО (8 режимов), отклонения PINN от интегратора,
      опыты при постоянной мощности K20/N2,0 (1500 и 1760 с);
  work/chapter3/verification/tempa/data/pinn_series.npz — первые расчёты PINN (Блазиус), снимок 03.10.2026 18:27;
  Supercritical_stability_PINN/independent_integrator_v5_20261004/results/*.npz — интегратор (Блазиус).
Запуск:  /Users/suchotin/pinn/.venv/bin/python scripts/fig_ch3_verification.py
Результат: figures/chapter3/verification.pdf, fixed_power.pdf, pinn_onset.pdf.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
VER = ROOT / "work/chapter3/verification"
OUT = ROOT / "figures" / "chapter3"
sys.path.insert(0, str(VER / "tempa"))
sys.path.insert(0, str(VER / "integrator"))
import verify_tempa as vt  # noqa: E402
import compare_integrator as ci  # noqa: E402

C_INT, C_PINN = "black", "#2a78d6"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "font.size": 10, "axes.linewidth": 0.8, "lines.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
})
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def sci(v, _):
    if v <= 0:
        return ""
    e = int(np.floor(np.log10(v) + 1e-9))
    m = v / 10**e
    return rf"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else ""


FIGDATA = VER / "report_fk" / "fig_data.json"
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
LAB = {"K20_N0p5": "20; 0,5", "K20_N1p0": "20; 1,0", "K20_N1p5": "20; 1,5", "K20_N2p0": "20; 2,0",
       "K20_N2p5": "20; 2,5", "K10_N1p5": "10; 1,5", "K05_N1p5": "5; 1,5", "K02_N1p5": "2; 1,5"}
MK = dict(zip(CASES, "osD^v<>p"))
SHADE = dict(zip(CASES, plt.cm.Blues(np.linspace(0.4, 1.0, 5)).tolist() + [plt.cm.Greys(x) for x in (0.5, 0.7, 0.9)]))


def logx(ax, ns):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
    ax.set_xlabel(r"$N$")


def mms_panel(ax, F):
    pick = [("стационарное решение G, L2", r"$G$", "o"), ("стационарное решение h, L2", r"$h$", "s"),
            ("невязка массы, внутренние КО, L2", r"$R_{\mathrm{m}}$", "^"), ("интеграл импульса, L2", r"$R_{\mathrm{p}}$", "v")]
    for key, label, mk in pick:
        ax.plot(F["mms"][key]["N"], F["mms"][key]["err"], mk + "-", color="0.15", ms=3.5, mfc="white", lw=0.8, label=label)
    n = np.array([32, 512]); ax.plot(n, 0.6 * 32 / n * 1e-1, "--", color="0.5", lw=0.7)
    ax.text(150, 1.4e-2, "1:1", color="0.4", fontsize=8)
    logx(ax, [32, 64, 128, 256, 512])
    ax.set_ylabel("Ошибка")
    ax.set_ylim(2e-5, 0.3)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)


def conv_panel(ax, block, ylabel, ylim):
    for case in CASES:
        d = block.get(case)
        if not d or d["ext"] is None:
            continue
        ns = sorted(int(n) for n in d["vals"])
        v = np.array([d["vals"][str(n)] for n in ns])
        ax.plot(ns, 100 * np.abs(v / d["ext"] - 1), MK[case] + "-", color=SHADE[case], ms=3, mfc="white", lw=0.8,
                label=LAB[case])
    n = np.array([61, 512]); ax.plot(n, ylim[1] * 0.5 * 61 / n, "--", color="0.5", lw=0.7)
    logx(ax, [64, 128, 256, 512])
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def pinn_panel(ax, F):
    for r in F["pinn_dev"]:
        if r["run"] == "results":                       # первый запуск — в тексте и таблице
            continue
        ax.plot(r["t"], r["d"], color=SHADE[r["case"]], lw=0.7, label=LAB[r["case"]])
    ax.axhline(0, color="0.3", lw=0.5)
    ax.set_xlabel(r"$t$, с")
    ax.set_ylabel(r"$\delta\dot m_{\mathrm{in}}$, %")
    ax.set_ylim(-0.05, 0.08)
    ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
    ax.legend(fontsize=6, loc="upper center", ncol=4, handlelength=1.2, columnspacing=0.8)


def fig_verification(S):
    F = json.loads(FIGDATA.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.4))
    mms_panel(axes[0, 0], F)
    conv_panel(axes[0, 1], F["grid_mean"], r"$|\langle\dot m\rangle/\langle\dot m\rangle_\infty-1|$, %", (1e-3, 0.3))
    conv_panel(axes[1, 0], F["eig_ntpc"], r"$|N_{\mathrm{TPC,th}}/N_{\mathrm{TPC,th},\infty}-1|$, %", (0.01, 20))
    pinn_panel(axes[1, 1], F)
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, fontsize=6.5, handlelength=1.6, columnspacing=0.9,
               title=r"б, в: $K_{\mathrm{out}};\ N_{\mathrm{SPC}}$", title_fontsize=6.5)
    for ax, letter in zip(axes.ravel(), "абвг"):
        ax.set_title(f"{letter})", fontsize=10, loc="left")
        ax.grid(color="0.88", lw=0.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "verification.pdf")
    plt.close(fig)


def fig_fixed():
    F = json.loads(FIGDATA.read_text())["fixed"]
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.0))
    for row, tag in enumerate(["1500", "1760"]):
        d = F[tag]
        ax = axes[row, 0]
        ax.plot(d["int_tau"], d["int_mdot"], color=C_INT, label="интегратор")
        ax.plot(d["pinn_tr_t"], d["pinn_mdot"], color=C_PINN, ls="--", label="PINN")
        ax.set_xlabel(r"$\tau$, с"); ax.set_ylabel(r"$\dot m_{\mathrm{in}}$, кг/с")
        ax.set_xlim(0, 20)
        ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
        ax = axes[row, 1]
        ax.semilogy(d["int_tau"], d["int_absa"], color=C_INT, label="интегратор")
        ax.semilogy(d["pinn_t"], d["pinn_absa"], color=C_PINN, ls="--", label="PINN")
        tt = np.linspace(2.0, d["t1"], 20)
        b = d["int_fit"][1] + (d["int_fit"][0] - d["sigma"]) * 0.5 * (2.0 + d["t1"])   # прямая с наклоном σ через середину МНК-прямой
        ax.semilogy(tt, np.exp(d["sigma"] * tt + b), ":", color="0.4", lw=1.2, label=r"$e^{\sigma\tau}$")
        ax.set_xlabel(r"$\tau$, с"); ax.set_ylabel(r"$|a|$")
        ax.set_xlim(0, 20)
        ax.set_ylim(*((1e-8, 1.0) if tag == "1500" else (1e-2, 30.0)))
        ax.xaxis.set_major_formatter(comma)
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    axes[0, 1].legend(fontsize=7.5, loc="upper right")
    for ax, letter in zip(axes.ravel(), "абвг"):
        ax.set_title(f"{letter})", fontsize=10, loc="left")
        ax.grid(color="0.88", lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "fixed_power.pdf")
    plt.close(fig)


def fig_onset(S):
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.6))
    for ax, case, (t0, t1), letter in [(axes[0], "K20_N1p0", (1420, 1640), "а"), (axes[1], "K20_N1p5", (1060, 1200), "б")]:
        T = S[(case, "tempa")]
        I = ci.load_integrator(case, 128, T)
        P = S[(case, "blasius")]
        for X, col, lab in [(I, C_INT, "интегратор"), (P, C_PINN, "PINN")]:
            k = (X.t >= t0) & (X.t <= min(t1, X.t_end))
            ax.plot(X.t[k], X.m_in[k], color=col, label=lab)
        dT = ci.describe(T, None, ramp_logic=False)
        T_ref = dT["onset"]["step"] if dT["onset"] else None
        for X, col in [(I, C_INT), (P, C_PINN)]:
            d = ci.describe(X, T_ref)
            if d["onset"]:
                ax.axvline(d["onset"]["t"], color=col, ls="--", lw=0.7)
        ax.set_xlim(t0, t1)
        ax.set_title(f"{letter}) " + rf"$N_{{\mathrm{{SPC}}}}={ci.RNAME[case][1:].replace(',', '{,}')}$", fontsize=10)
        ax.set_xlabel(r"$t$, с")
        ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
        ax.grid(color="0.88", lw=0.5)
    axes[0].set_ylabel(r"$\dot m_{\mathrm{in}}$, кг/с")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "pinn_onset.pdf")
    plt.close(fig)


if __name__ == "__main__":
    S = vt.load_series()
    fig_verification(S)
    fig_fixed()
    fig_onset(S)
    print("ok:", OUT / "verification.pdf", OUT / "fixed_power.pdf", OUT / "pinn_onset.pdf")
