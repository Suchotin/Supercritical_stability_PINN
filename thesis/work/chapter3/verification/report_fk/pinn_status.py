"""Состояние расчётов PINN на рампе мощности (внутренний отчёт, не текст ВКР).

Рисунки (fig/):
  G_progress.png   — пройденное физическое время t против суммарного времени обучения по попыткам;
  G_deviation.png  — отклонение расхода на входе PINN от решения интегратора (128 КО), %;
  G_flows.png      — расход на входе на всём интервале: PINN (все расчёты), интегратор, ТЕМПА-СК.
Состояние каждого расчёта: «идёт», «медленно» (< 15 с физического времени в час по настенному времени между
снимком SNAP и текущими данными), «застрял» (последние 20 принятых окон короче 0,05 с), «завершён» (дошёл до конца
интервала), «остановлен» (расчёт
завершился с ошибкой). В журнале расчёта нет времени по окнам, поэтому ход обучения строится по сумме времени
попыток (без накладных расходов на проверку и запись).
Данные — data/ (sync_data.sh). Запуск: /Users/suchotin/pinn/.venv/bin/python -B pinn_status.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
import build_report as br  # noqa: E402

DATA, FIG = br.DATA, br.FIG
CASES, NAME = br.CASES, br.NAME
MAIN = {c: ("results_v2_fresh" if c in ("K20_N2p0", "K20_N2p5") else "results_v2") for c in CASES}
EXTRA = {c: [] for c in CASES}          # только расчёты с единой настройкой (указание автора)
# остановлены по решению автора 05.10.2026 14:36 МСК (SIGTERM; state.json в каталогах прогонов не меняется и остаётся
# «optimizing»): все уже в колебаниях после момента их возникновения у PINN, дальше окна мельчали
MANUAL_STOP = {"K20_N1p0": "05.10 14:36", "K20_N1p5": "05.10 14:36", "K10_N1p5": "05.10 14:36", "K05_N1p5": "05.10 14:36"}
COLOR = {"идёт": "#1a7f37", "медленно": "#b26b00", "застрял": "#c62828", "остановлен": "#c62828", "завершён": "#2a78d6", "остановлен автором": "#555555"}
# снимок 04.10.2026 18:15 МСК (таблица E_ramp отчёта той сборки; K10 — status.py в 17:30)
SNAP = {"K20_N0p5": ("18:15", 1538.1), "K20_N1p0": ("18:15", 1411.9), "K20_N1p5": ("18:15", 894.1),
        "K20_N2p0": ("18:15", 406.9), "K20_N2p5": ("18:15", 1283.3), "K10_N1p5": ("17:30", 12.4),
        "K05_N1p5": ("18:15", 280.8), "K02_N1p5": ("18:15", 1134.0)}


def load_run(case, sub):
    d = DATA/"pinn_ramp"/case/sub
    if not (d/"diagnostics.json").exists():
        return None
    diag = json.load(open(d/"diagnostics.json"))
    st = json.load(open(d/"state.json"))
    cum, prog = 0.0, [(0.0, 2.0)]
    lengths = []
    for x in diag:
        cum += float(x.get("seconds") or 0.0)
        if x.get("accepted"):
            prog.append((cum/3600.0, float(x["t1"]) + 2.0))
            lengths.append(float(x["t1"]) - float(x["t0"]))
    prog = np.array(prog)
    tr = np.load(d/"trace.npz")["trace"]
    tt, ii = np.unique(np.round(tr[:, 0] + 2.0, 9), return_index=True)
    # состояние: скорость по настенному времени между снимком SNAP и текущими данными
    h_now = prog[-1, 0]
    rate = None
    if sub == MAIN.get(case) and case in SNAP:
        hh, mm = map(int, SNAP[case][0].split(":"))
        snap = time.mktime(time.strptime(f"2026-10-04 {hh:02d}:{mm:02d}", "%Y-%m-%d %H:%M"))
        rate = (prog[-1, 1] - SNAP[case][1])/max((st.get("updated_unix", snap) - snap)/3600.0, 1e-9)
    if case in MANUAL_STOP and sub == MAIN.get(case):
        status = "остановлен автором"
    elif st.get("status") == "complete":
        status = "завершён"
    elif st.get("status") not in ("optimizing", "running"):
        status = "остановлен"
    elif len(lengths) >= 20 and max(lengths[-20:]) < 0.05:
        status = "застрял"
    elif rate is not None and rate < 15.0:
        status = "медленно"
    else:
        status = "идёт"
    return dict(prog=prog, t=tt, mi=tr[ii, 1], mo=tr[ii, 2], status=status, rate=rate, st=st,
                last_len=lengths[-1] if lengths else None, hours=h_now,
                updated=time.strftime("%d.%m %H:%M", time.localtime(st.get("updated_unix", 0))))


def markers(case):
    fk = json.load(open(br.VER/"integrator"/"data"/"fk_integrator.json")).get(case) or {}
    eig = json.load(open(DATA/"eigs"/f"FK_{case}.json"))["threshold"]
    return dict(t_th=eig["t"] if eig else None, t_int=(fk.get("onset") or {}).get("t"),
                t_tempa=(fk.get("onset_tempa") or {}).get("t"))


def pinn_onset(case, run):
    if run["t"][-1] < 25:
        return None
    X = br.series_from(case, run["t"], run["mi"], run["mo"], case)
    d = br.describe(case, X)
    return d["onset"]["t"] if d["onset"] else None


def main():
    runs = {c: load_run(c, MAIN[c]) for c in CASES}
    extra = {c: [(lab, load_run(c, sub)) for sub, lab in EXTRA.get(c, [])] for c in CASES}
    integ = {c: br.integ(c, 128) for c in CASES}
    mk = {c: markers(c) for c in CASES}
    on = {c: pinn_onset(c, runs[c]) for c in CASES}
    T = br.S
    # ---------- 1. ход обучения ----------
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), CASES):
        r = runs[c]
        ax.plot(r["prog"][:, 0], r["prog"][:, 1], color=COLOR[r["status"]], lw=1.6)
        for lab, rr in extra[c]:
            if rr is not None:
                ax.plot(rr["prog"][:, 0], rr["prog"][:, 1], color=COLOR[rr["status"]], lw=1,
                        ls="--" if lab == "первый запуск" else "-.")
        end = float(T[(c, "tempa")].t[-1])
        ax.axhline(end, color="0.5", lw=0.8, ls=":")
        ax.text(0.98, end, "конец ТЕМПА-СК ", ha="right", va="bottom", fontsize=6.5, color="0.4",
                transform=ax.get_yaxis_transform())
        if mk[c]["t_int"]:
            ax.axhline(mk[c]["t_int"], color="k", lw=0.8, ls=(0, (4, 2)))
            ax.text(0.98, mk[c]["t_int"], "колебания у интегратора ", ha="right", va="top", fontsize=6.5,
                    transform=ax.get_yaxis_transform())
        ax.set_ylim(0, end*1.08)
        ax.set_title(f"{NAME[c]} — {r['status']}", color=COLOR[r["status"]], fontsize=10, fontweight="bold")
        ax.set_xlabel("время обучения (сумма по попыткам), ч", fontsize=8)
        ax.set_ylabel("пройдено t, с", fontsize=8)
        info = [f"t = {r['prog'][-1, 1]:.0f} с, {r['rate']:.0f} с/ч с {SNAP[c][0]}",
                f"последнее окно {r['last_len']:.3g} с"]
        for lab, rr in extra[c]:
            if rr is not None:
                info.append(f"{lab}: {rr['status']} при {rr['prog'][-1, 1]:.0f} с")
        ax.text(0.98, 0.04, "\n".join(info), ha="right", va="bottom", fontsize=6.5, transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="white", ec="0.8"))
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COLOR["идёт"], lw=3), Line2D([], [], color=COLOR["медленно"], lw=3),
          Line2D([], [], color=COLOR["остановлен"], lw=3)]
    fig.legend(hs, ["идёт", "медленно (< 15 с/ч)", "остановлен или застрял (окна < 0,05 с)"],
               loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Ход расчётов PINN на рампе мощности (данные на " + max((r for r in runs.values() if r), key=lambda r: r["st"].get("updated_unix", 0))["updated"] + ")", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG/"G_progress.png", dpi=130); plt.close(fig)
    # ---------- 2. отклонение от интегратора ----------
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), CASES):
        r = runs[c]; ti, mii, _, _ = integ[c]
        g = np.arange(20.0, min(r["t"][-1], ti[-1]), 0.1)
        if len(g):
            ax.plot(g, 100*(np.interp(g, r["t"], r["mi"])/np.interp(g, ti, mii) - 1), color="#2a78d6", lw=0.6)
        for lab, rr in extra[c]:
            if rr is not None and lab != "первый запуск":
                g2 = np.arange(20.0, min(rr["t"][-1], ti[-1]), 0.1)
                ax.plot(g2, 100*(np.interp(g2, rr["t"], rr["mi"])/np.interp(g2, ti, mii) - 1), color="0.6", lw=0.5,
                        label=lab)
        for key, col in (("t_th", "#7b1fa2"), ("t_int", "k"), ("t_tempa", "0.55")):
            if mk[c][key]:
                ax.axvline(mk[c][key], color=col, lw=0.9, ls="--")
        if on[c]:
            ax.axvline(on[c], color="#c62828", lw=1.3)
            ax.text(on[c], 2.6, f" {on[c]:.0f} с", color="#c62828", fontsize=7, ha="right")
        ax.set_ylim(-3, 3)
        ax.set_title(f"{NAME[c]} — {r['status']}", color=COLOR[r["status"]], fontsize=10, fontweight="bold")
        ax.set_xlabel("t, с", fontsize=8); ax.set_ylabel("δṁ_in PINN − интегратор, %", fontsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="#2a78d6", lw=1),
          Line2D([], [], color="#7b1fa2", lw=1, ls="--"), Line2D([], [], color="k", lw=1, ls="--"),
          Line2D([], [], color="0.55", lw=1, ls="--"), Line2D([], [], color="#c62828", lw=1.3)]
    fig.legend(hs, ["PINN, единая настройка", "граница устойчивости модели",
                    "колебания у интегратора", "колебания у ТЕМПА-СК", "колебания PINN (подтверждённые)"],
               loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("Отклонение расхода на входе PINN от решения интегратора той же модели (128 КО)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG/"G_deviation.png", dpi=130); plt.close(fig)
    # ---------- 3. расход на входе на всём интервале: только PINN с единой настройкой ----------
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    for ax, c in zip(axes.ravel(), CASES):
        r = runs[c]; ti, mii, _, _ = integ[c]; Tt = T[(c, "tempa")]
        ax.plot(Tt.t, Tt.m_in, color="0.65", lw=0.7)
        ax.plot(ti, mii, color="k", lw=0.7)
        ax.plot(r["t"], r["mi"], color="#2a78d6", lw=1.3)
        ax.set_xlim(0, max(float(Tt.t[-1]), float(ti[-1]), float(r["t"][-1])) + 20)
        ax.set_title(f"{NAME[c]}: PINN до {r['t'][-1]:.0f} с", fontsize=10)
        ax.set_xlabel("t, с", fontsize=8); ax.set_ylabel("ṁ_in, кг/с", fontsize=8)
    hs = [Line2D([], [], color="#2a78d6", lw=1.3), Line2D([], [], color="k", lw=0.8), Line2D([], [], color="0.65", lw=0.8)]
    fig.legend(hs, ["PINN, единая настройка", "интегратор 128 КО", "ТЕМПА-СК"], loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Расход на входе в канал (данные на " + max((r for r in runs.values() if r), key=lambda r: r["st"].get("updated_unix", 0))["updated"] + ")", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG/"G_flows.png", dpi=130); plt.close(fig)
    # ---------- сводка ----------
    print("Режим | расчёт | состояние | пройдено t, с | с/ч (настенное время с снимка) | окно, с | колебания PINN | граница модели | интегратор | ТЕМПА-СК")
    for c in CASES:
        r = runs[c]
        print(f"{NAME[c]} | {MAIN[c]} | {r['status']} | {r['prog'][-1, 1]:.1f} | {r['rate']:.1f} | {r['last_len']:.3g} | "
              f"{on[c] if on[c] else '—'} | {mk[c]['t_th']} | {mk[c]['t_int']} | {mk[c]['t_tempa']}")
        for lab, rr in extra[c]:
            if rr is not None:
                print(f"   {lab}: {rr['status']}, t = {rr['prog'][-1, 1]:.1f} с, окно {rr['last_len']:.3g} с, "
                      f"{rr['st'].get('error') or ''}")


if __name__ == "__main__":
    main()
