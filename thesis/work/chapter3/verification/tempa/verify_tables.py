"""Таблицы (CSV и Markdown) по data/metrics.json — вызывается из verify_tempa.py.

CSV — десятичная точка, без округления сверх 6 значащих; Markdown — десятичная запятая, как в отчёте.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
VN = {"blasius": "PINN-Б", "kirillov": "PINN-К"}
RNAME = {"K20_N0p5": "K20/N0,5", "K20_N1p0": "K20/N1,0", "K20_N1p5": "K20/N1,5", "K20_N2p0": "K20/N2,0",
         "K20_N2p5": "K20/N2,5", "K10_N1p5": "K10/N1,5", "K05_N1p5": "K05/N1,5", "K02_N1p5": "K02/N1,5"}


def c(x, nd=3, sign=False):
    """Число с десятичной запятой; None -> «—»."""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def e(x, nd=1):
    if x is None:
        return "—"
    if x == 0:
        return "0"
    s = f"{x:.{nd}e}"
    m, p = s.split("e")
    return f"{m.replace('.', ',')}·10^{int(p)}"


def write(name, header, rows_csv, rows_md, note=None):
    TABLES.mkdir(exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows_csv)
    md = []
    if note:
        md.append(note)
        md.append("")
    md.append("| " + " | ".join(rows_md[0]) + " |")
    md.append("|" + "---|" * len(rows_md[0]))
    for r in rows_md[1:]:
        md.append("| " + " | ".join(r) + " |")
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n")


def bound_or_value(d):
    """(значение, это_нижняя_граница, момент) для порога расчёта PINN по рампе."""
    if d.get("onset_ramp"):
        return d["onset_ramp"]["ntpc"], False, d["onset_ramp"]["t"]
    b = d.get("ramp_bound")
    return b["ntpc"], True, b["t"]


def table_histories(res):
    hdr = ["regime", "calc", "accepted_to_s", "reliable_to_s", "windows", "max_loss_used", "n_formal_maxima"]
    rc, rm = [], [["Режим", "Расчёт", "Принято до, с", "Надёжная часть (L ≤ 1·10⁻⁷) до, с", "Окон",
                   "Наибольшая невязка в надёжной части", "Формальных максимумов N_TPC в надёжной части"]]
    for key, R in res["regimes"].items():
        for v, d in R["pinn"].items():
            rc.append([key, v, d["t_accepted"], d["t_reliable_end"], d["n_windows"], d["max_loss_used"],
                       d["n_formal_maxima"]])
            rm.append([RNAME[key], VN[v], c(d["t_accepted"], 2), c(d["t_reliable_end"], 2), str(d["n_windows"]),
                       e(d["max_loss_used"], 2), str(d["n_formal_maxima"])])
    write("histories", hdr, rc, rm)


def table_threshold(res):
    hdr = ["regime", "kout", "nspc", "calc", "raw_first_max_t", "raw_first_max_ntpc", "onset_t", "onset_ntpc",
           "onset_under_held_power", "is_lower_bound", "bound_t", "tempa_t", "tempa_ntpc", "dN", "dN_rel_pct",
           "dt_s", "amp_at_onset"]
    rc = []
    rm = [["Режим", "Расчёт", "Формальный первый максимум N_TPC: t, с; N_TPC",
           "Начало колебаний по рампе: t, с; N_TPC*", "Удержание мощности после конца книги: t, с; N_TPC",
           "ТЕМПА-СК: t, с; N_TPC*", "ΔN_TPC* = PINN − ТЕМПА-СК", "δ, %", "Δt, с",
           "Амплитуда в момент начала, доля среднего"]]
    for key, R in res["regimes"].items():
        T = R["tempa"]
        to = T["onset"]
        if to:
            tT, nT = to["t"], to["ntpc"]
            t_cell = f"{c(tT, 1)}; {c(nT, 3)}"
        else:
            tT, nT = None, None
            t_cell = f"нет до {c(T['t_end'], 1)}: > {c(T['ntpc_end'], 3)}"
        rc.append([key, R["kout"], R["nspc"], "tempa", tT, nT, tT, nT, False, to is None,
                   None if to else T["t_end"], tT, nT, None, None, None, T.get("a_max_before_onset")])
        rm.append([RNAME[key], "ТЕМПА-СК", "—" if not T["onset_raw"] else f"{c(T['onset_raw']['t'], 1)}; "
                   f"{c(T['onset_raw']['ntpc'], 3)}", t_cell, "—", t_cell, "—", "—", "—",
                   e(T.get("amplitude_at_onset"), 1) if to else "—"])
        for v, d in R["pinn"].items():
            val, is_b, tb = bound_or_value(d)
            raw = d["onset_raw"]
            held = d["onset"] if (d["onset"] and not d.get("onset_ramp")) else None
            dN = val - nT if nT is not None else None
            rel = 100 * dN / nT if nT is not None else None
            dt = (tb - tT) if (tT is not None) else None
            rc.append([key, R["kout"], R["nspc"], v, raw["t"] if raw else None, raw["ntpc"] if raw else None,
                       None if is_b else tb, val, bool(held), is_b, tb if is_b else None, tT, nT, dN, rel, dt,
                       d.get("amplitude_at_onset")])
            pre = "> " if is_b else ""
            cell = (f"нет до {c(tb, 1)}: > {c(val, 3)}" if is_b else f"{c(tb, 1)}; {c(val, 3)}")
            hcell = f"{c(held['t'], 1)}; {c(held['ntpc'], 3)}" if held else "—"
            rm.append([RNAME[key], VN[v], "—" if not raw else f"{c(raw['t'], 1)}; {c(raw['ntpc'], 3)}", cell, hcell,
                       t_cell if to else "—",
                       "—" if dN is None else pre + c(dN, 3, sign=True),
                       "—" if rel is None else pre + c(rel, 1, sign=True),
                       "—" if dt is None else pre + c(dt, 1, sign=True),
                       e(d.get("amplitude_at_onset"), 1) if d.get("onset") and not is_b else "—"])
    write("threshold", hdr, rc, rm)


def table_onset_amp(res):
    fs = res["settings"]["F_LIST"]
    hdr = ["regime", "calc", "f", "reached", "t", "ntpc", "t_bound", "ntpc_bound", "tempa_ntpc", "dN", "dN_rel_pct",
           "dt_s", "a_max_before_onset"]
    rc = []
    rm = [["Режим", "Расчёт", "Наибольшая амплитуда до начала колебаний (шум), доля"] +
          [f"f = {c(100 * f, 1)} %: t, с; N_TPC" for f in fs] + ["Первый максимум N_TPC: t, с; N_TPC"]]
    dev = [["Режим", "Расчёт"] + [f"f = {c(100 * f, 1)} %: ΔN_TPC; δ, %; Δt, с" for f in fs] +
           ["Первый максимум: ΔN_TPC; δ, %"]]
    for key, R in res["regimes"].items():
        T = R["tempa"]
        for who, d in [("tempa", T)] + list(R["pinn"].items()):
            row = [RNAME[key], "ТЕМПА-СК" if who == "tempa" else VN[who], e(d["a_max_before_onset"], 1)]
            drow = [RNAME[key], VN.get(who, "ТЕМПА-СК")]
            for f in fs:
                o = d["onset_amp"][f"{f:g}"]
                oT = T["onset_amp"][f"{f:g}"]
                if o["reached"]:
                    row.append(f"{c(o['t'], 1)}; {c(o['ntpc'], 3)}")
                else:
                    row.append(f"> {c(o['t_bound'], 1)}; > {c(o['ntpc_bound'], 3)}")
                dn = rel = dt = None
                if who != "tempa" and oT["reached"]:
                    nv = o["ntpc"] if o["reached"] else o["ntpc_bound"]
                    tv = o["t"] if o["reached"] else o["t_bound"]
                    dn = nv - oT["ntpc"]
                    rel = 100 * dn / oT["ntpc"]
                    dt = tv - oT["t"]
                    pre = "" if o["reached"] else "> "
                    drow.append(f"{pre}{c(dn, 3, True)}; {pre}{c(rel, 1, True)}; {pre}{c(dt, 1, True)}")
                elif who != "tempa":
                    drow.append("—")
                rc.append([key, who, f, o["reached"], o.get("t"), o.get("ntpc"), o.get("t_bound"), o.get("ntpc_bound"),
                           oT.get("ntpc"), dn, rel, dt, d["a_max_before_onset"]])
            on = d.get("onset")
            row.append("—" if not on else f"{c(on['t'], 1)}; {c(on['ntpc'], 3)}")
            rm.append(row)
            if who != "tempa":
                val, is_b, tb = bound_or_value(d)
                if T["onset"]:
                    dn = val - T["onset"]["ntpc"]
                    pre = "> " if is_b else ""
                    drow.append(f"{pre}{c(dn, 3, True)}; {pre}{c(100 * dn / T['onset']['ntpc'], 1, True)}")
                else:
                    drow.append("—")
                dev.append(drow)
    write("onset_amplitude", hdr, rc, rm)
    TABLES.joinpath("onset_amplitude_dev.md").write_text(
        "\n".join(["| " + " | ".join(dev[0]) + " |", "|" + "---|" * len(dev[0])] +
                  ["| " + " | ".join(r) + " |" for r in dev[1:]]) + "\n")


def table_period(res):
    hdr = ["regime", "calc", "ntpc_at_onset", "T_first", "T_mean3", "T_minima_mean3", "T_record_mean", "fig14",
           "dT_mean3", "dT_rel_pct", "dT_vs_fig14_pct", "tau_tr", "ratio_tau_T", "fig15", "phase_3cycles_s",
           "phase_3cycles_deg"]
    rc = []
    rm = [["Режим", "Расчёт", "N_TPC в начале колебаний", "Первый интервал, с", "Среднее трёх первых, с",
           "Контроль по минимумам ṁ_in, с", "ТЕМПА-СК по всей записи / рис. 14, с", "ΔT, с (δ, %) к ТЕМПА-СК",
           "δ к рис. 14, %", "τ_пр, с", "τ_пр/T (рис. 15)", "Фаза после трёх циклов, с (°)"]]
    for key, R in res["regimes"].items():
        T = R["tempa"]
        if not T.get("onset"):
            continue
        pT = T["period"]
        f14, f15 = T.get("fig14_period"), T.get("fig15_ratio")
        for who, d in [("tempa", T)] + list(R["pinn"].items()):
            if not d.get("onset"):
                continue
            p, tr = d["period"], d["transit"]
            dT = rel = d14 = ph = phd = None
            if who != "tempa":
                dT = p["mean3"] - pT["mean3"]
                rel = 100 * dT / pT["mean3"]
                d14 = 100 * (p["mean3"] / f14 - 1) if f14 else None
                n = min(len(p["intervals"]), len(pT["intervals"]), 3)
                ph = sum(p["intervals"][:n]) - sum(pT["intervals"][:n])
                phd = 360 * ph / pT["mean3"]
            rc.append([key, who, d["onset"]["ntpc"], p["first"], p["mean3"], p["minima_mean3"],
                       T.get("period_all_mean") if who == "tempa" else None, f14, dT, rel, d14, tr["tau"],
                       tr["ratio_mean3"], f15, ph, phd])
            held = " (удерж.)" if (who != "tempa" and not d.get("onset_ramp")) else ""
            rm.append([RNAME[key], ("ТЕМПА-СК" if who == "tempa" else VN[who]) + held, c(d["onset"]["ntpc"], 3),
                       c(p["first"], 2), c(p["mean3"], 2) + ("" if p["n"] >= 3 else f" (n = {p['n']})"),
                       c(p["minima_mean3"], 2),
                       (f"{c(T.get('period_all_mean'), 2)} / {c(f14, 2)}" if who == "tempa" else "—"),
                       "—" if dT is None else f"{c(dT, 2, True)} ({c(rel, 1, True)})",
                       "—" if d14 is None else c(d14, 1, True), c(tr["tau"], 2),
                       c(tr["ratio_mean3"], 3) + (f" ({c(f15, 3)})" if who == "tempa" and f15 else ""),
                       "—" if ph is None else f"{c(ph, 2, True)} ({c(phd, 0, True)})"])
    write("period", hdr, rc, rm)


def table_increment(res):
    hdr = ["regime", "calc", "enough_3_cycles", "alpha_3cyc", "gain_per_period", "per_period", "alpha_at_1pct",
           "d_alpha_vs_tempa"]
    rc = []
    rm = [["Режим", "Расчёт", "Окно, с", "α на трёх первых периодах, 1/с", "Рост за период",
           "α по периодам, 1/с", "α на трёх периодах до амплитуды 1 %, 1/с", "Δα к ТЕМПА-СК, 1/с"]]
    for key, R in res["regimes"].items():
        T = R["tempa"]
        if not T.get("onset"):
            continue
        aT = T["increment"].get("alpha")
        for who, d in [("tempa", T)] + list(R["pinn"].items()):
            if not d.get("onset"):
                continue
            inc = d["increment"]
            ok = inc["enough"] and "alpha" in inc
            a = inc.get("alpha") if ok else None
            a1 = d.get("increment_at_main", {}).get("alpha") if d.get("increment_at_main", {}).get("enough") else None
            da = (a - aT) if (who != "tempa" and a is not None and aT is not None) else None
            rc.append([key, who, ok, a, inc.get("gain_per_period") if ok else None,
                       ";".join(f"{x:.4f}" for x in inc.get("per_period", [])) if ok else "", a1, da])
            held = " (удерж.)" if (who != "tempa" and not d.get("onset_ramp")) else ""
            rm.append([RNAME[key], ("ТЕМПА-СК" if who == "tempa" else VN[who]) + held,
                       f"{c(inc['window'][0], 1)}–{c(inc['window'][1], 1)}",
                       c(a, 3) if ok else f"нет трёх циклов ({inc['n_half_cycles']} полуцикла)",
                       c(inc.get("gain_per_period"), 2) if ok else "—",
                       "; ".join(c(x, 3) for x in inc.get("per_period", [])) if ok else "—",
                       c(a1, 3), "—" if da is None else c(da, 3, True)])
    write("increment", hdr, rc, rm)


def table_mean_flow(res):
    hdr = ["regime", "calc", "t_from", "t_to", "side", "mean_tempa_kg_s", "mean_pinn_kg_s", "rel_mean_pct",
           "rel_std_pct", "rel_maxabs_pct", "t_rel_maxabs", "abs_mean_g_s", "abs_std_g_s", "abs_maxabs_g_s",
           "t_abs_maxabs", "rel_at_end_pct", "cold_t2_rel_pct", "rel_mean_from20_pct", "rel_maxabs_from20_pct"]
    rc = []
    rm = [["Режим", "Расчёт", "Участок, с", "Сторона", "⟨ṁ⟩ ТЕМПА-СК / PINN, кг/с", "δ: среднее; СКО; макс. |δ| (t, с), %",
           "Δ: среднее; СКО; макс. |Δ|, г/с", "δ в конце участка, %"]]
    for key, R in res["regimes"].items():
        for v, d in R["pinn"].items():
            mf, m20 = d["mean_flow"], d["mean_flow_from20"]
            for side, sname in [("inlet", "вход"), ("outlet", "выход")]:
                s = mf[side]
                r, a = s["rel_pct"], s["abs_g_s"]
                rc.append([key, v, mf["t_from"], mf["t_to"], side, s["mean_tempa"], s["mean_pinn"], r["mean"], r["std"],
                           r["maxabs"], r["t_maxabs"], a["mean"], a["std"], a["maxabs"], a["t_maxabs"],
                           s["at_end"]["rel_pct"], mf["cold_t2_rel_pct"], m20[side]["rel_pct"]["mean"],
                           m20[side]["rel_pct"]["maxabs"]])
                rm.append([RNAME[key], VN[v], f"{c(mf['t_from'], 1)}–{c(mf['t_to'], 1)}", sname,
                           f"{c(s['mean_tempa'], 5)} / {c(s['mean_pinn'], 5)}",
                           f"{c(r['mean'], 2, True)}; {c(r['std'], 2)}; {c(r['maxabs'], 2, True)} ({c(r['t_maxabs'], 1)})",
                           f"{c(a['mean'], 3, True)}; {c(a['std'], 3)}; {c(a['maxabs'], 3, True)}",
                           c(s["at_end"]["rel_pct"], 2, True)])
    write("mean_flow", hdr, rc, rm)


def table_friction(res):
    hdr = ["regime", "t_from", "t_to", "side", "KB_rel_mean_pct", "KB_rel_std_pct", "KB_rel_maxabs_pct",
           "B_vs_tempa_mean_pct", "K_vs_tempa_mean_pct", "B_threshold", "B_is_bound", "K_threshold", "K_is_bound",
           "tempa_threshold"]
    rc = []
    rm = [["Режим", "Общий участок Б и К, с", "ṁ_К/ṁ_Б − 1 (вход): среднее; СКО; макс., %",
           "δ к ТЕМПА-СК, вход: Б / К, %", "N_TPC* по рампе: Б / К / ТЕМПА-СК",
           "При удержании мощности: Б / К"]]
    for key, R in res["regimes"].items():
        fk = R["friction_KB"]
        B, K, T = R["pinn"]["blasius"], R["pinn"]["kirillov"], R["tempa"]
        vb, bb, tb = bound_or_value(B)
        vk, bk, tk = bound_or_value(K)
        nT = T["onset"]["ntpc"] if T["onset"] else None
        for side in ["inlet", "outlet"]:
            r = fk[side]["rel_pct"]
            rc.append([key, fk["t_from"], fk["t_to"], side, r["mean"], r["std"], r["maxabs"],
                       B["mean_flow"][side]["rel_pct"]["mean"], K["mean_flow"][side]["rel_pct"]["mean"],
                       vb, bb, vk, bk, nT])
        r = fk["inlet"]["rel_pct"]
        hb = B["onset"] if (B["onset"] and not B.get("onset_ramp")) else None
        hk = K["onset"] if (K["onset"] and not K.get("onset_ramp")) else None
        rm.append([RNAME[key], f"{c(fk['t_from'], 1)}–{c(fk['t_to'], 1)}",
                   f"{c(r['mean'], 2, True)}; {c(r['std'], 2)}; {c(r['maxabs'], 2, True)} ({c(r['t_maxabs'], 1)})",
                   f"{c(B['mean_flow']['inlet']['rel_pct']['mean'], 2, True)} / "
                   f"{c(K['mean_flow']['inlet']['rel_pct']['mean'], 2, True)}",
                   f"{'> ' if bb else ''}{c(vb, 3)} / {'> ' if bk else ''}{c(vk, 3)} / "
                   f"{c(nT, 3) if nT else '> ' + c(T['ntpc_end'], 3)}",
                   f"{'—' if not hb else c(hb['t'], 1) + ' с; ' + c(hb['ntpc'], 3)} / "
                   f"{'—' if not hk else c(hk['t'], 1) + ' с; ' + c(hk['ntpc'], 3)}"])
    write("friction", hdr, rc, rm)


def write_all(res=None):
    if res is None:
        res = json.loads((HERE / "data" / "metrics.json").read_text())
    table_histories(res)
    table_threshold(res)
    table_onset_amp(res)
    table_period(res)
    table_increment(res)
    table_mean_flow(res)
    table_friction(res)


if __name__ == "__main__":
    write_all()
