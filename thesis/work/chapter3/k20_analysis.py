"""Глава 3: данные и показатели сопоставления PINN (трение Блазиуса) с ТЕМПА-СК при K_out = 20.

Рабочий скрипт (не текст ВКР). Только чтение проекта и снимка; запись — в work/chapter3/data/.

Источники:
  * снимок принятых траекторий PINN с кластера cvh100, сделанный существующим скриптом проекта
    run_graphs_20261003_160324/fetch_snapshot.py (копия: data/raw/fetch_snapshot_used.py);
    архив data/raw/snapshot_20261003_1827.tar, распакованные файлы режимов K20/Блазиус —
    data/pinn_snapshot/<режим>/blasius/{trace.npz, quality.json, state.json, ...};
  * опорные расчёты по программе ТЕМПА-СК: XLSX проекта
    /Users/suchotin/pinn/Supercritical_stability_PINN/Churkin-Kout20-Nspc*-Transient-Water-Vertical.xlsx
    (Strict OOXML, читаются read_strict_xlsx.py проекта).

Ось времени — время ТЕМПА-СК t; для PINN t = tau + 2 с (run_cold.py:175, поле time_origin манифеста).
trace.npz: столбцы tau, расход на входе G_in*K_FLOW и на выходе G_out*K_FLOW, кг/с (run_cold.py:241-245).

Запуск:
    /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/k20_analysis.py
Результат: data/tempa_k20.npz, data/pinn_k20_blasius.npz, data/tempa_k20_local_maxima.json,
data/k20_metrics.json, data/provenance.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SNAP = DATA / "pinn_snapshot"
PROJ = Path("/Users/suchotin/pinn/Supercritical_stability_PINN")
sys.path.insert(0, str(PROJ))
from read_strict_xlsx import read_strict_xlsx  # noqa: E402

CASES = [("K20_N0p5", "0.5", 0.5), ("K20_N1p0", "1.0", 1.0), ("K20_N1p5", "1.5", 1.5),
         ("K20_N2p0", "2.0", 2.0), ("K20_N2p5", "2.5", 2.5)]
# Псевдокритические константы: те же, что в манифестах PINN (eos_metadata) и в книгах XLSX;
# столбец NTPC XLSX воспроизводится ими как BETA/CP*Power/Flow-in (проверка ниже).
BETA_PC, CP_PC = 0.1285075, 76444.66
T_SKIP = 20.0      # с: исключаем всплеск мощности 2-12 с и последующую подстройку расхода
GOOD_LOSS = 1e-7   # исходный допуск приёмки окна (adaptive_gate: initial_target)
SNAPSHOT_TAR = DATA / "raw" / "snapshot_20261003_1827.tar"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def xlsx_path(nspc: str) -> Path:
    return PROJ / f"Churkin-Kout20-Nspc{nspc}-Transient-Water-Vertical.xlsx"


# ----------------------------------------------------------------------------- данные
def read_tempa(nspc: str):
    df = read_strict_xlsx(xlsx_path(nspc))
    cols = ["Time [s]", "Flow-in [kg/s]", "Flow-out [kg/s]", "Power [W]", "NTPC"]
    arr = np.column_stack([df[c].astype(float).to_numpy() for c in cols])
    arr = arr[np.isfinite(arr).all(axis=1)]
    # Блок «Local maximums» в столбцах H-J книги (метка в столбце Pressure).
    side = df.iloc[:, 7:10].to_numpy(dtype=object)
    rows = [i for i, v in enumerate(side[:, 0]) if v == "Local maximums"]
    block = []
    if rows:
        i = rows[0] + 2  # следующая строка — заголовки Time [s] / Ntpc / Period [s]
        while i < len(side) and isinstance(side[i, 0], float):
            per = side[i, 2] if isinstance(side[i, 2], float) else None
            block.append(dict(t=side[i, 0], ntpc=side[i, 1], period_to_next=per))
            i += 1
    return arr, block


def read_pinn(case: str):
    folder = SNAP / case / "blasius"
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        trace = z["trace"].copy()
        physics_id = str(z["physics_id"])
    q = json.loads((folder / "quality.json").read_text())
    win = np.array([[r["t0"], r["t1"], r["checked_loss"],
                     np.nan if r["target"] is None else r["target"]] for r in q], float)
    return trace, win, physics_id


def build_data():
    tempa, pinn, maxima, prov = {}, {}, {}, {}
    index = json.loads((SNAP / "index.json").read_text())
    runs = {r["case_id"]: r for r in index["runs"] if r["variant"] == "blasius"}
    for case, nspc, _ in CASES:
        arr, block = read_tempa(nspc)
        for k, name in enumerate(["t", "flow_in", "flow_out", "power", "ntpc"]):
            tempa[f"{case}__{name}"] = arr[:, k]
        maxima[case] = block
        trace, win, physics_id = read_pinn(case)
        pinn[f"{case}__t"] = trace[:, 0] + 2.0
        pinn[f"{case}__flow_in"] = trace[:, 1]
        pinn[f"{case}__flow_out"] = trace[:, 2]
        for k, name in enumerate(["win_t0", "win_t1", "win_loss", "win_target"]):
            pinn[f"{case}__{name}"] = win[:, k]
        folder = SNAP / case / "blasius"
        run = runs[case]
        state = json.loads((folder / "state.json").read_text())
        manifest = json.loads((folder / "manifest.json").read_text())
        launch = json.loads((folder / "launch.json").read_text())
        policy = json.loads((folder / "acceptance_policy.json").read_text())
        assert sha256(folder / "trace.npz") == run["trace_sha256"], case
        xlsx_sha = sha256(xlsx_path(nspc))
        assert xlsx_sha == run["xlsx_sha256"] == manifest["source_signature"][xlsx_path(nspc).name], case
        assert physics_id == state["physics_id"] == manifest["physics_id"], case
        prov[case] = dict(
            cluster_bundle=f"/home/suchotin/pinn/Supercritical_stability_PINN/{run['bundle']}",
            cluster_output=run["actual_output"], runner=run["runner"], pid=run["pid"],
            alive_at_snapshot=run["alive"], state=run["state"], log=run["log"],
            physics_id=physics_id, active_friction_model=manifest["active_friction_model"],
            pressure_boundary=manifest["pressure_boundary"],
            reversible_coefficients=manifest["reversible_coefficients"],
            eos_model=manifest["eos_model"], viscosity_model=manifest["viscosity_model"],
            pressure_drop_Pa=manifest["pressure_drop_Pa"],
            nspc_effective=manifest.get("nspc_effective"),
            inlet_enthalpy_J_kg=manifest.get("inlet_enthalpy_J_kg"),
            source_signature=manifest["source_signature"],
            accepted_churkin_s=run["accepted_churkin_s"], windows=run["windows"],
            target_churkin_s=run["target_churkin_s"], current_target=run["current_target"],
            physical_failure=run["physical_failure"], max_checked_loss=run["max_checked_loss"],
            resumed_from_churkin_s=run["resumed_from_churkin_s"],
            launch_command=launch["command"], acceptance_policy=policy,
            trace_sha256=run["trace_sha256"],
            quality_sha256=sha256(folder / "quality.json"),
            xlsx=str(xlsx_path(nspc)), xlsx_sha256=xlsx_sha,
            xlsx_rows=int(len(arr)), xlsx_t_end=float(arr[-1, 0]),
        )
    np.savez_compressed(DATA / "tempa_k20.npz", **tempa)
    np.savez_compressed(DATA / "pinn_k20_blasius.npz", **pinn)
    (DATA / "tempa_k20_local_maxima.json").write_text(
        json.dumps(dict(note="Блок «Local maximums» книг XLSX (столбцы H-J): время, N_TPC, "
                         "интервал до следующего максимума", cases=maxima),
                   ensure_ascii=False, indent=1) + "\n")
    provenance = dict(
        snapshot_tar=str(SNAPSHOT_TAR), snapshot_tar_sha256=sha256(SNAPSHOT_TAR),
        snapshot_script=str(DATA / "raw" / "fetch_snapshot_used.py"),
        snapshot_script_sha256=sha256(DATA / "raw" / "fetch_snapshot_used.py"),
        snapshot_script_origin=str(PROJ / "run_graphs_20261003_160324" / "fetch_snapshot.py"),
        snapshot_captured_unix=index["captured_unix"], snapshot_finished_unix=index["finished_unix"],
        rollback_reports=dict(kirillov=index.get("earlier_kirillov_rollback"),
                              all_runs=index.get("all_runs_acceleration_rollback")),
        runs=prov,
    )
    (DATA / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=1) + "\n")


# ------------------------------------------------------------------------- показатели
def load():
    tz = np.load(DATA / "tempa_k20.npz")
    pz = np.load(DATA / "pinn_k20_blasius.npz")
    return tz, pz


def ntpc(power, flow_in):
    return BETA_PC / CP_PC * power / flow_in


def local_max(t, y, t_from, t_to):
    i = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    return i[(t[i] > t_from) & (t[i] <= t_to)]


def extrema(t, y, t_from, t_to, min_sep):
    """Чередующиеся локальные экстремумы y на [t_from, t_to]; соседние ближе min_sep сливаются."""
    k = (t >= t_from) & (t <= t_to)
    tt, yy = t[k], y[k]
    if len(tt) < 3:
        return []
    d = np.diff(yy)
    idx = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])) + 1
    out = []
    for i in idx:
        kind = "max" if d[i - 1] > 0 else "min"
        if out and out[-1][0] == kind:
            if (kind == "max" and yy[i] > out[-1][2]) or (kind == "min" and yy[i] < out[-1][2]):
                out[-1] = (kind, tt[i], yy[i])
            continue
        if out and tt[i] - out[-1][1] < min_sep:
            out.pop()  # пара экстремумов ближе min_sep — шум, удаляем обе точки
            continue
        out.append((kind, tt[i], yy[i]))
    return out


def regular_run(times, tol=0.25):
    """Начальная серия максимумов с регулярным шагом: каждый интервал в пределах ±tol от медианы
    первых трёх интервалов. Возвращает число максимумов в серии (не меньше 1)."""
    sp = np.diff(times)
    if len(sp) == 0:
        return len(times)
    ref = float(np.median(sp[:3]))
    n = 1
    for s in sp:
        if abs(s - ref) > tol * ref:
            break
        n += 1
    return n


def growth(ext):
    """Размахи полуциклов S_k между соседними экстремумами и скорость их роста (МНК по ln S)."""
    if len(ext) < 2:
        return None
    tk = np.array([(a[1] + b[1]) / 2 for a, b in zip(ext[:-1], ext[1:])])
    sk = np.array([abs(b[2] - a[2]) for a, b in zip(ext[:-1], ext[1:])])
    res = dict(n_half_cycles=int(len(sk)), t_first=float(tk[0]), t_last=float(tk[-1]),
               swing_first_kg_s=float(sk[0]), swing_last_kg_s=float(sk[-1]),
               swing_ratio_last_first=float(sk[-1] / sk[0]))
    if len(sk) >= 3:
        a = np.polyfit(tk, np.log(sk), 1)[0]
        res["growth_rate_1_s"] = float(a)
    return res


def moving_residual(t, y, t_from, t_to, period, dt=0.01):
    """Остаток после вычитания скользящего среднего на один период (амплитуда без тренда)."""
    g = np.arange(t_from - period, t_to + 1e-9, dt)
    g = g[(g >= t[0]) & (g <= t[-1])]
    v = np.interp(g, t, y)
    n = int(round(period / dt)) | 1
    m = np.convolve(v, np.ones(n) / n, mode="same")
    h = n // 2
    g, r = g[h:-h], (v - m)[h:-h]
    k = (g >= t_from) & (g <= t_to)
    return g[k], r[k]


def interval_stats(t, dev):
    """Средневзвешенное по времени (веса трапеций), среднеквадратичное, экстремумы."""
    tw = np.r_[(t[1] - t[0]) / 2, (t[2:] - t[:-2]) / 2, (t[-1] - t[-2]) / 2]
    mean = float(np.sum(dev * tw) / np.sum(tw))
    rms = float(np.sqrt(np.sum(dev ** 2 * tw) / np.sum(tw)))
    i, j = int(np.argmin(dev)), int(np.argmax(dev))
    return dict(mean=mean, rms=rms, min=float(dev[i]), t_min=float(t[i]),
                max=float(dev[j]), t_max=float(t[j]))


def metrics():
    tz, pz = load()
    blocks = json.loads((DATA / "tempa_k20_local_maxima.json").read_text())["cases"]
    out = dict(definitions=dict(
        time_axis="t — время ТЕМПА-СК; для PINN t = tau + 2 с",
        mean_flow="G = (m_in + m_out)/2, кг/с",
        ntpc="N_TPC = (beta_pc/Cp_pc)*Q(t)/m_in(t), beta_pc = 0.1285075 1/K, Cp_pc = 76444.66 Дж/(кг К); "
             "Q(t) — столбец Power XLSX с линейной интерполяцией (та же мощность, что в PINN)",
        onset="первый локальный максимум N_TPC(t) (dN_TPC/dt = 0) при t > 20 с на сетке выдачи ТЕМПА-СК "
              "(PINN интерполируется линейно на те же моменты); поиск только до конца общего интервала",
        common_interval="[2 с; t_c], t_c = min(конец записи ТЕМПА-СК, конец принятой истории PINN)",
        reliable_end="t_q — начало первого принятого окна PINN с невязкой > 1e-7 (дальше допуск ослаблен)",
        pre_oscillation="[20 с; t_pre], t_pre = min(онсет ТЕМПА-СК, первый формальный онсет PINN, t_c, t_q)",
        period="интервалы между соседними максимумами N_TPC (как столбец Period [s] блока Local maximums XLSX)",
        swing="S_k — размах полуцикла |m_in(t_k+1) - m_in(t_k)| между соседними экстремумами расхода на входе "
              "после онсета (сетка 0,1 с ТЕМПА-СК); скорость роста — МНК-наклон ln S_k по времени",
        residual="амплитуда остатка m_in минус скользящее среднее на один период (верхняя оценка колебаний, "
                 "когда экстремумов нет)"),
        cases={})
    for case, nspc, nspc_val in CASES:
        tT, fiT, foT = tz[f"{case}__t"], tz[f"{case}__flow_in"], tz[f"{case}__flow_out"]
        qT, nT_x = tz[f"{case}__power"], tz[f"{case}__ntpc"]
        tP, fiP, foP = pz[f"{case}__t"], pz[f"{case}__flow_in"], pz[f"{case}__flow_out"]
        w0, w1, wl = pz[f"{case}__win_t0"], pz[f"{case}__win_t1"], pz[f"{case}__win_loss"]
        res = dict(nspc=nspc_val)
        # --- проверка определения N_TPC по самой книге
        sel = (tT > 2.05) & (fiT > 0)
        nT = np.full_like(tT, np.nan)
        nT[sel] = ntpc(qT[sel], fiT[sel])
        res["ntpc_column_check_max_rel"] = float(np.nanmax(np.abs(nT[sel] / nT_x[sel] - 1)))
        # --- интервалы
        t_end_T, t_end_P = float(tT[-1]), float(tP[-1])
        t_c = min(t_end_T, t_end_P)
        bad = np.flatnonzero(wl > GOOD_LOSS * (1 + 1e-9))
        t_q = float(w0[bad[0]]) if len(bad) else t_end_P
        t_cq = min(t_c, t_q)
        res.update(t_end_tempa=t_end_T, t_end_pinn=t_end_P, t_common_end=t_c,
                   pinn_reached_tempa_end=bool(t_end_P >= t_end_T - 1e-6),
                   t_reliable_end=t_q, t_common_reliable_end=t_cq,
                   pinn_max_loss_on_common=float(wl[w0 < t_c].max()),
                   pinn_max_loss_on_common_reliable=float(wl[w0 < t_cq].max()),
                   pinn_windows_total=int(len(wl)),
                   pinn_windows_on_common=int((w0 < t_c).sum()))
        # --- общая сетка: моменты выдачи ТЕМПА-СК
        g = tT[(tT >= 2.0) & (tT <= t_c + 1e-9)]
        fiT_g, foT_g = np.interp(g, tT, fiT), np.interp(g, tT, foT)
        fiP_g, foP_g = np.interp(g, tP, fiP), np.interp(g, tP, foP)
        q_g = np.interp(g, tT, qT)
        nT_g, nP_g = ntpc(q_g, fiT_g), ntpc(q_g, fiP_g)
        # --- онсет по критерию ТЕМПА-СК
        iT_full = local_max(tT, np.where(np.isfinite(nT), nT, -np.inf), T_SKIP, t_end_T)
        iT = local_max(g, nT_g, T_SKIP, t_c)
        iP = local_max(g, nP_g, T_SKIP, t_c)
        nP_native = ntpc(np.interp(tP, tT, qT), fiP)
        iPn = local_max(tP, nP_native, T_SKIP, t_c)
        on = {}
        for name, tt, nn, ii in [("tempa", g, nT_g, iT), ("pinn", g, nP_g, iP)]:
            lst = [dict(t=float(tt[i]), ntpc=float(nn[i])) for i in ii]
            sp = np.diff([x["t"] for x in lst])
            on[name] = dict(
                within_common=bool(len(lst)), t=lst[0]["t"] if lst else None,
                ntpc=lst[0]["ntpc"] if lst else None, maxima=lst,
                spacings=[float(x) for x in sp],
                regular_first3=bool(len(sp) >= 2 and sp[:3].max() / sp[:3].min() <= 1.5),
            )
        on["tempa"]["full_record_first"] = dict(t=float(tT[iT_full[0]]), ntpc=float(nT[iT_full[0]])) \
            if len(iT_full) else None
        on["tempa"]["xlsx_block_first"] = blocks[case][0] if blocks[case] else None
        on["tempa"]["full_record_maxima"] = [dict(t=float(tT[i]), ntpc=float(nT[i])) for i in iT_full]
        bt = np.array([b["t"] for b in blocks[case]])
        on["tempa"]["full_record_matches_xlsx_block"] = bool(
            len(bt) == len(iT_full) and np.max(np.abs(bt - tT[iT_full])) < 1e-6)
        sp_full = np.diff(tT[iT_full])
        on["tempa"]["full_record_periods"] = [float(x) for x in sp_full]
        for name in ["tempa", "pinn"]:
            ts = [x["t"] for x in on[name]["maxima"]]
            on[name]["regular_run_count"] = int(regular_run(ts)) if ts else 0
        on["pinn"]["native_first"] = dict(t=float(tP[iPn[0]]), ntpc=float(nP_native[iPn[0]])) \
            if len(iPn) else None
        on["pinn"]["native_count"] = int(len(iPn))
        # Положение формальных максимумов PINN относительно стыков окон
        bounds = np.r_[w0, w1[-1]]
        on["pinn"]["dist_to_window_boundary_s"] = [float(np.min(np.abs(bounds - x["t"])))
                                                    for x in on["pinn"]["maxima"][:8]]
        on["pinn"]["window_length_at_maxima_s"] = [
            float(w1[np.searchsorted(w1, x["t"])] - w0[np.searchsorted(w1, x["t"])])
            for x in on["pinn"]["maxima"][:8]]
        on["pinn"]["reliable"] = bool(on["pinn"]["t"] is not None and on["pinn"]["t"] <= t_q)
        for name in ["tempa", "pinn"]:
            n_all, n_run = len(on[name]["maxima"]), on[name]["regular_run_count"]
            # Колебание подтверждено: не менее трёх максимумов с регулярным шагом либо
            # регулярная серия (>= 2 максимумов), которую прерывает только конец интервала.
            on[name]["oscillation_confirmed"] = bool(n_run >= 3 or (n_run >= 2 and n_run == n_all))
        res["onset"] = on
        res["ntpc_at_common_end"] = dict(tempa=float(nT_g[-1]), pinn=float(nP_g[-1]), t=float(g[-1]))
        if on["tempa"]["full_record_first"]:
            tf = on["tempa"]["full_record_first"]["t"]
            if tf <= t_c:
                res["pinn_ntpc_at_tempa_onset"] = float(np.interp(tf, g, nP_g))
        # --- участок до колебаний
        cand = [t_c, t_q]
        if on["tempa"]["t"] is not None:
            cand.append(on["tempa"]["t"])
        if on["pinn"]["t"] is not None:
            cand.append(on["pinn"]["t"])
        t_pre = min(cand)
        k = (g >= T_SKIP) & (g <= t_pre)
        gk = g[k]
        GT, GP = (fiT_g[k] + foT_g[k]) / 2, (fiP_g[k] + foP_g[k]) / 2
        pre = dict(t_from=T_SKIP, t_to=float(t_pre), n_points=int(k.sum()))
        for lab, aT, aP in [("mean_flow", GT, GP), ("inlet", fiT_g[k], fiP_g[k]),
                            ("outlet", foT_g[k], foP_g[k])]:
            tw = np.r_[(gk[1] - gk[0]) / 2, (gk[2:] - gk[:-2]) / 2, (gk[-1] - gk[-2]) / 2]
            avgT = float(np.sum(aT * tw) / np.sum(tw))
            avgP = float(np.sum(aP * tw) / np.sum(tw))
            rel = interval_stats(gk, 100 * (aP - aT) / aT)
            ab = interval_stats(gk, aP - aT)
            pre[lab] = dict(time_avg_tempa=avgT, time_avg_pinn=avgP, time_avg_diff_abs=avgP - avgT,
                            time_avg_diff_rel_pct=100 * (avgP - avgT) / avgT,
                            inst_rel_pct=rel, inst_abs=ab,
                            at_end=dict(t=float(gk[-1]), tempa=float(aT[-1]), pinn=float(aP[-1]),
                                        rel_pct=float(100 * (aP[-1] - aT[-1]) / aT[-1])))
        at = {}
        for tt in [12.0, 20.0, 100.0, 500.0, 1000.0, 1400.0]:
            if T_SKIP <= tt <= t_pre or tt in (12.0, 20.0):
                gT = (np.interp(tt, tT, fiT) + np.interp(tt, tT, foT)) / 2
                gP = (np.interp(tt, tP, fiP) + np.interp(tt, tP, foP)) / 2
                at[f"{tt:g}"] = dict(tempa=float(gT), pinn=float(gP), rel_pct=float(100 * (gP - gT) / gT))
        pre["mean_flow_at"] = at
        # Момент, когда средний расход впервые опускается до заданного уровня (линейная интерполяция)
        cross = {}
        for lev in [0.07, 0.06, 0.05]:
            res_lev = {}
            for nm, aG in [("tempa", GT), ("pinn", GP)]:
                j = np.flatnonzero(aG <= lev)
                res_lev[nm] = None if not len(j) or j[0] == 0 else float(
                    np.interp(lev, [aG[j[0]], aG[j[0] - 1]], [gk[j[0]], gk[j[0] - 1]]))
            if res_lev["tempa"] is not None and res_lev["pinn"] is not None:
                res_lev["pinn_minus_tempa_s"] = res_lev["pinn"] - res_lev["tempa"]
            cross[f"{lev:g}"] = res_lev
        pre["mean_flow_level_crossing"] = cross
        # холодный расход в момент t = 2 с (начало нагрева)
        pre["cold_t2"] = dict(tempa_in=float(np.interp(2.0, tT, fiT)), pinn_in=float(fiP[0]),
                              rel_pct=float(100 * (fiP[0] / np.interp(2.0, tT, fiT) - 1)))
        res["pre_oscillation"] = pre
        # --- период и рост амплитуды на общем интервале (до t_cq для PINN)
        osc = {}
        for name, tt_, ff, oo, t_to in [("tempa", g, fiT_g, on["tempa"], t_c),
                                        ("pinn", g, fiP_g, on["pinn"], t_cq)]:
            d = dict(oscillation_confirmed=oo["oscillation_confirmed"])
            mx = [x for x in oo["maxima"][:oo["regular_run_count"]] if x["t"] <= t_to]
            if not oo["oscillation_confirmed"]:
                mx = mx[:1]  # онсет не подтверждён: период и рост не определяем
            sp = np.diff([x["t"] for x in mx])
            if len(sp):
                d["periods"] = [float(x) for x in sp]
                d["period_first"] = float(sp[0])
                d["period_mean"] = float(sp.mean())
                d["period_min"], d["period_max"] = float(sp.min()), float(sp.max())
                d["n_periods"] = int(len(sp))
            if mx and (oo["oscillation_confirmed"] or name == "tempa"):
                T_est = float(sp.mean()) if len(sp) else None
                min_sep = 0.3 * T_est if T_est else 0.5
                t_hi = min(t_to, mx[-1]["t"] + 0.5 * T_est) if T_est else t_to
                ext = extrema(tt_, ff, mx[0]["t"] - (T_est or 2.0), t_hi, min_sep)
                d["extrema"] = [dict(kind=a, t=float(b), m=float(c)) for a, b, c in ext]
                mins = [e[1] for e in ext if e[0] == "min"]
                if len(mins) >= 2:
                    d["period_from_inlet_minima_mean"] = float(np.mean(np.diff(mins)))
                gr = growth(ext)
                if gr:
                    if T_est and "growth_rate_1_s" in gr:
                        gr["growth_per_period"] = float(np.exp(gr["growth_rate_1_s"] * T_est))
                    d["growth"] = gr
            osc[name] = d
        # верхняя оценка колебаний для расчёта без онсета на общем интервале
        ref_T = None
        for nm in ["tempa", "pinn"]:
            if "period_mean" in osc[nm] and osc[nm]["oscillation_confirmed"]:
                ref_T = osc[nm]["period_mean"]
                break
        if ref_T is None and blocks[case]:
            ref_T = float(blocks[case][0]["period_to_next"])
        osc["reference_period_for_residual"] = ref_T
        for nm, tt0, ff0, t_to in [("tempa", tT, fiT, t_c), ("pinn", tP, fiP, t_cq)]:
            lo = max(T_SKIP + ref_T, t_to - 5 * ref_T)
            gr_, rr = moving_residual(tt0, ff0, lo, t_to - ref_T / 2, ref_T)
            osc[nm]["residual_last5T"] = dict(t_from=float(lo), t_to=float(t_to - ref_T / 2),
                                             max_abs_kg_s=float(np.abs(rr).max()) if len(rr) else None)
        res["oscillations"] = osc
        out["cases"][case] = res
    (DATA / "k20_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return out


def main():
    if "--metrics-only" not in sys.argv:
        build_data()
    out = metrics()
    for case, r in out["cases"].items():
        o = r["onset"]
        print(case, "t_c=%.2f t_q=%.2f reached=%s" % (r["t_common_end"], r["t_reliable_end"],
                                                         r["pinn_reached_tempa_end"]),
              "onset T:", o["tempa"]["t"], o["tempa"]["ntpc"], "P:", o["pinn"]["t"], o["pinn"]["ntpc"])


if __name__ == "__main__":
    main()
