"""Межрасчётная верификация PINN относительно выполненных ранее расчётов по программе ТЕМПА-СК.

Рабочий скрипт (не текст ВКР). Только чтение проекта, снимка и PDF; запись — в каталог этого скрипта
(data/, tables/). Ничего не обучает и ничего не запускает на кластере.

Источники:
  * 16 принятых траекторий PINN (8 режимов x {Блазиус, Кириллов}) из снимка 03.10.2026 18:27:43 МСК:
    work/chapter3/data/raw/snapshot_20261003_1827.tar (сделан fetch_snapshot.py проекта, см.
    work/chapter3/results-k20.md, разд. 2);
  * восемь книг XLSX ТЕМПА-СК проекта (Strict OOXML, read_strict_xlsx.py проекта);
  * S14 (PDF): маркеры рис. 14 и 15 (с. 17) считываются из векторной графики;
  * таблица IAPWS-95 при 25 МПа проекта (water25_iapws95.npz) — только для времени пролёта.

Запуск:
    /Users/suchotin/pinn/.venv/bin/python -B work/chapter3/verification/tempa/verify_tempa.py
Результат: data/*.npz, data/*.json, tables/*.csv, tables/*.md.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TABLES = HERE / "tables"
THESIS = HERE.parents[3]
PROJ = Path("/Users/suchotin/pinn/Supercritical_stability_PINN")
SNAP_TAR = THESIS / "work" / "chapter3" / "data" / "raw" / "snapshot_20261003_1827.tar"
S14_PDF = THESIS / "sources" / "S14_Churkin_TEMPA_SC_Benchmark.pdf"
EOS_NPZ = PROJ / "churkin_matrix_20260929" / "K20_N1p5" / "blasius" / "water25_iapws95.npz"
sys.path.insert(0, str(PROJ))
from read_strict_xlsx import read_strict_xlsx  # noqa: E402

# Режимы: ключ снимка, K_out, N_SPC, имя книги XLSX
REGIMES = [("K20_N0p5", 20, 0.5, "Churkin-Kout20-Nspc0.5-Transient-Water-Vertical.xlsx"),
           ("K20_N1p0", 20, 1.0, "Churkin-Kout20-Nspc1.0-Transient-Water-Vertical.xlsx"),
           ("K20_N1p5", 20, 1.5, "Churkin-Kout20-Nspc1.5-Transient-Water-Vertical.xlsx"),
           ("K20_N2p0", 20, 2.0, "Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx"),
           ("K20_N2p5", 20, 2.5, "Churkin-Kout20-Nspc2.5-Transient-Water-Vertical.xlsx"),
           ("K10_N1p5", 10, 1.5, "Churkin-Kout10-Nspc1.5-Transient-Water-Vertical.xlsx"),
           ("K05_N1p5", 5, 1.5, "Churkin-Kout05-Nspc1.5-Transient-Water-Vertical.xlsx"),
           ("K02_N1p5", 2, 1.5, "Churkin-Kout02-Nspc1.5-Transient-Water-Vertical.xlsx")]
VARIANTS = ["blasius", "kirillov"]
VNAME = {"blasius": "Б", "kirillov": "К"}

BETA_PC, CP_PC, H_PC = 0.1285075, 76444.66, 2152539.0   # те же, что в манифестах PINN и книгах XLSX
CNT = BETA_PC / CP_PC                                     # N_TPC = CNT*Q/m_in
L_CH, DH = 4.2672, 8.36e-3                                # ноутбук проекта, яч. 8, стр. 57-58
A_CH = np.pi * DH ** 2 / 4
T_SKIP = 20.0           # с: исключаем максимум N_TPC в конце набора мощности 2-12 с
GOOD_LOSS = 1e-7        # начальный допуск приёмки окна; «надёжная» история — до первого окна выше него
DT_GRID = 0.1           # с: сетка поиска максимумов PINN (шаг выдачи ТЕМПА-СК после 100 с)
REG_TOL = 0.25          # регулярность серии максимумов: |интервал - медиана| <= 25 %
F_CONFIRM = 1e-3        # подтверждение начала колебаний: амплитуда >= 0,1 % среднего уровня
F_LIST = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]   # доли для критерия «амплитуда > f * средний уровень»
F_MAIN = 1e-2
T_FALLBACK_K02 = 2.4    # с: период для оценки остатка K_out = 2 (там колебаний нет ни в одном расчёте)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes())


# ============================================================================ данные
def read_tempa(name: str):
    df = read_strict_xlsx(PROJ / name)
    cols = ["Time [s]", "Flow-in [kg/s]", "Flow-out [kg/s]", "Power [W]", "NTPC"]
    arr = np.column_stack([df[c].astype(float).to_numpy() for c in cols])
    arr = arr[np.isfinite(arr).all(axis=1)]
    h_in = float(df["h-in [J/(kgK)]"].iloc[0])
    side = df.iloc[:, 7:10].to_numpy(dtype=object)
    nspc_eff = None
    for i, v in enumerate(side[:, 0]):
        if v == "NSPC-effective":
            nspc_eff = float(side[i, 1])
    return arr, h_in, nspc_eff


def digitize_s14_fig14_15():
    """Значения маркеров рис. 14 (период) и 15 (T_trans/T), S14 PDF с. 17, по векторной графике.
    Оси: рис. 14 — деления y через 2 с от 0 до 10, x — N_SPC 0..3 через 0,5; рис. 15 — y от 0,2 до 0,7."""
    import pymupdf
    doc = pymupdf.open(S14_PDF)
    page = doc[16]
    drw = page.get_drawings()
    ticks_y, ticks_x, marks = [], [], []
    for d in drw:
        r = d["rect"]
        if d["type"] == "s" and r.height < 0.01 and 4.0 < r.width < 4.5:
            ticks_y.append(((r.x0 + r.x1) / 2, r.y0))
        elif d["type"] == "s" and r.width < 0.01 and 4.0 < r.height < 4.5:
            ticks_x.append((r.x0, (r.y0 + r.y1) / 2))
        elif d["type"] == "fs" and r.width < 5 and r.height < 5:
            marks.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, tuple(round(c, 2) for c in d["fill"])))
    out = {}
    for name, (ylo, yhi), vals in [("fig14", (0, 400), (0.0, 10.0)), ("fig15", (400, 700), (0.2, 0.7))]:
        ty = sorted(y for _, y in ticks_y if ylo < y < yhi)
        tx = sorted(x for x, y in ticks_x if ylo < y < yhi)
        y0, y1 = ty[-1], ty[0]                  # низ (vals[0]) и верх (vals[1]) оси
        x0, x1 = tx[0], tx[-1]                  # N_SPC = 0 и 3
        pts = []
        for x, y, fill in marks:
            if not (ylo < y < yhi) or x > 450.5 and abs(x - 457) < 3:   # маркеры легенды
                continue
            nspc = 3.0 * (x - x0) / (x1 - x0)
            val = vals[0] + (vals[1] - vals[0]) * (y0 - y) / (y0 - y1)
            kout = {(0.0, 0.0, 1.0): 20, (0.0, 1.0, 1.0): 10, (1.0, 0.5, 0.5): 5}[fill]
            pts.append(dict(kout=kout, nspc=round(nspc, 3), value=round(val, 4)))
        out[name] = sorted(pts, key=lambda p: (-p["kout"], p["nspc"]))
    out["note"] = ("Маркеры извлечены из векторной графики S14, PDF с. 17 (pymupdf); масштаб — по штрихам осей; "
                   "цвет маркера -> K_out: синий 20, голубой 10, розовый 5 (порядок легенды). "
                   "Как определены период и время пролёта, в документе не сказано.")
    return out


def build():
    DATA.mkdir(exist_ok=True)
    tempa, prov_t = {}, {}
    for key, kout, nspc, name in REGIMES:
        arr, h_in, nspc_eff = read_tempa(name)
        for j, col in enumerate(["t", "m_in", "m_out", "power", "ntpc_xlsx"]):
            tempa[f"{key}__{col}"] = arr[:, j]
        tempa[f"{key}__h_in"] = np.array(h_in)
        prov_t[key] = dict(xlsx=str(PROJ / name), sha256=sha256_file(PROJ / name), rows=int(len(arr)),
                           t_end=float(arr[-1, 0]), h_in_J_kg=h_in, nspc_effective=nspc_eff)
    pinn, prov_p = {}, {}
    with tarfile.open(SNAP_TAR) as tar:
        index = json.loads(tar.extractfile("index.json").read())
        runs = {(r["case_id"], r["variant"]): r for r in index["runs"]}
        for key, kout, nspc, name in REGIMES:
            for var in VARIANTS:
                base = f"{key}/{var}/"
                raw = tar.extractfile(base + "trace.npz").read()
                run = runs[(key, var)]
                assert sha256(raw) == run["trace_sha256"], (key, var)
                with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                    trace = z["trace"].copy()
                    physics_id = str(z["physics_id"])
                q = json.loads(tar.extractfile(base + "quality.json").read())
                man = json.loads(tar.extractfile(base + "manifest.json").read())
                launch = json.loads(tar.extractfile(base + "launch.json").read())
                assert man["source_signature"][name] == prov_t[key]["sha256"], (key, var)
                win = np.array([[r["t0"], r["t1"], r["checked_loss"],
                                 np.nan if r["target"] is None else r["target"]] for r in q], float)
                k = f"{key}__{var}"
                pinn[f"{k}__t"] = trace[:, 0] + 2.0          # время ТЕМПА-СК t = tau + 2 с
                pinn[f"{k}__m_in"] = trace[:, 1]
                pinn[f"{k}__m_out"] = trace[:, 2]
                pinn[f"{k}__win"] = win                        # t0, t1 (время ТЕМПА-СК), невязка, допуск
                h_in = man.get("inlet_enthalpy_J_kg")
                if h_in is None:                               # K20/N2,0: номинальный N_SPC = 2,0
                    h_in = H_PC - man.get("nspc_nominal", nspc) * CP_PC / BETA_PC
                pinn[f"{k}__h_in"] = np.array(float(h_in))
                prov_p[k] = dict(
                    physics_id=physics_id, friction=man["active_friction_model"],
                    friction_closure=man.get("friction_closure"), pressure_drop_Pa=man["pressure_drop_Pa"],
                    kin=man.get("kin"), kout=man.get("kout", kout), h_in_J_kg=float(h_in),
                    nspc_effective=man.get("nspc_effective"), state=run["state"],
                    physical_failure=run["physical_failure"], accepted_churkin_s=run["accepted_churkin_s"],
                    windows=run["windows"], current_target=run["current_target"],
                    max_checked_loss=run["max_checked_loss"], trace_sha256=run["trace_sha256"],
                    power_policy=launch.get("power_policy", man.get("power")),
                    initial_target=man["acceptance_policy"]["initial_target"],
                    cluster_output=run["actual_output"])
    np.savez_compressed(DATA / "tempa_series.npz", **tempa)
    np.savez_compressed(DATA / "pinn_series.npz", **pinn)
    fig = digitize_s14_fig14_15()
    (DATA / "s14_fig14_15.json").write_text(json.dumps(fig, ensure_ascii=False, indent=1) + "\n")
    prov = dict(snapshot_tar=str(SNAP_TAR), snapshot_tar_sha256=sha256_file(SNAP_TAR),
                snapshot_captured_unix=index["captured_unix"],
                snapshot_note="03.10.2026 18:27:43 МСК; окна, принятые позже, не используются",
                s14_pdf=str(S14_PDF), s14_pdf_sha256=sha256_file(S14_PDF),
                eos_table=str(EOS_NPZ), eos_table_sha256=sha256_file(EOS_NPZ),
                tempa=prov_t, pinn=prov_p)
    (DATA / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=1) + "\n")


# ======================================================================= инструменты
class EOS:
    """rho(h) при 25 МПа: кубический C2-сплайн rho*(h*) таблицы IAPWS-95 проекта (как physical_eos.py)."""

    def __init__(self, path=EOS_NPZ):
        with np.load(path, allow_pickle=False) as z:
            self.meta = json.loads(str(z["meta"]))
            self.hs, self.co = z["h_star"].copy(), z["rho_coeffs"].copy()

    def rho(self, h):
        m = self.meta
        x = m["beta_pc"] / m["Cp_pc"] * (np.asarray(h, float) - m["h_pc"])
        i = np.clip(np.searchsorted(self.hs, x, side="right") - 1, 0, len(self.hs) - 2)
        dx = x - self.hs[i]
        a, b, c, d = self.co[:, i]
        return m["rho_pc"] * (((a * dx + b) * dx + c) * dx + d)

    def transit_time(self, q_w, m_kg_s, h_in):
        """Квазистационарное время пролёта int_0^L dz/w = (A L / Q) int_{h_in}^{h_out} rho dh,
        равномерный нагрев, h_out = h_in + Q/m."""
        h = np.linspace(h_in, h_in + q_w / m_kg_s, 4001)
        return float(A_CH * L_CH / q_w * np.trapezoid(self.rho(h), h))


def local_max(t, y, t0, t1):
    i = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    return i[(t[i] > t0) & (t[i] <= t1)]


def moving_mean(t, y, period, t0, t1, dt=0.01):
    """Средний уровень — скользящее среднее за один период (центрированное) на сетке dt."""
    g = np.arange(max(t[0], t0 - period), min(t[-1], t1) + 1e-9, dt)
    v = np.interp(g, t, y)
    n = int(round(period / dt)) | 1
    h = n // 2
    cs = np.r_[0.0, np.cumsum(v)]
    m = np.full_like(v, np.nan)
    m[h:len(v) - h] = (cs[n:] - cs[:-n]) / n
    ok = np.isfinite(m) & (g >= t0) & (g <= t1)
    return g[ok], v[ok], m[ok]


def extrema(g, r, min_sep):
    """Чередующиеся экстремумы r; пара соседних экстремумов ближе min_sep считается шумом и удаляется."""
    d = np.diff(r)
    idx = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])) + 1
    out = []
    for i in idx:
        kind = 1 if d[i - 1] > 0 else -1
        if out and out[-1][0] == kind:
            if (kind == 1 and r[i] > out[-1][2]) or (kind == -1 and r[i] < out[-1][2]):
                out[-1] = (kind, g[i], r[i])
            continue
        if out and g[i] - out[-1][1] < min_sep:
            out.pop()
            continue
        out.append((kind, g[i], r[i]))
    return out


def amplitude_series(t, m_in, period, t0, t1):
    """Амплитуда — половина размаха между соседними экстремумами отклонения расхода от среднего уровня
    (скользящее среднее за период). Учитываются полуциклы длительностью 0,25T..0,75T.
    Возвращает dict массивов: время середины полуцикла, амплитуда A, средний уровень, a = A/средний."""
    g, v, m = moving_mean(t, m_in, period, t0, t1)
    empty = dict(t=np.array([]), A=np.array([]), mean=np.array([]), a=np.array([]), kind=np.array([]),
                 g=g, mean_level=m, resid=v - m)
    if len(g) < 3:
        return empty
    r = v - m
    ex = extrema(g, r, 0.25 * period)
    rows = []
    for (k0, ta, ra), (k1, tb, rb) in zip(ex[:-1], ex[1:]):
        if 0.25 * period <= tb - ta <= 0.75 * period:
            tm = 0.5 * (ta + tb)
            mm = float(np.interp(tm, g, m))
            rows.append((tm, abs(rb - ra) / 2, mm, k0))
    if not rows:
        return empty
    arr = np.array(rows)
    return dict(t=arr[:, 0], A=arr[:, 1], mean=arr[:, 2], a=arr[:, 1] / arr[:, 2], kind=arr[:, 3],
                g=g, mean_level=m, resid=r)


def regular_run(times):
    """Длина начальной серии максимумов с регулярным шагом (+-REG_TOL от медианы первых трёх интервалов)."""
    sp = np.diff(times)
    if len(sp) == 0:
        return 1, None
    ref = float(np.median(sp[:3]))
    n = 1
    for s in sp:
        if abs(s - ref) > REG_TOL * ref:
            break
        n += 1
    return n, ref


def time_stats(t, x):
    """Средние по времени (веса трапеций): среднее, СКО (около среднего), наибольший модуль и момент."""
    w = np.r_[(t[1] - t[0]) / 2, (t[2:] - t[:-2]) / 2, (t[-1] - t[-2]) / 2]
    mean = float(np.sum(w * x) / np.sum(w))
    std = float(np.sqrt(np.sum(w * (x - mean) ** 2) / np.sum(w)))
    j = int(np.argmax(np.abs(x)))
    return dict(mean=mean, std=std, maxabs=float(x[j]), t_maxabs=float(t[j]))


# ===================================================================== анализ ряда
class Series:
    """Один расчёт: t, m_in, m_out, мощность Q(t) (из книги ТЕМПА-СК; за концом книги удерживается)."""

    def __init__(self, label, t, m_in, m_out, t_power, power, t_end_use, h_in, grid=None):
        self.label, self.t, self.m_in, self.m_out = label, t, m_in, m_out
        self.t_power, self.power, self.t_end, self.h_in = t_power, power, t_end_use, h_in
        self.t_ramp_end = float(t_power[-1])
        if grid is None:   # PINN: равномерная сетка 0,1 с
            self.g = np.round(np.arange(T_SKIP, t_end_use + 1e-9, DT_GRID), 10)
            self.g = self.g[self.g <= t_end_use + 1e-9]
        else:              # ТЕМПА-СК: собственные моменты выдачи
            self.g = grid[(grid >= T_SKIP) & (grid <= t_end_use + 1e-9)]
        self.q_g = np.interp(self.g, t_power, power)
        self.m_g = np.interp(self.g, t, m_in)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.n_g = np.where(self.m_g > 0, CNT * self.q_g / self.m_g, np.inf)

    def q(self, tt):
        return np.interp(tt, self.t_power, self.power)

    def ntpc_at(self, tt):
        return float(CNT * self.q(tt) / np.interp(tt, self.t, self.m_in))

    def maxima(self):
        y = np.where(np.isfinite(self.n_g), self.n_g, -1.0)
        return local_max(self.g, y, T_SKIP, self.t_end)

    def amplitude(self, period, t0=None, t1=None):
        t0 = T_SKIP + period if t0 is None else t0
        t1 = self.t_end if t1 is None else t1
        return amplitude_series(self.t, self.m_in, period, t0, t1)

    def onset_first_max(self):
        """Критерий ТЕМПА-СК в исходном виде: первый локальный максимум N_TPC(t) после 20 с."""
        im = self.maxima()
        if not len(im):
            return None
        i = im[0]
        return dict(t=float(self.g[i]), ntpc=float(self.n_g[i]))

    def onset_confirmed(self):
        """Первый максимум N_TPC, с которого начинается регулярная серия максимумов (не менее трёх; двух,
        если серию обрывает конец истории), и на этой серии амплитуда колебаний расхода на входе
        (a = A/средний уровень) по циклам A_0 < A_1 < ... строго растёт, увеличивается не менее чем вдвое
        и достигает F_CONFIRM. A_0 — цикл перед максимумом-кандидатом, A_j — цикл между j-м и (j+1)-м
        максимумами серии (цикл после последнего максимума серии не учитывается); учитываются только
        циклы, целиком лежащие до t_end - T/2.
        Возвращает (dict или None, журнал проверок)."""
        im = self.maxima()
        times = self.g[im]
        log = []
        for c in range(len(im)):
            n_run, ref = regular_run(times[c:])
            cut = (c + n_run == len(times))
            rec = dict(t=float(times[c]), ntpc=float(self.n_g[im[c]]), n_run=int(n_run),
                       step=ref, cut_by_end=bool(cut))
            if not (n_run >= 3 or (n_run == 2 and cut)):
                rec["verdict"] = "нет регулярной серии"
                log.append(rec)
                continue
            run_t = times[c:c + n_run]
            amp = self.amplitude(ref, t0=max(T_SKIP + ref, run_t[0] - 1.5 * ref))
            t_ok = self.t_end - 0.5 * ref                   # дальше средний уровень не определён
            edges = [run_t[0] - ref] + list(run_t)          # A_0 и циклы между максимумами серии
            cyc = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                if hi > t_ok + 1e-9:
                    break
                k = (amp["t"] >= lo) & (amp["t"] < hi)
                cyc.append(float(amp["a"][k].max()) if k.any() else 0.0)
            rec["cycle_amplitudes"] = cyc                   # [A_0, A_1, ...]
            if len(cyc) < 2:
                rec["verdict"] = "нет полного цикла до конца истории"
                log.append(rec)
                continue
            grow = all(b > a for a, b in zip(cyc[:-1], cyc[1:]))
            factor = cyc[-1] / cyc[0] if cyc[0] > 0 else np.inf
            if max(cyc) < F_CONFIRM:
                rec["verdict"] = f"амплитуда не достигает {F_CONFIRM:g}"
            elif not grow or factor < 2.0:
                rec["verdict"] = "амплитуда не растёт (или растёт меньше чем вдвое)"
            else:
                rec["verdict"] = "подтверждено"
            log.append(rec)
            if rec["verdict"] != "подтверждено":
                continue
            return dict(t=rec["t"], ntpc=rec["ntpc"], step=ref, n_run=int(n_run), cut_by_end=bool(cut),
                        maxima=[float(x) for x in run_t], cycle_amplitudes=cyc,
                        ntpc_maxima=[float(self.n_g[i]) for i in im[c:c + n_run]]), log
        return None, log

    def onset_amplitude(self, period, f_list):
        """Критерий гл. 1: момент, когда амплитуда превышает долю f среднего уровня (интерполяция ln a)."""
        amp = self.amplitude(period)
        out = {}
        t_last = self.t_end - 0.5 * period
        for f in f_list:
            j = np.flatnonzero(amp["a"] >= f)
            if not len(j):
                mbar = float(amp["mean_level"][-1]) if len(amp["mean_level"]) else float(np.interp(t_last, self.t, self.m_in))
                out[f] = dict(reached=False, t_bound=float(t_last),
                              ntpc_bound=float(CNT * self.q(t_last) / mbar),
                              a_max=float(amp["a"].max()) if len(amp["a"]) else 0.0)
                continue
            k = j[0]
            tk = amp["t"][k]
            if k > 0 and amp["a"][k - 1] > 0 and amp["t"][k] - amp["t"][k - 1] < 0.8 * period:
                a0, a1 = amp["a"][k - 1], amp["a"][k]
                tk = amp["t"][k - 1] + (amp["t"][k] - amp["t"][k - 1]) * np.log(f / a0) / np.log(a1 / a0)
            mbar = float(np.interp(tk, amp["g"], amp["mean_level"]))
            out[f] = dict(reached=True, t=float(tk), ntpc=float(CNT * self.q(tk) / mbar), mean_level=mbar)
        return out, amp


def period_near_onset(series, onset, amp):
    """Период у начала колебаний: интервалы между максимумами N_TPC (как Period [s] книг XLSX) и,
    для контроля, между минимумами расхода на входе — первые три после начала колебаний."""
    mx = onset["maxima"]
    sp = np.diff(mx)[:3]
    res = dict(first=float(sp[0]) if len(sp) else None, mean3=float(sp.mean()) if len(sp) else None,
               n=int(len(sp)), intervals=[float(x) for x in np.diff(mx)])
    # минимумы расхода на входе после начала колебаний
    g, v, m = moving_mean(series.t, series.m_in, onset["step"], onset["t"] - onset["step"], series.t_end)
    r = v - m
    ex = extrema(g, r, 0.25 * onset["step"])
    mins = [e[1] for e in ex if e[0] == -1 and e[1] >= onset["t"] - 0.5 * onset["step"]]
    dm = np.diff(mins)[:3]
    res["minima_mean3"] = float(dm.mean()) if len(dm) else None
    return res


def increment(amp, t_on, period, t_end, n_cycles=3):
    """Инкремент: МНК-наклон ln A по времени на первых n_cycles периодах после начала колебаний
    (гл. 1: логарифм отношения последовательных амплитуд, отнесённый к периоду); плюс по периодам."""
    t_hi = t_on + n_cycles * period
    have = (t_end - 0.5 * period) >= t_hi
    k = (amp["t"] >= t_on) & (amp["t"] <= t_hi) & (amp["A"] > 0)
    tk, ak = amp["t"][k], amp["A"][k]
    res = dict(enough=bool(have), n_half_cycles=int(k.sum()), window=[float(t_on), float(t_hi)])
    if k.sum() >= 3:
        alpha = float(np.polyfit(tk, np.log(ak), 1)[0])
        res.update(alpha=alpha, gain_per_period=float(np.exp(alpha * period)),
                   A_first=float(ak[0]), A_last=float(ak[-1]))
        per = []
        for i in range(len(tk) - 2):
            per.append(float(np.log(ak[i + 2] / ak[i]) / (tk[i + 2] - tk[i])))
        res["per_period"] = per
    return res


# ========================================================================= основной
def load_series():
    tz = np.load(DATA / "tempa_series.npz")
    pz = np.load(DATA / "pinn_series.npz")
    out = {}
    for key, kout, nspc, name in REGIMES:
        tT = tz[f"{key}__t"]
        good = tT > 2.0 - 1e-6
        T = Series(f"{key}/ТЕМПА-СК", tT, tz[f"{key}__m_in"], tz[f"{key}__m_out"], tT, tz[f"{key}__power"],
                   float(tT[-1]), float(tz[f"{key}__h_in"]), grid=tT[good])
        out[(key, "tempa")] = T
        for var in VARIANTS:
            k = f"{key}__{var}"
            win = pz[f"{k}__win"]
            bad = np.flatnonzero(win[:, 2] > GOOD_LOSS * (1 + 1e-9))
            t_q = float(win[bad[0], 0]) if len(bad) else float(win[-1, 1])
            P = Series(f"{key}/{var}", pz[f"{k}__t"], pz[f"{k}__m_in"], pz[f"{k}__m_out"], tT,
                       tz[f"{key}__power"], t_q, float(pz[f"{k}__h_in"]))
            P.win = win
            P.t_accepted = float(win[-1, 1])
            P.n_windows = int(len(win))
            P.max_loss_used = float(win[win[:, 0] < t_q, 2].max())
            out[(key, var)] = P
    return out


def analyse():
    S = load_series()
    eos = EOS()
    fig = json.loads((DATA / "s14_fig14_15.json").read_text())
    f14 = {(p["kout"], p["nspc"]): p["value"] for p in fig["fig14"]}
    f15 = {(p["kout"], p["nspc"]): p["value"] for p in fig["fig15"]}
    res = dict(settings=dict(T_SKIP=T_SKIP, GOOD_LOSS=GOOD_LOSS, DT_GRID=DT_GRID, REG_TOL=REG_TOL,
                             F_CONFIRM=F_CONFIRM, F_LIST=F_LIST, F_MAIN=F_MAIN, L=L_CH, Dh=DH, A=A_CH,
                             BETA_PC=BETA_PC, CP_PC=CP_PC), regimes={})
    for key, kout, nspc, name in REGIMES:
        T = S[(key, "tempa")]
        R = dict(kout=kout, nspc=nspc, tempa={}, pinn={})
        # ---------------------------------------------------------------- ТЕМПА-СК
        raw = T.onset_first_max()
        conf, log = T.onset_confirmed()
        R["tempa"].update(t_end=T.t_end, onset_raw=raw, onset=conf, onset_log=log[:6],
                          ntpc_end=T.ntpc_at(T.t_end),
                          maxima_all=[float(x) for x in T.g[T.maxima()]])
        if conf:
            mx_all = np.array(R["tempa"]["maxima_all"])
            R["tempa"]["period_all_mean"] = float(np.diff(mx_all).mean())
            R["tempa"]["period_all_n"] = int(len(mx_all) - 1)
        T_ref_tempa = conf["step"] if conf else None
        res["regimes"][key] = R
        for who in ["tempa"] + VARIANTS:
            X = S[(key, who)]
            d = R["tempa"] if who == "tempa" else R["pinn"].setdefault(who, {})
            if who != "tempa":
                raw = X.onset_first_max()
                conf, log = X.onset_confirmed()
                d.update(t_accepted=X.t_accepted, t_reliable_end=X.t_end, n_windows=X.n_windows,
                         max_loss_used=X.max_loss_used, onset_raw=raw, onset=conf,
                         onset_log=[r for r in log if r["verdict"] != "нет регулярной серии"][:6],
                         n_formal_maxima=int(len(X.maxima())),
                         ntpc_end=X.ntpc_at(X.t_end), t_ramp_end=X.t_ramp_end,
                         ntpc_ramp_end=X.ntpc_at(min(X.t_ramp_end, X.t_end)))
                # оценка по рампе (одинаковый закон мощности): максимум до конца книги ТЕМПА-СК
                if conf and conf["t"] <= X.t_ramp_end + 1e-6 and not _is_ramp_kink(conf, X):
                    d["onset_ramp"] = conf
                else:
                    d["onset_ramp"] = None
                    d["ramp_bound"] = dict(t=min(X.t_ramp_end, X.t_end),
                                           ntpc=X.ntpc_at(min(X.t_ramp_end, X.t_end)))
            conf = d["onset"]
            if conf:
                period = conf["step"]
            elif T_ref_tempa:
                period = T_ref_tempa
            else:
                period = T_FALLBACK_K02
            d["period_for_amplitude"] = period
            amp_on, amp = X.onset_amplitude(period, F_LIST)
            d["onset_amp"] = {f"{f:g}": v for f, v in amp_on.items()}
            # остаток колебаний до начала (или на всей истории, если начала нет): наибольшая a
            t_cut = conf["t"] if conf else X.t_end
            sel = amp["t"] <= t_cut
            d["a_max_before_onset"] = float(amp["a"][sel].max()) if sel.any() else 0.0
            d["t_a_max_before_onset"] = float(amp["t"][sel][np.argmax(amp["a"][sel])]) if sel.any() else None
            if conf:
                d["amplitude_at_onset"] = float(np.interp(conf["t"], amp["t"], amp["a"])) if len(amp["t"]) else None
                d["period"] = period_near_onset(X, conf, amp)
                # время пролёта в момент начала колебаний (квазистационарно, по среднему уровню расхода)
                g, v, m = moving_mean(X.t, X.m_in, period, conf["t"] - period, conf["t"] + period)
                mbar = float(np.interp(conf["t"], g, m)) if len(g) else float(np.interp(conf["t"], X.t, X.m_in))
                tau = eos.transit_time(float(X.q(conf["t"])), mbar, X.h_in)
                d["transit"] = dict(m_mean=mbar, q=float(X.q(conf["t"])), tau=tau,
                                    ratio_first=tau / d["period"]["first"] if d["period"]["first"] else None,
                                    ratio_mean3=tau / d["period"]["mean3"] if d["period"]["mean3"] else None)
                d["increment"] = increment(amp, conf["t"], period, X.t_end)
                # инкремент на трёх периодах, оканчивающихся у уровня F_MAIN (одинаковая относительная амплитуда)
                om = amp_on[F_MAIN]
                if om["reached"]:
                    d["increment_at_main"] = increment(amp, om["t"] - 3 * period, period, X.t_end)
            d["amp_series"] = dict(t=amp["t"].tolist(), a=amp["a"].tolist())
        # -------------------------------------------------------- средний расход
        for var in VARIANTS:
            P = S[(key, var)]
            d = R["pinn"][var]
            cands = [T.t_end, P.t_end]
            if R["tempa"]["onset"]:
                cands.append(R["tempa"]["onset"]["t"])
            if d["onset"]:
                cands.append(d["onset"]["t"])
            t_pre = min(cands)
            d["mean_flow"] = mean_flow(T, P, 2.0, t_pre)
            d["mean_flow_from20"] = mean_flow(T, P, T_SKIP, t_pre)
        # ----------------------------------------- Блазиус против Кириллова (оба PINN)
        B, K = S[(key, "blasius")], S[(key, "kirillov")]
        cands = [B.t_end, K.t_end]
        for var in VARIANTS:
            if R["pinn"][var]["onset"]:
                cands.append(R["pinn"][var]["onset"]["t"])
        t_bk = min(cands)
        g = np.round(np.arange(2.0, t_bk + 1e-9, DT_GRID), 10)
        fr = {}
        for side, col in [("inlet", "m_in"), ("outlet", "m_out")]:
            b = np.interp(g, B.t, getattr(B, col))
            k = np.interp(g, K.t, getattr(K, col))
            fr[side] = dict(rel_pct=time_stats(g, 100 * (k / b - 1)), abs_g_s=time_stats(g, 1e3 * (k - b)))
        R["friction_KB"] = dict(t_from=2.0, t_to=float(t_bk), **fr)
        # ------------------------------------------------------ рис. 14-15 S14
        R["tempa"]["fig14_period"] = f14.get((kout, nspc))
        R["tempa"]["fig15_ratio"] = f15.get((kout, nspc))
    (DATA / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_json) + "\n")
    return res, S


def _is_ramp_kink(conf, X):
    """Максимум ровно в конце книги ТЕМПА-СК (излом мощности при переходе к удержанию) — не начало
    колебаний по рампе: по одной рампе (без точек после её конца) он не определяется."""
    return abs(conf["t"] - X.t_ramp_end) < 0.5 * DT_GRID + 1e-6


def _json(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def mean_flow(T, P, t0, t1):
    """Отклонения расходов PINN от ТЕМПА-СК на [t0; t1] в моменты выдачи ТЕМПА-СК (PINN — линейная
    интерполяция): относительное, %, и абсолютное, г/с; среднее, СКО, наибольший модуль."""
    g = T.t[(T.t >= t0 - 1e-9) & (T.t <= t1 + 1e-9)]
    out = dict(t_from=float(g[0]), t_to=float(g[-1]), n=int(len(g)))
    for side, col in [("inlet", "m_in"), ("outlet", "m_out")]:
        mt = np.interp(g, T.t, getattr(T, col))
        mp = np.interp(g, P.t, getattr(P, col))
        w = np.r_[(g[1] - g[0]) / 2, (g[2:] - g[:-2]) / 2, (g[-1] - g[-2]) / 2]
        out[side] = dict(mean_tempa=float(np.sum(w * mt) / np.sum(w)), mean_pinn=float(np.sum(w * mp) / np.sum(w)),
                         rel_pct=time_stats(g, 100 * (mp / mt - 1)), abs_g_s=time_stats(g, 1e3 * (mp - mt)),
                         at_end=dict(t=float(g[-1]), rel_pct=float(100 * (mp[-1] / mt[-1] - 1))))
    out["cold_t2_rel_pct"] = float(100 * (np.interp(2.0, P.t, P.m_in) / np.interp(2.0, T.t, T.m_in) - 1))
    return out


if __name__ == "__main__":
    if "--metrics-only" not in sys.argv:
        build()
    res, _ = analyse()
    import verify_tables  # noqa: E402  (таблицы — отдельный модуль рядом)
    verify_tables.write_all(res)
