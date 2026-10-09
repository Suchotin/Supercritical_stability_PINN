"""Этап 1: убрать Δt из анализа устойчивости.

Вместо спектра BE-отображения шага (λ = ln μ / Δt, ошибка O(Δt)) решаем обобщённую
задачу собственных значений полудискретной системы.

Невязка v19b имеет вид  R(U₁,U₀) = F(U₁, [g(U₁) − g(U₀)]/Δt), где g — консервативные
переменные (ρ, ρh, ∫G); U₀ входит ТОЛЬКО через разностную производную. Значит при
замороженной линеаризации U₀ = U₁ = ū:

    A + B = ∂F/∂U      (Δt сокращается точно)
    Δt·B  = −∂F/∂ġ     (Δt сокращается точно)
    пучок:  (A + B) x = λ · (Δt·B) x       ← Δt в ответе отсутствует

A+B считается без катастрофического сокращения как якобиан R_sym(u) = R(u, u).

Скрипт прогоняет ячейки 1..24 ноутбука v19b (setup, ветви, оператор) и затем:
  (0) скалярная проверка формулы,
  (1) инвариантность λ по Δt на 4 порядка,
  (2) согласие с точным обращением BE-отображения λ = (1 − 1/μ)/Δt,
  (3) разложение разрыва 1727 vs 1804 с на вклады: схема λ, замороженность базы,
  (4) пороги t*, период, N_TPC* для облаков 128/60 и двух ветвей.
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.linalg as sla
import torch

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- прогон setup v19b
NB = "pinn_v19b_subspace_power.ipynb"
CELLS = range(1, 25)  # 1..24: импорты -> Case -> Physics -> EOS-хвост -> TempaFV -> облако -> оператор -> ветви

G = {"__name__": "__main__"}
nb = json.load(open(NB))
t0 = time.time()
for i in CELLS:
    c = nb["cells"][i]
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    exec(compile(src, f"<v19b cell {i}>", "exec"), G)

# ячейка 26 — только определения оператора (step_residual/jacobians/...), без свипа в её хвосте
src26 = "".join(nb["cells"][26]["source"])
head = src26.split("\nt0 = time.time()")[0]
exec(compile(head, "<v19b cell 26 head>", "exec"), G)
print(f"\n[setup v19b выполнен за {time.time()-t0:.0f} s]\n")

step_residual = G["step_residual"]
jacobians = G["jacobians"]
branch_state, tempa_state = G["branch_state"], G["tempa_state"]
build_cloud, cloud = G["build_cloud"], G["cloud"]
K_TIME, DT, dtype, device = G["K_TIME"], G["DT"], G["dtype"], G["device"]
tb, Pb, case = G["tb"], G["Pb"], G["case"]

SEP = "=" * 78


# ---------------------------------------------------------------- новая линейная алгебра
def jac_frozen(t_sec, cl, state_fn, dt):
    """A, B и A+B при ЗАМОРОЖЕННОЙ базе U₀ = U₁ = u_s(t).

    A+B берётся как якобиан R(u,u) — при U₀=U₁ слагаемые ±(1/Δt)∂g/∂U бит-в-бит
    одинаковы, автоград их вычитает точно, катастрофического сокращения нет.
    """
    t1 = (t_sec - 2.0) / K_TIME
    U = state_fn(t1, cl)
    A, B = torch.autograd.functional.jacobian(
        lambda a, b: step_residual(a, b, t1, cl, dt), (U.clone(), U.clone()), vectorize=True
    )
    Asum = torch.autograd.functional.jacobian(
        lambda u: step_residual(u, u, t1, cl, dt), U.clone(), vectorize=True
    )
    return A, B, Asum


def pencil_spectrum(Asum, B, dt, n_lead=3):
    """λ из (A+B) x = λ (Δt·B) x  [1/s]. Бесконечные λ (алгебраические связи) отброшены."""
    a = Asum.detach().cpu().numpy()
    m = (dt * B).detach().cpu().numpy()
    ab = sla.eig(a, m, homogeneous_eigvals=True, right=False)
    alpha, beta = ab[0], ab[1]
    scale = np.max(np.abs(beta))
    ok = np.abs(beta) > 1e-11 * scale
    lam = alpha[ok] / beta[ok] / K_TIME
    order = np.argsort(-lam.real)
    return lam[order][:n_lead], int((~ok).sum())


def pencil_vectors(Asum, B, dt):
    a = Asum.detach().cpu().numpy()
    m = (dt * B).detach().cpu().numpy()
    w, vr = sla.eig(a, m)
    ok = np.isfinite(w)
    w, vr = w[ok] / K_TIME, vr[:, ok]
    k = int(np.argmax(w.real))
    return w[k], vr[:, k]


def step_map_spectrum(A, B, dt, mode="exact", n_lead=3):
    """λ из спектра BE-отображения. mode='log' — как в v19b; 'exact' — точное обращение."""
    J = -torch.linalg.solve(A, B)
    mu = torch.linalg.eigvals(J.cpu()).to(torch.complex128)
    if mode == "log":
        lam = torch.log(mu) / dt / K_TIME
    else:
        lam = (1.0 - 1.0 / mu) / dt / K_TIME
    lam = lam[torch.isfinite(lam.real)]
    return lam[torch.argsort(lam.real, descending=True)][:n_lead].numpy()


def crossing(arr):
    """t*(α=0) и ω у порога по таблице (t, α, |ω|)."""
    a = arr[:, 1]
    k = np.where((a[:-1] < 0) & (a[1:] >= 0))[0]
    if not len(k):
        return float("nan"), float("nan")
    i = k[0]
    ts = float(arr[i, 0] + (arr[i + 1, 0] - arr[i, 0]) * (-a[i]) / (a[i + 1] - a[i]))
    return ts, float(np.interp(ts, arr[:, 0], arr[:, 2]))


def alpha_pencil(t_sec, cl, state_fn, dt=None):
    dt = DT if dt is None else dt
    _, B_f, Asum = jac_frozen(t_sec, cl, state_fn, dt)
    return canon(pencil_spectrum(Asum, B_f, dt, 1)[0][0])


def find_tstar(cl, state_fn, dt=None, lo=1400.0, hi=1900.0):
    """t*(α=0) поиском корня, без интерполяции по сетке свипа."""
    from scipy.optimize import brentq
    f = lambda t: alpha_pencil(t, cl, state_fn, dt).real
    ts = brentq(f, lo, hi, xtol=0.01)
    return ts, abs(alpha_pencil(ts, cl, state_fn, dt).imag)


def ntpc_at(ts):
    return float(np.interp(ts, tb, Pb)) / float(np.interp(ts, tb, G["fib"])) * case.beta_pc / case.Cp_pc


# ---------------------------------------------------------------- (0) скалярная проверка
print(SEP)
print("(0) скалярная проверка формулы на  ẏ = a·y,  a = 0.3 1/s")
a_true = 0.3
for dts in (0.5, 0.1, 0.02):
    dt_ = dts
    A_ = np.array([[1.0 / dt_ - a_true]])
    B_ = np.array([[-1.0 / dt_]])
    lam_pen = (A_ + B_)[0, 0] / (dt_ * B_)[0, 0]
    mu_ = (-np.linalg.solve(A_, B_))[0, 0]
    print(f"   Δt={dts:4.2f} s:  пучок λ={lam_pen:+.10f}   (1−1/μ)/Δt={(1-1/mu_)/dt_:+.10f}"
          f"   ln μ/Δt={np.log(mu_)/dt_:+.10f}  (ошибка {np.log(mu_)/dt_-a_true:+.2e})")

# ---------------------------------------------------------------- (1) инвариантность по Δt
def canon(l):
    """ведущее λ приходит сопряжённой парой — фиксируем ветвь Im λ ≥ 0, иначе сравнения врут"""
    return complex(l.real, abs(l.imag))


print(SEP)
print("(1) инвариантность ведущего λ по Δt (замороженная база, ветвь сети, облако 128)")
for t_probe in (1700.0, 1800.0):
    print(f"  t = {t_probe:.0f} s")
    base = None
    for dts in (0.8, 0.2, 0.05, 0.0125, 0.003125):
        dt_ = dts / K_TIME
        A, B, Asum = jac_frozen(t_probe, cloud, branch_state, dt_)
        lam, n_inf = pencil_spectrum(Asum, B, dt_, n_lead=1)
        l0 = canon(lam[0])
        if base is None:
            base = l0
        print(f"     Δt={dts:8.6f} s: α={l0.real:+.8e} 1/s, ω={abs(l0.imag):.8e},"
              f" период={2*np.pi/max(abs(l0.imag),1e-30):.4f} s, |λ−λ(Δt=0.8)|={abs(l0-base):.2e},"
              f" беск. λ: {n_inf}")

# ---------------------------------------------------------------- (2) согласие пучка и точного обращения
print(SEP)
print("(2) пучок против точного обращения BE-отображения λ=(1−1/μ)/Δt (та же замороженная база)")
print("    и проверка аналитического смещения BE:  ln μ/Δt = λ + λ²Δt/2 + … ; при λ ≈ iω это −ω²Δt/2 (демпфирование)")
for t_probe in (1700.0, 1800.0):
    for dts in (0.1, 0.05):
        dt_ = dts / K_TIME
        A, B, Asum = jac_frozen(t_probe, cloud, branch_state, dt_)
        lp = canon(pencil_spectrum(Asum, B, dt_, n_lead=1)[0][0])
        le = canon(step_map_spectrum(A, B, dt_, "exact", 1)[0])
        ll = canon(step_map_spectrum(A, B, dt_, "log", 1)[0])
        bias_pred = ((lp ** 2) * dts / 2.0).real  # ln μ/Δt = λ + λ²Δt/2 + …; при λ≈iω это −ω²Δt/2 (демпфирование)
        print(f"  t={t_probe:.0f} s, Δt={dts:.3f} s:  пучок α={lp.real:+.8f} | (1−1/μ)/Δt α={le.real:+.8f}"
              f" (|Δ|={abs(lp-le):.1e}) | ln μ/Δt α={ll.real:+.8f}"
              f" → смещение {ll.real-lp.real:+.4e}, предсказание +λ²Δt/2 = {bias_pred:+.4e}")

# ---------------------------------------------------------------- (3)-(4) свипы порогов
T_GRID = np.concatenate([np.arange(1300, 1700, 25.0), np.arange(1700, 1900, 5.0), np.arange(1900, 2060, 20.0)])


def sweep(cl, state_fn, label, dt=None):
    """4 варианта: {эволюционирующая, замороженная база} × {ln μ/Δt, Δt-свободный пучок}."""
    dt = DT if dt is None else dt
    rows = {k: [] for k in ("evo_log", "evo_exact", "frz_log", "frz_exact", "pencil")}
    t0 = time.time()
    for ts in T_GRID:
        A_e, B_e = jacobians(ts, cl, state_fn, dt)
        for key, mode in (("evo_log", "log"), ("evo_exact", "exact")):
            l = step_map_spectrum(A_e, B_e, dt, mode, 1)[0]
            rows[key].append((ts, l.real, abs(l.imag)))
        A_f, B_f, Asum = jac_frozen(ts, cl, state_fn, dt)
        for key, mode in (("frz_log", "log"), ("frz_exact", "exact")):
            l = step_map_spectrum(A_f, B_f, dt, mode, 1)[0]
            rows[key].append((ts, l.real, abs(l.imag)))
        lp, _ = pencil_spectrum(Asum, B_f, dt, 1)
        rows["pencil"].append((ts, lp[0].real, abs(lp[0].imag)))
    out = {}
    print(f"\n  {label}   [{time.time()-t0:.0f} s]")
    for key in rows:
        arr = np.array(rows[key])
        ts, w = crossing(arr)
        out[key] = (arr, ts, w)
        per = 2 * np.pi / w if w > 0 else float("nan")
        print(f"    {key:10s}: t* = {ts:7.1f} s, период {per:5.2f} s, N_TPC* = {ntpc_at(ts):.3f}")
    return out


print(SEP)
print("(3)-(4) пороги: база {эволюционирующая, замороженная} × спектр {ln μ/Δt, Δt-свободный пучок}")
print("    эталоны: v15 сетка 60 -> 1804 s / N_TPC 3.476; TempaFV onset 1801 s, период 5.7 s;")
print("             TEMPA-SC табл. 2 для K_out=20, N_SPC=2.0 -> N_TPC* = 3.35")
res = {}
res["net128"] = sweep(cloud, branch_state, "ветвь сети v13, облако 128")
cloud60 = build_cloud(60, 0.0)
res["net60"] = sweep(cloud60, branch_state, "ветвь сети v13, облако 60")
res["fv128"] = sweep(cloud, tempa_state, "ветвь TempaFV, облако 128")

print(SEP)
print("сводка: вклад каждого источника в разрыв порога (ветвь сети, облако 128)")
b = res["net128"]
print(f"   v19b как есть (evo + ln μ/Δt)          : t* = {b['evo_log'][1]:7.1f} s")
print(f"   + точное обращение BE                  : t* = {b['evo_exact'][1]:7.1f} s"
      f"   (сдвиг {b['evo_exact'][1]-b['evo_log'][1]:+.1f} s)")
print(f"   + замороженная база                    : t* = {b['frz_exact'][1]:7.1f} s"
      f"   (сдвиг {b['frz_exact'][1]-b['evo_exact'][1]:+.1f} s)")
print(f"   Δt-свободный пучок (итог)              : t* = {b['pencil'][1]:7.1f} s")

# ---------------------------------------------------------------- (5) сходимость по N
print(SEP)
print("(5) сходимость Δt-свободного порога по числу частиц (ветвь сети, регулярные облака)")
print("    после снятия Δt остаточный разрыв со схемой TempaFV/сетка 60 (1804 s) — это схема+разрешение")
print("    t* ищется поиском корня α(t) (brentq, xtol=0.01 s) — не интерполяцией по сетке")
conv = []
for Np in (40, 60, 80, 128, 200, 320, 500, 800):
    cl = build_cloud(Np, 0.0)
    ts, w = find_tstar(cl, branch_state)
    conv.append((Np, ts, 2 * np.pi / w, ntpc_at(ts)))
    print(f"    N={Np:4d}: t* = {ts:8.2f} s, период {2*np.pi/w:5.3f} s, N_TPC* = {ntpc_at(ts):.4f}")
conv = np.array(conv)
d = np.abs(np.diff(conv[:, 1]))
print("    |Δt*| между соседними N:", ", ".join(f"{x:.2f} s" for x in d))
if len(conv) >= 3:
    r = (conv[-3, 1] - conv[-2, 1]) / (conv[-2, 1] - conv[-1, 1])
    rich = conv[-1, 1] + (conv[-1, 1] - conv[-2, 1]) / (r - 1) if abs(r - 1) > 1e-6 else float("nan")
    print(f"    отношение последних разностей r = {r:.2f} → экстраполяция N→∞: t* ≈ {rich:.1f} s,"
          f" N_TPC* ≈ {ntpc_at(rich):.4f}")

np.savez("v20_stage1_sweeps.npz", conv=conv,
         T_GRID=T_GRID,
         **{f"{k}_{kk}": v[kk][0] for k, v in res.items() for kk in v})
print("\nсвипы сохранены в v20_stage1_sweeps.npz")
