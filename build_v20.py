"""Сборка pinn_v20_param_subspace.ipynb: база v19b (ячейки 0–20 дословно) + параметрическая часть."""
import json, copy

SRC = "pinn_v19b_subspace_power.ipynb"
DST = "pinn_v20_param_subspace.ipynb"

nb = json.load(open(SRC))
base = []
for c in nb["cells"][:21]:
    c = copy.deepcopy(c)
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
    else:
        c.pop("outputs", None); c.pop("execution_count", None)
    base.append(c)

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}

def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.splitlines(keepends=True)}

# ------------------------------------------------------------------ 0. заголовок
HEAD = r"""# v20 — параметрический нейрооператор устойчивости: ветвь(z, t; p) + SubspaceNet(z, t; p) + Рэлей–Ритц на восьми режимах TEMPA-SC

**Что это.** Конструкция `pinn_v19b_subspace_power.ipynb` целиком, с одним изменением: обе сети получают
вход **p = (N_SPC, K_out)** и обучаются сразу на всех восьми режимах бенчмарка. Сеть представляет только
гладкие объекты — квазистационарную ветвь u_s(z, t; p) и инвариантное подпространство Q(z, t; p)
линеаризованного LSFVP-оператора; ведущая мода (инкремент α, частота ω) извлекается линейной алгеброй
K×K (Рэлей–Ритц), выбор моды делает подпространственная итерация, а не градиентный спуск. Валидация —
точный спектр пучка на том же облаке (оракул) и табл. 2 Churkin.

**Поправка постановки, без которой ось K_out не работает.** В бенчмарке при смене K_out держится
**рабочая точка (холодный расход), а не Δp**: в восьми файлах при K_out = 2/5/10/20 и N_SPC = 1.5 холодный
расход совпадает до пятого знака (0.091311/0.091316/0.091318/0.091312 кг/с), а требуемый Δp равен
86.8/92.2/101.2/119.2 кПа. Жёсткое `dp_ch = 0.12e6` из `Case.build` верно только для серии K_out = 20
(там калибровка даёт 118.8–121.7 кПа по всем N_SPC) — на оси K_out оно даёт ошибку холодного расхода
+26.9/+18.4/+8.9 %, что и сорвало v14. Здесь Δp калибруется по режиму из холодного баланса тех же
замыканий (`TempaFV._dpc` при G = G0*), то есть ровно так, как его задаёт бенчмарк.

**Параметризация мощности.** Рампа во всех восьми файлах одна — 21.336 Вт/с, режимы отличаются только
начальным уровнем. Форсировка каждого режима берётся из его файла и продлевается линейно до 3700 с.

**Роли.** Ветвь — upwind-LSFVP (v13) с параметрическими входами, обучается с нуля на батче режимов.
Оператор — та же невязка, что в лоссе ветви, линеаризованная вокруг неё; состояние `U = (h₁…h_N, G_in, I)`,
I = ∫G dz (без I система не первого порядка по времени — дефект v15/v16, см. §6 `v19_architecture_subspacenet.md`).
SubspaceNet — Q(z, t; p) ∈ ℝ^{(N+2)×K}, лосс = расстояние до orth(Jᵐ Q) + инвариантность."""

# ------------------------------------------------------------------ 1. режимы
C_REG = r'''# === Режимы TEMPA-SC: чтение восьми файлов, калибровка Δp по холодной рабочей точке, эталон TempaFV(r_eos) ===
import glob, re, json, os, dataclasses, warnings
warnings.filterwarnings("ignore")
from read_strict_xlsx import read_strict_xlsx

TAB2 = {(r["Kout"], r["Nspc"]): r for r in json.load(open("tempa_sc_onset_table.json"))["rows"]}
RAMP_END_S = 3700.0          # линейное продление рампы за пределы файла
T_REF = 3600.0               # общий масштаб времени для входа сетей [s]

# пресет прогона: selftest — проверка кода за минуты, smoke — средний, full — рабочий
RUN_PRESET = os.environ.get("V20_PRESET", "full"); FAST = RUN_PRESET == "selftest"
PROGRESS = os.environ.get("V20_PROGRESS", "v20_progress.log")
def log(s):
    """печать в ноутбук + строка в файл прогресса (nbconvert не стримит вывод)"""
    print(s, flush=True)
    with open(PROGRESS, "a") as fh: fh.write(s + "\n")
log(f"preset: {RUN_PRESET}  ({time.strftime('%H:%M:%S')})")

def load_xlsx(f):
    try:    return pd.read_excel(f)
    except Exception: return read_strict_xlsx(f)

def build_regime(f):
    """Forcing/Case/Physics/TempaFV для файла режима; Δp калибруется под холодный расход из xlsx"""
    m = re.search(r"Kout(\d+)-Nspc([\d.]+)", f); K, ns = int(m.group(1)), float(m.group(2))
    df = load_xlsx(f); cols = [c for c in df.columns if str(c).startswith(("Time", "Flow-in", "Flow-out", "Power", "NTPC"))]
    d = df[cols].apply(pd.to_numeric, errors="coerce").dropna().sort_values(cols[0])
    tb_, fib_, fob_, Pb_, ntb_ = [d.iloc[:, i].to_numpy() for i in range(5)]
    pre = (tb_ >= 1.0) & (tb_ <= 1.8) & (np.abs(Pb_) < 1e-12); mdot0 = float(fib_[pre].mean())
    sel = tb_ >= 2.0
    frc = Forcing(time=tb_[sel], tau=tb_[sel] - 2.0, power=Pb_[sel], flow_in=fib_[sel], flow_out=fob_[sel], ntpc=ntb_[sel], mdot0=mdot0)
    slope = float(np.polyfit(tb_[tb_ > 20], Pb_[tb_ > 20], 1)[0])
    fz = dataclasses.replace(frc, time=np.append(frc.time, [RAMP_END_S]), tau=np.append(frc.tau, [RAMP_END_S - 2.0]),
                             power=np.append(frc.power, [frc.power[-1] + slope * (RAMP_END_S - frc.time[-1])]),
                             flow_in=np.append(frc.flow_in, [np.nan]), flow_out=np.append(frc.flow_out, [np.nan]),
                             ntpc=np.append(frc.ntpc, [np.nan]))
    def mk(cs):
        ph = Physics(model=None, eos=eos, mu_spline=mu_spline, case=cs, forcing=fz, alpha=0.02)
        ph.eos25 = physics.eos25; ph.distributed_friction = physics.distributed_friction
        return ph, TempaFV(ph, cs, N=60, friction="blasius", acc=0.0, cons=True, eos_corr=r_eos)
    cs0 = dataclasses.replace(Case.build(fz, eos, nspc=ns, alpha=0.02), kout=float(K))
    _, fv0 = mk(cs0)
    # Δp*, при котором холодный стационар даёт ровно G0* (= mdot0 из xlsx): одно вычисление, без решателя
    g0 = cs0.G0_star
    dpi_cal = float(fv0._dpc(g0, np.full(60, g0), np.full(60, fv0.rho_in), np.full(60, fv0.h_in)))
    dp_cal = dpi_cal * cs0.rho_pc * cs0.w0 ** 2
    cs = dataclasses.replace(cs0, dpi_star=dpi_cal, dp_ch=dp_cal, p_in=cs0.p_out + dp_cal, mom_mid_scale=max(abs(dpi_cal), 1.0))
    ph, fv_r = mk(cs)
    row = TAB2[(K, ns)]; t1 = row["t_first"]
    T_end_s = float(min(RAMP_END_S - 100.0, (t1 + 250.0) if np.isfinite(t1) else RAMP_END_S - 100.0))
    return dict(K=K, ns=ns, case=cs, case_fv=fv_r.case, physics=ph, forcing=fz, fv=fv_r, tab=fv_r.tab,
                tb=tb_, fib=fib_, Pb=Pb_, ntb=ntb_, mdot0=mdot0, slope=slope, row=row,
                dp_cal=dp_cal, dpi_cal=dpi_cal, T_end_s=T_end_s, file=f)

REGIMES = [build_regime(f) for f in sorted(glob.glob("Churkin-Kout*-Nspc*-Transient-Water-Vertical.xlsx"))]
NR = len(REGIMES)
print(f"режимов: {NR}  {[(R['K'], R['ns']) for R in REGIMES]}")
print(f"\n{'Kout':>4} {'Nspc':>5} | {'mdot0 xlsx':>10} {'холодн. TempaFV':>15} {'err%':>6} | {'Δp калибр., кПа':>15} {'(0.12 МПа)':>11} | {'горизонт, s':>11} {'t_first':>8}")
for R in REGIMES:
    c = R["case_fv"]; K_FLOW = c.rho_pc * c.w0 * c.A
    cold = R["fv"].cold_steady_Gin() * K_FLOW
    print(f"{R['K']:4d} {R['ns']:5.1f} | {R['mdot0']:10.6f} {cold:15.6f} {100*(cold/R['mdot0']-1):6.2f} |"
          f" {R['dp_cal']/1e3:15.2f} {100*(R['dp_cal']/0.12e6-1):+10.1f}% | {R['T_end_s']:11.0f} {R['row']['t_first']:8.1f}")
'''

C_FVREF = r'''# === Эталон: явный TempaFV(r_eos) на каждом режиме (и плотные снимки h для контрольной ветви) ===
def onset_ntpc(t, gin, P_of_t, beta_cp):
    dt = np.median(np.diff(t)); w = max(2, int(10 / dt))
    p2p = np.array([np.ptp(gin[max(0, j-w):j+w]) for j in range(len(gin))])
    base = np.median(p2p[(t > 100) & (t < t.max() * 0.5)]); k = np.where((p2p > 10 * base + 1e-3) & (t > 100))[0]
    if not len(k): return float("nan"), float("nan")
    on = float(t[k[0]]); return on, float(beta_cp * P_of_t(on) / np.interp(on, t, gin))

t0 = time.time()
print(f"{'Kout':>4} {'Nspc':>5} | {'TempaFV onset':>13} {'NTPC':>6} | {'xlsx t1':>8} {'NTPC1':>6} {'Tab2':>5} | {'err@cold':>8} {'период, s':>9}")
for R in REGIMES:
    c = R["case_fv"]; K_TIME = c.L / c.w0; K_FLOW = c.rho_pc * c.w0 * c.A
    out = R["fv"].run(T=(R["T_end_s"] - 2.0) / K_TIME, dt_sec=0.02 if FAST else 0.004,
                      rec_dt_sec=0.1, n_snap=int(R["T_end_s"]))
    R["ref"] = out
    P_of_t = lambda ts, R=R: np.interp(ts, R["tb"], R["Pb"], right=R["Pb"][-1] + R["slope"] * (ts - R["tb"][-1]))
    on, nt = onset_ntpc(out["t_sec"], out["Gin_kgs"], P_of_t, c.beta_pc / c.Cp_pc)
    R["onset_fv"], R["ntpc_fv"] = on, nt
    cold = out["Gin_kgs"][(out["t_sec"] > 3) & (out["t_sec"] < 10)].mean()
    per = float("nan")
    if np.isfinite(on):
        mm = (out["t_sec"] > on) & (out["t_sec"] < on + 60)
        x = out["Gin_kgs"][mm] - out["Gin_kgs"][mm].mean(); tt_ = out["t_sec"][mm]
        zc = np.where(np.diff(np.sign(x)))[0]
        if len(zc) > 2: per = float(2 * np.mean(np.diff(tt_[zc])))
    t2 = R["row"]["ntpc_table2"]
    print(f"{R['K']:4d} {R['ns']:5.1f} | {on:13.0f} {nt:6.3f} | {R['row']['t_first']:8.1f} {R['row']['ntpc_first']:6.3f} {str(t2):>5} |"
          f" {100*(cold/R['mdot0']-1):7.2f}% {per:9.2f}", flush=True)
print(f"[{time.time()-t0:.0f} s]")
'''

# ------------------------------------------------------------------ 2. облако + замыкания
C_CLOUD = r'''# === Облако частиц и Type-B МНК-операторы граней (v13/v19b дословно) + общая табуляция ρ*(h*) ===
import numpy as np, torch, torch.nn as nn, math, time, os
from types import SimpleNamespace
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float64
torch.manual_seed(0)
P_DEG, P_CONV, R_E_H, R_S_H, UPWIND = 2, 0, 3.1, 0.2, True       # параметры Zhang + наша правка (донорные конвективные потоки)

def build_cloud(N_P=128, jitter=0.0, seed=0):
    h = 1.0 / N_P; z_p = (np.arange(N_P) + 0.5) * h
    if jitter > 0:
        rng = np.random.default_rng(seed); z_p = np.clip(z_p + jitter * h * rng.uniform(-1, 1, N_P), 0.5*h*0.2, 1 - 0.5*h*0.2); z_p.sort()
    z_f = np.concatenate([[0.0], 0.5 * (z_p[1:] + z_p[:-1]), [1.0]]); V_i = np.diff(z_f); r_e, r_s = R_E_H * h, R_S_H * h
    def lsq_face_weights(zf, side=None, pdeg=None):
        pdeg = P_DEG if pdeg is None else pdeg
        d = z_p - zf; m = np.abs(d) < r_e
        if side == 'L': m &= (d < 0)
        if side == 'R': m &= (d > 0)
        idx = np.where(m)[0]
        if side is None and len(idx) < pdeg + 1: idx = np.argsort(np.abs(d))[:pdeg + 1]
        if side is not None and len(idx) == 0: idx = np.array([int(np.argmin(np.abs(d)))])
        if pdeg == 0: idx = np.array([idx[int(np.argmin(np.abs(d[idx])))]])
        p_eff = min(pdeg, len(idx) - 1); r = d[idx] / r_s
        w = (1.0 - np.abs(d[idx]) / r_e) ** 2 if len(idx) > p_eff + 1 else np.ones(len(idx))
        P = np.stack([r**k for k in range(p_eff + 1)], 1); M = P.T @ (w[:, None] * P)
        coef = np.linalg.solve(M + 1e-12*np.eye(p_eff+1), P.T * w); return idx, coef[0]
    def build_operator(side_fn, pdeg=None):
        A = np.zeros((len(z_f), N_P))
        for f, zf in enumerate(z_f):
            idx, wts = lsq_face_weights(zf, side_fn(f), pdeg); A[f, idx] = wts
        return torch.tensor(A, dtype=dtype, device=device)
    return SimpleNamespace(N=N_P, z_p=z_p, z_f=z_f, A_C=build_operator(lambda f: None),
                           A_L=build_operator(lambda f: 'L', P_CONV), A_R=build_operator(lambda f: 'R', P_CONV),
                           zp=torch.tensor(z_p, dtype=dtype, device=device), Vi=torch.tensor(V_i, dtype=dtype, device=device), jitter=jitter)

cloud = build_cloud(128, 0.0)

# ρ*(h*) с поправкой r_eos и μ(h) — не зависят от режима (h* -> h_abs через псевдокритические константы)
_tab0 = REGIMES[0]["tab"]
_hs = torch.tensor(_tab0.hs, dtype=dtype, device=device)
_rho = torch.tensor(_tab0.rho_sp(_tab0.hs) * r_eos(_tab0.hs), dtype=dtype, device=device)
def rho_of(hh):
    hc = hh.clamp(_hs[0], _hs[-1]); i = torch.searchsorted(_hs, hc.detach().contiguous(), right=True).clamp(1, _hs.numel() - 1)
    w = (hc - _hs[i-1]) / (_hs[i] - _hs[i-1]); return (1 - w) * _rho[i-1] + w * _rho[i]
_mu_h = torch.tensor(mu_spline.h_grid, dtype=dtype, device=device); _mu_v = torch.tensor(mu_spline.mu_grid, dtype=dtype, device=device)
_H_LO, _H_HI = _tab0.h_lo, _tab0.h_hi

def Lambda_dyn(reg, G, hh):
    c = reg.case
    h_abs = c.h_pc + c.Cp_pc / c.beta_pc * hh.clamp(_H_LO, _H_HI)
    hc = h_abs.clamp(_mu_h[0], _mu_h[-1]); i = torch.searchsorted(_mu_h, hc.detach().contiguous(), right=True).clamp(1, _mu_h.numel() - 1)
    w = (hc - _mu_h[i-1]) / (_mu_h[i] - _mu_h[i-1]); mu = (1 - w) * _mu_v[i-1] + w * _mu_v[i]
    Re = torch.clamp(c.rho_pc * c.w0 * torch.sqrt(G * G + 1e-12) * c.Dh / mu, min=1.0)
    s = torch.sigmoid((Re - 2300.0) / 200.0)
    return ((1 - s) * 64.0 / Re + s * 0.3164 / Re**0.25) * c.L / (2.0 * c.Dh)

# --- параметрические координаты режима: p1 по N_SPC линейно, p2 по K_out логарифмически, оба в [-1,1] ---
NS_LO, NS_HI, KO_LO, KO_HI = 0.5, 2.5, 2.0, 20.0
def p_of(ns, K):
    return (2.0 * (ns - NS_LO) / (NS_HI - NS_LO) - 1.0,
            2.0 * (math.log(K) - math.log(KO_LO)) / (math.log(KO_HI) - math.log(KO_LO)) - 1.0)

REG = []
for R in REGIMES:
    c = R["case_fv"]; p1, p2 = p_of(R["ns"], R["K"])
    h_in = -c.nspc
    REG.append(SimpleNamespace(
        K=R["K"], ns=R["ns"], case=c, ph=R["physics"], ref=R["ref"], row=R["row"],
        K_TIME=c.L / c.w0, K_FLOW=c.rho_pc * c.w0 * c.A, h_in=h_in,
        rho_in=float(rho_of(torch.tensor([h_in], dtype=dtype, device=device))[0]),
        G0_star=c.G0_star, Fr=c.Fr, kin=c.kin, kout=c.kout, dpi=c.dpi_star,
        e_scale=c.energy_scale, m_scale=c.mass_scale, T_end_s=R["T_end_s"],
        p1=p1, p2=p2, onset_fv=R["onset_fv"], ntpc_fv=R["ntpc_fv"],
        tb=R["tb"], Pb=R["Pb"], fib=R["fib"], slope=R["slope"], mdot0=R["mdot0"]))
    REG[-1].P_of_t = (lambda ts, r=REG[-1]: np.interp(ts, r.tb, r.Pb, right=r.Pb[-1] + r.slope * (ts - r.tb[-1])))

print(f"облако: {cloud.N} частиц; шаблон грани: центральный {int((cloud.A_C[64]!=0).sum())}, наветренный {int((cloud.A_L[64]!=0).sum())} (донор)")
print(f"{'Kout':>4} {'Nspc':>5} {'p1':>7} {'p2':>7} {'K_TIME, s':>9} {'G0*':>7} {'Δπ*':>8} {'rho_in*':>8}")
for r in REG:
    print(f"{r.K:4d} {r.ns:5.1f} {r.p1:7.3f} {r.p2:7.3f} {r.K_TIME:9.4f} {r.G0_star:7.4f} {r.dpi:8.2f} {r.rho_in:8.4f}")
'''

# ------------------------------------------------------------------ 3. параметрическая ветвь
MD_BRANCH = r"""## Компонент 1 — параметрическая гладкая ветвь: upwind-LSFVP (v13) со входом p

Сеть `(z, t, p) -> (Ĝ, ĥ, Π̂)`, поля через тот же жёсткий анзац, что в v13, но со шкалами своего режима:
`h = −N_SPC + N_SPC·z·ĥ` (h(0) = −N_SPC тождественно), `G = G0*(p)·Ĝ`. Вход времени — **физические секунды**,
общие для всех режимов (у каждого режима свой K_TIME = L/w0, поэтому ∂/∂t* = K_TIME·∂/∂t_sec).
Лосс — те же три интегральных баланса на CV вокруг частиц с донорными потоками и интегральным импульсом,
веса mass/energy/mom = 2/0.5/20, IC при t = 0 (холодный стационар), батч по всем восьми режимам на каждой итерации."""

C_BRANCH = r'''# === Параметрическая ветвь: сеть, лосс LSFVP по режиму, обучение батчем по режимам ===
class BranchNetP(nn.Module):
    """(z, t[s], p1, p2) -> (Ĝ, ĥ, Π̂); вход времени — физические секунды, нормированные на T_REF"""
    def __init__(self, width=192, depth=6):
        super().__init__()
        layers = []; in_dim = 4
        for i in range(depth): layers += [nn.Linear(in_dim if i == 0 else width, width), nn.Tanh()]
        self.net = nn.Sequential(*layers); self.head = nn.Linear(width, 3)
    def forward(self, z, t_sec, p1, p2):
        x = torch.cat([2.0 * z - 1.0, 2.0 * t_sec / T_REF - 1.0, p1, p2], dim=1)
        y = self.head(self.net(x)); return y[:, 0:1], y[:, 1:2], y[:, 2:3]

def d(y, x): return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)[0]

def fields_particles(model, reg, t_sec_col, cl):
    """поля сети в частицах режима reg: G,h (Nt,N) и ∂/∂t* автоградом (t* = t_sec/K_TIME)"""
    Nt, Np = t_sec_col.shape[0], cl.N
    Z = cl.zp.reshape(1, -1).expand(Nt, Np).reshape(-1, 1)
    T = t_sec_col.reshape(-1, 1).repeat_interleave(Np, dim=0).clone().requires_grad_(True)
    P1 = torch.full_like(Z, reg.p1); P2 = torch.full_like(Z, reg.p2)
    G_hat, h_hat, _ = model(Z, T, P1, P2)
    G = reg.G0_star * G_hat; hh = reg.h_in + reg.ns * Z * h_hat
    G_t, h_t = d(G, T) * reg.K_TIME, d(hh, T) * reg.K_TIME
    M = lambda x: x.reshape(Nt, Np)
    return M(G), M(hh), M(G_t), M(h_t)

def lsfvp_residuals(model, reg, t_sec_col, cl):
    """лосс (29) Zhang для трёх балансов на CV вокруг частиц; потоки на гранях — наветренные Type-B МНК"""
    G, hh, G_t, h_t = fields_particles(model, reg, t_sec_col, cl)
    rho = rho_of(hh); eps = 1e-3
    chi = (rho_of(hh + eps) - rho_of(hh - eps)) / (2 * eps); rho_t = chi * h_t
    NQ = reg.ph.NQ_prime((t_sec_col.reshape(-1, 1) / reg.K_TIME)).reshape(-1, 1)
    Vi = cl.Vi.reshape(1, -1)
    G_f_c = (cl.A_C @ G.T).T; sgn = G_f_c
    G_f = (torch.where(sgn >= 0, (cl.A_L @ G.T).T, (cl.A_R @ G.T).T) if UPWIND else G_f_c)
    Gh_f = (torch.where(sgn >= 0, (cl.A_L @ (G*hh).T).T, (cl.A_R @ (G*hh).T).T) if UPWIND else (cl.A_C @ (G*hh).T).T)
    Gh_f = torch.cat([G_f[:, :1] * reg.h_in, Gh_f[:, 1:]], 1)          # приток на входной грани: h = h_in
    R_mass = rho_t + (G_f[:, 1:] - G_f[:, :-1]) / Vi
    R_en = (rho * h_t + hh * rho_t) + (Gh_f[:, 1:] - Gh_f[:, :-1]) / Vi - NQ
    IG_t = (G_t * Vi).sum(1)
    Gin, Gout, rout = G_f[:, 0], G_f[:, -1], rho[:, -1]
    dpc = ((rho / reg.Fr) * Vi).sum(1) + (Lambda_dyn(reg, G, hh) * G * G.abs() / rho * Vi).sum(1) \
          + 0.5 * reg.kin * Gin * Gin.abs() / reg.rho_in + 0.5 * reg.kout * Gout * Gout.abs() / rout
    R_mom = IG_t - (reg.dpi - dpc)
    return R_mass / reg.m_scale, R_en / reg.e_scale, R_mom / reg.dpi

W_MASS, W_EN, W_MOM, W_IC = 2.0, 0.5, 20.0, 100.0
def lsfvp_loss(model, reg, t_sec_col, cl):
    R_mass, R_en, R_mom = lsfvp_residuals(model, reg, t_sec_col, cl)
    L_mass, L_en, L_mom = (R_mass**2).mean(), (R_en**2).mean(), (R_mom**2).mean()
    return W_MASS*L_mass + W_EN*L_en + W_MOM*L_mom, dict(mass=L_mass, energy=L_en, mom=L_mom)

def ic_loss(model, reg, cl):
    t0 = torch.zeros(1, 1, device=device, dtype=dtype)
    G, hh, _, _ = fields_particles(model, reg, t0, cl)
    return ((G / reg.G0_star - 1.0)**2).mean() + ((hh - reg.h_in) / reg.ns).pow(2).mean()   # холодный стационар = G0* (калибровка Δp)

NT_COL = 32                       # моментов времени на режим на итерацию
def sample_t(reg, n):
    return reg.T_end_s * torch.rand(n, 1, device=device, dtype=dtype)

branch = BranchNetP().to(device=device, dtype=dtype)
PRESETS = {"selftest": dict(adam=50, lbfgs=0), "smoke": dict(adam=3000, lbfgs=200), "full": dict(adam=30000, lbfgs=800)}
PP = PRESETS[RUN_PRESET]
CKPT = "v20_branch_selftest.pt" if FAST else "v20_branch_param.pt"; RESUME = True
history = []
if RESUME and os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=device, weights_only=False); branch.load_state_dict(ck["model"]); history = ck["history"]
    print(f"resume: {CKPT}, {len(history)} итераций — обучение пропущено"); PP = dict(adam=0, lbfgs=0)
opt = torch.optim.Adam(branch.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(PP["adam"], 1), eta_min=1e-4)
tw = time.time()
for it in range(1, PP["adam"] + 1):
    opt.zero_grad(set_to_none=True)
    tot = 0.0; acc = dict(mass=0.0, energy=0.0, mom=0.0); Lic_s = 0.0
    for reg in REG:
        L, parts = lsfvp_loss(branch, reg, sample_t(reg, NT_COL), cloud); Lic = ic_loss(branch, reg, cloud)
        tot = tot + L + W_IC * Lic; Lic_s += float(Lic)
        for k in acc: acc[k] += float(parts[k])
    tot = tot / NR
    tot.backward(); torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0); opt.step(); sched.step()
    history.append(dict(loss=float(tot), ic=Lic_s / NR, **{k: v / NR for k, v in acc.items()}))
    if it % 500 == 0 or it == 1:
        log(f"adam {it:6d}  loss={float(tot):.3e} (mass {acc['mass']/NR:.1e} en {acc['energy']/NR:.1e} mom {acc['mom']/NR:.1e}) ic={Lic_s/NR:.1e}  ({time.time()-tw:.0f} s)")
if PP["lbfgs"] > 0:
    t_fix = [sample_t(reg, NT_COL) for reg in REG]
    lb = torch.optim.LBFGS(branch.parameters(), max_iter=PP["lbfgs"], history_size=50, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(set_to_none=True)
        tot = 0.0
        for reg, tf in zip(REG, t_fix):
            L, _ = lsfvp_loss(branch, reg, tf, cloud); tot = tot + L + W_IC * ic_loss(branch, reg, cloud)
        tot = tot / NR; tot.backward(); return tot
    lb.step(closure); log(f"lbfgs done ({time.time()-tw:.0f} s)")
if PP["adam"] or PP["lbfgs"]:
    torch.save({"model": branch.state_dict(), "history": history, "UPWIND": UPWIND,
                "regimes": [(r.K, r.ns) for r in REG]}, CKPT); print("saved ->", CKPT)
branch = branch.double().eval()
for p_ in branch.parameters(): p_.requires_grad_(False)
'''

C_BRANCH_GATE = r'''# === Ворота ветви: огибающая расхода против TempaFV(r_eos) по каждому режиму (ворота v13: 3 %) ===
@torch.no_grad()
def branch_state(reg, t_sec, cl, model=None):
    """состояние ветви на облаке: U = (h[N], G_in, ∫G dz); G_in — значение на входной грани (донор)"""
    model = branch if model is None else model
    Z = cl.zp.reshape(-1, 1); T = torch.full_like(Z, float(t_sec))
    P1 = torch.full_like(Z, reg.p1); P2 = torch.full_like(Z, reg.p2)
    G_hat, h_hat, _ = model(Z, T, P1, P2)
    G = (reg.G0_star * G_hat).reshape(-1); hh = (reg.h_in + reg.ns * Z * h_hat).reshape(-1)
    return torch.cat([hh, G[:1], (G * cl.Vi).sum().reshape(1)])

print(f"{'Kout':>4} {'Nspc':>5} | {'огибающая, %':>12} | вердикт (ворота 3 %)")
ENV = {}
for reg in REG:
    t_end_env = min(reg.T_end_s, (reg.onset_fv - 50.0) if np.isfinite(reg.onset_fv) else reg.T_end_s)
    tt = np.linspace(0.0, t_end_env, 1500)
    gin = np.array([float(branch_state(reg, t, cloud)[cloud.N]) for t in tt]) * reg.K_FLOW
    tr, gr = reg.ref["t_sec"], reg.ref["Gin_kgs"]; m = (tr <= t_end_env)
    env = 100 * float(np.mean(np.abs(np.interp(tr[m], tt + 2.0, gin) - gr[m])) / np.mean(np.abs(gr[m])))
    ENV[(reg.K, reg.ns)] = env
    log(f"ВЕТВЬ {reg.K:4d} {reg.ns:5.1f} | огибающая {env:6.2f}% | {'PASS' if env < 3.0 else 'FAIL'}")

fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, reg in zip(axes.ravel(), REG):
    t_end_env = reg.T_end_s
    tt = np.linspace(0.0, t_end_env, 1200)
    gin = np.array([float(branch_state(reg, t, cloud)[cloud.N]) for t in tt]) * reg.K_FLOW
    ax.plot(reg.tb, reg.fib, lw=0.6, color="gray", alpha=0.7, label="бейзлайн xlsx")
    ax.plot(reg.ref["t_sec"], reg.ref["Gin_kgs"], lw=0.8, color="tab:orange", label="TempaFV(r_eos)")
    ax.plot(tt + 2.0, gin, lw=1.2, color="tab:blue", label="ветвь сети v20")
    ax.set_title(f"K_out={reg.K}, N_SPC={reg.ns}  ({ENV[(reg.K, reg.ns)]:.2f} %)", fontsize=9)
    ax.set_xlabel("t [s]"); ax.set_ylabel("ṁ [кг/с]"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
'''

# ------------------------------------------------------------------ 4. оператор + оракул
MD_OP = r"""## Компонент 2 — линеаризованный LSFVP-оператор на облаке и точный спектр (оракул)

Та же невязка, что в лоссе ветви, но как функция состояния `U = (h₁…h_N, G_in, I)`, I = ∫G dz, и его
разностной производной по времени: `R(U₁, U₀) = R_c(U₁, (U₁−U₀)/Δt)`, откуда `A = ∂R/∂U₁`, `B = ∂R/∂U₀`,
отображение шага `J = −A⁻¹B` и `λ = ln μ/Δt`. Включение I в состояние обязательно: без него система
второго порядка по времени и порог уезжает (v15: 1804 s против 1727 s — §6 документа v19).
Оракул — полный спектр J (130×130) на том же облаке; он даёт α(t; p), ω(t; p) и порог α = 0 по каждому режиму."""

C_OP = r'''# === Оператор и точный спектр по режимам ===
DT_SEC = 0.1
def step_residual(U1, U0, reg, t1_star, cl, dt_sec=DT_SEC):
    """R(U₁,U₀) ∈ ℝ^{N+2}: (E) донорная энергия на частицах, (M) интегральный импульс, (IG) тождество ∫G = ΣG₁V_i"""
    dt = dt_sec / reg.K_TIME
    N, Vi = cl.N, cl.Vi
    h1, Gin1, IG1 = U1[:N], U1[N], U1[N+1]; h0, Gin0, IG0 = U0[:N], U0[N], U0[N+1]
    rho1, rho0 = rho_of(h1), rho_of(h0); rho_t = (rho1 - rho0) / dt
    G1 = Gin1 - torch.cumsum(rho_t * Vi, 0)                                        # неразрывность (тождество)
    Gm, hm = G1.reshape(1, -1), h1.reshape(1, -1)
    G_f_c = (cl.A_C @ Gm.T).T; sgn = G_f_c
    G_f = torch.where(sgn >= 0, (cl.A_L @ Gm.T).T, (cl.A_R @ Gm.T).T) if UPWIND else G_f_c
    Gh_f = torch.where(sgn >= 0, (cl.A_L @ (Gm*hm).T).T, (cl.A_R @ (Gm*hm).T).T) if UPWIND else (cl.A_C @ (Gm*hm).T).T
    G_f = torch.cat([Gin1.reshape(1, 1), G_f[:, 1:]], 1); Gh_f = torch.cat([G_f[:, :1] * reg.h_in, Gh_f[:, 1:]], 1)
    NQ = float(reg.ph.NQ_prime(torch.tensor([t1_star])).reshape(()))
    R_E = (rho1 * h1 - rho0 * h0) / dt + ((Gh_f[0, 1:] - Gh_f[0, :-1]) / Vi - NQ)
    Gout, rout = G_f[0, -1], rho1[-1]
    dpc = (rho1 / reg.Fr * Vi).sum() + (Lambda_dyn(reg, G1, h1) * G1 * G1.abs() / rho1 * Vi).sum() \
          + 0.5 * reg.kin * Gin1 * Gin1.abs() / reg.rho_in + 0.5 * reg.kout * Gout * Gout.abs() / rout
    R_M = (IG1 - IG0) / dt - (reg.dpi - dpc)
    R_IG = IG1 - (G1 * Vi).sum()
    return torch.cat([R_E / reg.e_scale, (R_M / reg.dpi).reshape(1), R_IG.reshape(1)])

def jacobians(reg, t_sec, cl, dt_sec=DT_SEC, state_fn=None):
    """A, B на ветви: U₀ = u_s(t), U₁ = u_s(t+Δt)"""
    state_fn = (lambda ts, c: branch_state(reg, ts, c)) if state_fn is None else state_fn
    U0, U1 = state_fn(t_sec, cl), state_fn(t_sec + dt_sec, cl)
    t1_star = (t_sec + dt_sec) / reg.K_TIME
    return torch.autograd.functional.jacobian(lambda a, b: step_residual(a, b, reg, t1_star, cl, dt_sec), (U1, U0), vectorize=True)

def lam_from_mu(mu, reg, dt_sec=DT_SEC):
    return torch.log(mu.to(torch.complex128)) / (dt_sec)                        # λ [1/s]

def exact_spectrum(reg, t_sec, cl, n_lead=3, dt_sec=DT_SEC, state_fn=None):
    A, B = jacobians(reg, t_sec, cl, dt_sec, state_fn)
    J = -torch.linalg.solve(A, B)
    mu, V = torch.linalg.eig(J.cpu())
    lam = lam_from_mu(mu, reg, dt_sec); ok = torch.isfinite(lam.real)
    lam, V = lam[ok], V[:, ok]
    order = torch.argsort(lam.real, descending=True)
    return lam[order][:n_lead], V[:, order[:n_lead]], (A, B)

def first_crossing(ts, al):
    k = np.where((al[:-1] < 0) & (al[1:] >= 0))[0]
    if not len(k): return float("nan")
    j = k[0]; return float(ts[j] + (ts[j+1] - ts[j]) * (-al[j]) / (al[j+1] - al[j]))

def sweep_exact(reg, cl, state_fn=None, t_lo=None, t_hi=None, n_coarse=36, refine=5.0):
    t_lo = 0.30 * reg.T_end_s if t_lo is None else t_lo
    t_hi = reg.T_end_s if t_hi is None else t_hi
    n_coarse = 14 if FAST else n_coarse
    cache = {}
    def lead(t):
        if t not in cache:
            lam, _, _ = exact_spectrum(reg, float(t), cl, state_fn=state_fn)
            cache[t] = (float(lam[0].real), abs(float(lam[0].imag)))
        return cache[t]
    ts = np.linspace(t_lo, t_hi, n_coarse)
    al = np.array([lead(t)[0] for t in ts])
    t0c = first_crossing(ts, al)
    if np.isfinite(t0c) and not FAST:                       # сгущение вокруг перехода
        ts = np.unique(np.concatenate([ts, np.arange(max(t_lo, t0c - 120), min(t_hi, t0c + 120), refine)]))
        al = np.array([lead(t)[0] for t in ts])
    om = np.array([lead(t)[1] for t in ts])
    t_star = first_crossing(ts, al)
    w_star = float(np.interp(t_star, ts, om)) if np.isfinite(t_star) else float("nan")
    return dict(t=ts, alpha=al, omega=om, t_star=t_star, w_star=w_star)

t0 = time.time(); log("=== этап: точный спектр (оракул) ===")
EX = {}
print(f"{'Kout':>4} {'Nspc':>5} | {'t* оракул':>9} {'период':>7} {'NTPC*':>6} | {'xlsx t1':>8} {'Tab2':>5} | {'TempaFV onset':>13} {'NTPC_fv':>7}")
for reg in REG:
    s = sweep_exact(reg, cloud); EX[(reg.K, reg.ns)] = s
    per = 2*np.pi/s["w_star"] if s["w_star"] > 0 else float("nan")
    gin = float(branch_state(reg, s["t_star"], cloud)[cloud.N]) * reg.K_FLOW if np.isfinite(s["t_star"]) else float("nan")
    nt = reg.case.beta_pc / reg.case.Cp_pc * reg.P_of_t(s["t_star"]) / gin if np.isfinite(s["t_star"]) else float("nan")
    s["ntpc_star"] = nt; s["period"] = per
    t2 = reg.row["ntpc_table2"]
    print(f"{reg.K:4d} {reg.ns:5.1f} | {s['t_star']:9.1f} {per:7.2f} {nt:6.3f} | {reg.row['t_first']:8.1f} {str(t2):>5} |"
          f" {reg.onset_fv:13.0f} {reg.ntpc_fv:7.3f}", flush=True)
print(f"[{time.time()-t0:.0f} s]")
'''

# ------------------------------------------------------------------ 5. SubspaceNet
MD_SUB = r"""## Компонент 3 — SubspaceNet(z, t; p): подпространственная итерация + Рэлей–Ритц

Сеть выдаёт K = 6 базисных функций на облаке, `Q = qr(Q_raw)` внутри forward (жёсткая ортонормировка,
без штрафов за норму). Лосс — расстояние до цели степенного метода `T = orth(Jᵐ Q)` плюс невязка
инвариантности; неподвижная точка процесса — единственное доминирующее инвариантное подпространство,
в отличие от неподвижных точек одного лосса инвариантности (отрицательный результат v19).
Единственное отличие от v19b: вход и h-части, и скалярной части дополнен p = (p1, p2), а банк
операторов собран по всем восьми режимам."""

C_SUB = r'''# === SubspaceNet(z,t;p) + банк операторов по режимам + обучение подпространственной итерацией ===
K_SUB = 6
class SubspaceNetP(nn.Module):
    """K базисных функций: h-часть q_k(z,t,p) (RFF по z), скалярные части (G_in, ∫G) — MLP по (t,p); QR на облаке"""
    def __init__(self, K=K_SUB, m=16, sigma=2.0, width=64, seed=0):
        super().__init__(); gen = torch.Generator().manual_seed(seed); self.K = K
        self.register_buffer("kz", torch.randn(m, generator=gen).to(dtype) * sigma)
        self.fz = nn.Sequential(nn.Linear(2*m + 4, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                nn.Linear(width, width), nn.Tanh(), nn.Linear(width, K)).to(dtype)
        self.fs = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2*K)).to(dtype)
    def raw(self, cl, t_sec, p1, p2):
        z = cl.zp.reshape(-1, 1); ts = torch.full_like(z, 2.0 * float(t_sec) / T_REF - 1.0)
        P1 = torch.full_like(z, float(p1)); P2 = torch.full_like(z, float(p2))
        arg = 2 * math.pi * z * self.kz.reshape(1, -1)
        qh = self.fz(torch.cat([torch.cos(arg), torch.sin(arg), 2*z - 1, ts, P1, P2], 1))      # (N,K)
        qs = self.fs(torch.cat([ts[:1], P1[:1], P2[:1]], 1)).reshape(2, self.K)                 # (2,K)
        return torch.cat([qh, qs], 0)
    def forward(self, cl, t_sec, p1, p2):
        Q, _ = torch.linalg.qr(self.raw(cl, t_sec, p1, p2)); return Q

def ritz(Q, A, B):
    """S = −(QᵀAQ)⁻¹(QᵀBQ); относительная невязка инвариантности"""
    AQ, BQ = A @ Q, B @ Q
    S = -torch.linalg.solve(Q.T @ AQ, Q.T @ BQ)
    return S, ((BQ + AQ @ S)**2).sum() / (BQ**2).sum()

def ritz_leading(Q, A, B, reg, dt_sec=DT_SEC):
    S, rel = ritz(Q, A, B); mu, C = torch.linalg.eig(S.detach().cpu()); lam = lam_from_mu(mu, reg, dt_sec)
    k = int(torch.argmax(lam.real))
    return lam[k], (Q.detach().cpu().to(torch.complex128) @ C[:, k]), float(rel)

# --- банк (A, B, J) по всем режимам: равномерно по окну + сгущение вокруг порога оракула ---
t0 = time.time(); rng = np.random.default_rng(0)
N_UNI, N_DENSE = (12, 8) if FAST else (130, 70)
BANK = []
for i, reg in enumerate(REG):
    ts_u = rng.uniform(0.30 * reg.T_end_s, reg.T_end_s, N_UNI)
    tstar = EX[(reg.K, reg.ns)]["t_star"]
    ts_d = (rng.uniform(max(50.0, tstar - 100), min(reg.T_end_s, tstar + 100), N_DENSE)
            if np.isfinite(tstar) else rng.uniform(0.7 * reg.T_end_s, reg.T_end_s, N_DENSE))
    for ts in np.sort(np.concatenate([ts_u, ts_d])):
        A, B = jacobians(reg, float(ts), cloud)
        BANK.append((i, float(ts), A, B, -torch.linalg.solve(A, B)))
log(f"банк якобианов: {len(BANK)} пар (режим, момент), {time.time()-t0:.0f} s")

M_POW = 16
def power_target(J, Q, m=M_POW):
    with torch.no_grad():
        T = Q.detach()
        for _ in range(m): T, _ = torch.linalg.qr(J @ T)
    return T
def subspace_dist(Q, T):
    return 1.0 - ((Q.T @ T)**2).sum() / Q.shape[1]

snet = SubspaceNetP().to(device)
SUB_ITERS = {"selftest": 50, "smoke": 500, "full": 6000}[RUN_PRESET]
SCKPT = "v20_subspace_selftest.pt" if FAST else "v20_subspace_param.pt"
opt = torch.optim.Adam(snet.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(SUB_ITERS, 1), eta_min=1e-4)
hist = []; t0 = time.time()
if os.path.exists(SCKPT):
    ck = torch.load(SCKPT, map_location=device, weights_only=False); snet.load_state_dict(ck["model"]); hist = ck["hist"]
    print(f"resume: {SCKPT}, {len(hist)} итераций — обучение пропущено"); SUB_ITERS = 0
for it in range(1, SUB_ITERS + 1):
    idx = rng.choice(len(BANK), 32, replace=False); Lp = 0.0; Li = 0.0
    for j in idx:
        i, ts, A, B, J = BANK[j]; reg = REG[i]
        Q = snet(cloud, ts, reg.p1, reg.p2)
        Lp = Lp + subspace_dist(Q, power_target(J, Q)); _, rel = ritz(Q, A, B); Li = Li + rel
    Lp, Li = Lp / len(idx), Li / len(idx); L = Lp + Li
    opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(snet.parameters(), 1.0); opt.step(); sched.step()
    hist.append((float(Lp.detach()), float(Li.detach())))
    if it % 500 == 0 or it == 1:
        log(f"it {it:5d}  L_pow={float(Lp):.3e}  L_inv={float(Li):.3e}   ({time.time()-t0:.0f} s)")
if SUB_ITERS:
    torch.save({"model": snet.state_dict(), "hist": hist, "K": K_SUB, "regimes": [(r.K, r.ns) for r in REG]}, SCKPT)
    print("saved ->", SCKPT)
if hist:
    hh_ = np.array(hist); plt.figure(figsize=(7, 3))
    plt.semilogy(hh_[:, 0], lw=0.8, label="L_pow (расстояние до orth(J^m Q))"); plt.semilogy(hh_[:, 1], lw=0.8, label="L_inv (инвариантность)")
    plt.xlabel("iteration"); plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
'''

# ------------------------------------------------------------------ 6. валидация
MD_VAL = r"""## Валидация: Ритц против оракула по всем режимам, ворота, карта порога

Ворота те же, что объявлены в v19b: |Δt*| ≤ 10 s против точного спектра, |Δω/ω| ≤ 5 %, sinΘ(ψ, span Q) ≤ 0.05.
Плюс физическая сверка: N_TPC на пороге против табл. 2 Churkin и против видимого onset явного TempaFV."""

C_VAL = r'''# === Ритц по режимам: α(t;p), ω(t;p), порог; сравнение с оракулом и табл. 2 ===
def sweep_ritz(reg, cl, t_grid):
    rows = []
    for ts in t_grid:
        A, B = jacobians(reg, float(ts), cl)
        with torch.no_grad(): Q = snet(cl, float(ts), reg.p1, reg.p2)
        lam, psi, rel = ritz_leading(Q, A, B, reg)
        rows.append((ts, float(lam.real), abs(float(lam.imag)), rel))
    arr = np.array(rows)
    t_star = first_crossing(arr[:, 0], arr[:, 1])
    w_star = float(np.interp(t_star, arr[:, 0], arr[:, 2])) if np.isfinite(t_star) else float("nan")
    return dict(t=arr[:, 0], alpha=arr[:, 1], omega=arr[:, 2], rel=arr[:, 3], t_star=t_star, w_star=w_star)

def sin_theta(psi, Q):
    """угол между точным собственным вектором и подпространством сети"""
    v = psi / torch.linalg.norm(psi); Qc = Q.detach().cpu().to(torch.complex128)
    return float(torch.sqrt(torch.clamp(1.0 - (torch.linalg.norm(Qc.conj().T @ v)**2).real, min=0.0)))

t0 = time.time(); RZ = {}; log("=== этап: Ритц по режимам ===")
print(f"{'Kout':>4} {'Nspc':>5} | {'t* Ритц':>8} {'t* оракул':>9} {'Δt*':>7} | {'период Р':>8} {'период О':>8} {'Δω/ω':>7} | {'sinΘ':>6} {'L_inv':>8} | вердикт")
for reg in REG:
    ex = EX[(reg.K, reg.ns)]
    rz = sweep_ritz(reg, cloud, ex["t"]); RZ[(reg.K, reg.ns)] = rz
    dt_ = rz["t_star"] - ex["t_star"]
    per_r = 2*np.pi/rz["w_star"] if rz["w_star"] > 0 else float("nan")
    per_e = 2*np.pi/ex["w_star"] if ex["w_star"] > 0 else float("nan")
    dw = (rz["w_star"] - ex["w_star"]) / ex["w_star"] if ex["w_star"] > 0 else float("nan")
    t_probe = ex["t_star"] if np.isfinite(ex["t_star"]) else ex["t"][-1]
    lam_e, V_e, (A_, B_) = exact_spectrum(reg, float(t_probe), cloud, n_lead=1)
    with torch.no_grad(): Q_ = snet(cloud, float(t_probe), reg.p1, reg.p2)
    st = sin_theta(V_e[:, 0], Q_); rel = float(np.interp(t_probe, rz["t"], rz["rel"]))
    ok = ("PASS" if (abs(dt_) <= 10.0 and abs(dw) <= 0.05 and st <= 0.05) else "FAIL") if np.isfinite(dt_) \
         else ("— (порога в окне нет)" if not np.isfinite(ex["t_star"]) else "FAIL")
    rz["sin_theta"], rz["dt"], rz["dw"], rz["period"] = st, dt_, dw, per_r
    print(f"{reg.K:4d} {reg.ns:5.1f} | {rz['t_star']:8.1f} {ex['t_star']:9.1f} {dt_:7.1f} | {per_r:8.2f} {per_e:8.2f} {dw:+7.2%} |"
          f" {st:6.3f} {rel:8.1e} | {ok}")
    log(f"РИТЦ {reg.K:4d} {reg.ns:5.1f} | t* {rz['t_star']:8.1f} (оракул {ex['t_star']:8.1f}) | sinΘ {st:.3f} | {ok}")
print(f"[{time.time()-t0:.0f} s]")

# --- физическая сверка: N_TPC на пороге против табл. 2 и видимого onset ---
print(f"\n{'Kout':>4} {'Nspc':>5} | {'NTPC* Ритц':>10} {'NTPC* оракул':>12} {'Tab2':>5} {'NTPC xlsx':>9} | {'t* Ритц':>8} {'onset xlsx':>10} {'onset FV':>9}")
for reg in REG:
    rz, ex = RZ[(reg.K, reg.ns)], EX[(reg.K, reg.ns)]
    def ntpc_at(ts):
        if not np.isfinite(ts): return float("nan")
        gin = float(branch_state(reg, ts, cloud)[cloud.N]) * reg.K_FLOW
        return reg.case.beta_pc / reg.case.Cp_pc * reg.P_of_t(ts) / gin
    rz["ntpc_star"] = ntpc_at(rz["t_star"])
    t2 = reg.row["ntpc_table2"]
    print(f"{reg.K:4d} {reg.ns:5.1f} | {rz['ntpc_star']:10.3f} {ex['ntpc_star']:12.3f} {str(t2):>5} {reg.row['ntpc_first']:9.3f} |"
          f" {rz['t_star']:8.1f} {reg.row['t_first']:10.1f} {reg.onset_fv:9.0f}")

fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, reg in zip(axes.ravel(), REG):
    ex, rz = EX[(reg.K, reg.ns)], RZ[(reg.K, reg.ns)]
    ax.plot(ex["t"], ex["alpha"], "-", color="tab:orange", lw=1.4, label="оракул (полный eig)")
    ax.plot(rz["t"], rz["alpha"], "--", color="tab:blue", lw=1.2, label="Ритц K×K (сеть)")
    ax.axhline(0, color="k", ls=":");
    if np.isfinite(reg.row["t_first"]): ax.axvline(reg.row["t_first"], color="gray", ls="--", lw=0.8, label="onset xlsx")
    ax.set_title(f"K_out={reg.K}, N_SPC={reg.ns}", fontsize=9); ax.set_xlabel("t [s]"); ax.set_ylabel("α [1/s]")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
'''

MD_CONV = r"""## Схемная сходимость порога: Δt → 0 и разрешение облака

У разностной аппроксимации ∂/∂t в операторе есть численное демпфирование `α_Δt ≈ α − ω²Δt/2`
(v19b §3), поэтому абсолютный порог при конечном Δt смещён вправо. Здесь t*(Δt) считается при
трёх Δt и экстраполируется в Δt = 0, и отдельно проверяется независимость от числа частиц.
Это тот самый открытый вопрос схемной зависимости порога (облако 128 → 1727 s против сетки 60
у v15 → 1804 s), поэтому карта ниже даётся и в сыром, и в экстраполированном виде."""

C_CONV = r'''# === Артефакт разностного ∂/∂t: t*(Δt) и порог в пределе Δt→0; сходимость по числу частиц ===
DTS = (0.1, 0.2) if FAST else (0.05, 0.1, 0.2)
STEP = 20.0 if FAST else 5.0
def tstar_at(reg, cl, dt_sec, t_c, half=200.0):
    lo, hi = max(30.0, t_c - half), min(reg.T_end_s, t_c + half)
    ts = np.arange(lo, hi, STEP)
    al = np.array([float(exact_spectrum(reg, float(t), cl, dt_sec=dt_sec)[0][0].real) for t in ts])
    return first_crossing(ts, al)

t0 = time.time(); CONV = {}; log("=== этап: сходимость по Δt и N ===")
print(f"{'Kout':>4} {'Nspc':>5} | " + " ".join(f"{('t*(Δt=%.2f)' % d):>12}" for d in DTS) + f" | {'t* Δt→0':>8} {'NTPC* Δt→0':>10} {'период':>7}")
for reg in REG:
    ex = EX[(reg.K, reg.ns)]; key = (reg.K, reg.ns)
    if not np.isfinite(ex["t_star"]):
        CONV[key] = dict(t_star=float("nan"), ntpc=float("nan")); print(f"{reg.K:4d} {reg.ns:5.1f} | порога в окне нет"); continue
    row_t = [tstar_at(reg, cloud, d, ex["t_star"]) for d in DTS]
    good = [(d, t) for d, t in zip(DTS, row_t) if np.isfinite(t)]
    t0_ = float(np.polyval(np.polyfit([d for d, _ in good], [t for _, t in good], 1), 0.0)) if len(good) >= 2 else float("nan")
    nt0 = float("nan")
    if np.isfinite(t0_):
        gin = float(branch_state(reg, t0_, cloud)[cloud.N]) * reg.K_FLOW
        nt0 = reg.case.beta_pc / reg.case.Cp_pc * reg.P_of_t(t0_) / gin
    per = 2*np.pi/ex["w_star"] if ex["w_star"] > 0 else float("nan")
    CONV[key] = dict(t_star=t0_, ntpc=nt0, by_dt=dict(zip([str(d) for d in DTS], row_t)))
    print(f"{reg.K:4d} {reg.ns:5.1f} | " + " ".join(f"{t:12.1f}" for t in row_t) + f" | {t0_:8.1f} {nt0:10.3f} {per:7.2f}", flush=True)

print(f"\nсходимость по числу частиц (Δt = {DT_SEC} s):")
NN = (60, 128) if FAST else (60, 128, 200)
CLOUDS_N = {n: (cloud if n == cloud.N else build_cloud(n, 0.0)) for n in NN}
print(f"{'Kout':>4} {'Nspc':>5} | " + " ".join(f"{('N=%d' % n):>9}" for n in NN))
for reg in REG:
    ex = EX[(reg.K, reg.ns)]
    if not np.isfinite(ex["t_star"]): print(f"{reg.K:4d} {reg.ns:5.1f} | порога в окне нет"); continue
    row_t = [tstar_at(reg, cl, DT_SEC, ex["t_star"]) for cl in CLOUDS_N.values()]
    CONV[(reg.K, reg.ns)]["by_N"] = dict(zip([str(n) for n in NN], row_t))
    print(f"{reg.K:4d} {reg.ns:5.1f} | " + " ".join(f"{t:9.1f}" for t in row_t), flush=True)
print(f"[{time.time()-t0:.0f} s]")
'''

C_MAP = r'''# === Бессеточность и карта границы устойчивости по плоскости (N_SPC, K_out) ===
# (1) та же обученная сеть на джиттер-облаке и на облаке другого размера — операторы пересобраны, сети не переобучались
reg0 = [r for r in REG if (r.K, r.ns) == (20, 2.0)][0]
for cl, lab in [(build_cloud(128, jitter=0.45, seed=1), "джиттер 0.45h, 128"), (build_cloud(200, jitter=0.3, seed=2), "200 частиц, джиттер 0.3h")]:
    ex_c = sweep_exact(reg0, cl); rz_c = sweep_ritz(reg0, cl, ex_c["t"])
    print(f"{lab:28s}: t* Ритц {rz_c['t_star']:7.1f} vs оракул {ex_c['t_star']:7.1f} s, период {2*np.pi/rz_c['w_star']:.2f} vs {2*np.pi/ex_c['w_star']:.2f} s")

# (2) непрерывность по p: Δp по тому же правилу (рабочая точка), рампа — универсальная 21.336 Вт/с
def make_reg_p(ns, K, mdot0=None, t_end_s=3600.0):
    """режим в произвольной точке плоскости: холодный расход интерполируется по известным восьми, Δp — из холодного баланса"""
    ns_known = np.array([0.5, 1.0, 1.5, 2.0, 2.5]); md_known = np.array([0.078855, 0.086924, 0.091312, 0.094321, 0.096078])
    mdot0 = float(np.interp(ns, ns_known, md_known)) if mdot0 is None else mdot0
    tb_ = np.array([0.0, t_end_s]); Pb_ = np.array([0.0, 21.336 * t_end_s])
    frc = Forcing(time=tb_ + 2.0, tau=tb_, power=Pb_, flow_in=np.full(2, np.nan), flow_out=np.full(2, np.nan),
                  ntpc=np.full(2, np.nan), mdot0=mdot0)
    cs0 = dataclasses.replace(Case.build(frc, eos, nspc=ns, alpha=0.02), kout=float(K))
    ph0 = Physics(model=None, eos=eos, mu_spline=mu_spline, case=cs0, forcing=frc, alpha=0.02)
    ph0.eos25 = physics.eos25; ph0.distributed_friction = physics.distributed_friction
    fv0 = TempaFV(ph0, cs0, N=60, friction="blasius", acc=0.0, cons=True, eos_corr=r_eos)
    g0 = cs0.G0_star
    dpi = float(fv0._dpc(g0, np.full(60, g0), np.full(60, fv0.rho_in), np.full(60, fv0.h_in)))
    cs = dataclasses.replace(cs0, dpi_star=dpi, dp_ch=dpi * cs0.rho_pc * cs0.w0**2, mom_mid_scale=max(abs(dpi), 1.0))
    ph = Physics(model=None, eos=eos, mu_spline=mu_spline, case=cs, forcing=frc, alpha=0.02)
    ph.eos25 = physics.eos25; ph.distributed_friction = physics.distributed_friction
    c = make_case_friction(cs, "blasius"); p1, p2 = p_of(ns, K); h_in = -ns
    r = SimpleNamespace(K=K, ns=ns, case=c, ph=ph, K_TIME=c.L / c.w0, K_FLOW=c.rho_pc * c.w0 * c.A, h_in=h_in,
                        rho_in=float(rho_of(torch.tensor([h_in], dtype=dtype, device=device))[0]),
                        G0_star=c.G0_star, Fr=c.Fr, kin=c.kin, kout=c.kout, dpi=dpi, e_scale=c.energy_scale,
                        m_scale=c.mass_scale, T_end_s=t_end_s, p1=p1, p2=p2,
                        row=dict(t_first=float("nan"), ntpc_table2=None, ntpc_first=float("nan")))
    r.P_of_t = lambda ts: 21.336 * ts
    return r

print("\nкарта: N_TPC на линейном пороге (универсальная рампа 21.336 Вт/с от нуля)")
K_MAP = [20.0] if FAST else [2.0, 5.0, 10.0, 20.0]
NS_MAP = [1.75] if FAST else [0.75, 1.25, 1.75, 2.25]
print(f"{'Kout':>5} " + " ".join(f"{ns:>7.2f}" for ns in NS_MAP))
MAP = {}
for K in K_MAP:
    row_s = f"{K:5.0f} "
    for ns in NS_MAP:
        rp = make_reg_p(ns, K)
        ex_p = sweep_exact(rp, cloud, n_coarse=30)
        nt = float("nan")
        if np.isfinite(ex_p["t_star"]):
            gin = float(branch_state(rp, ex_p["t_star"], cloud)[cloud.N]) * rp.K_FLOW
            nt = rp.case.beta_pc / rp.case.Cp_pc * rp.P_of_t(ex_p["t_star"]) / gin
        MAP[(K, ns)] = dict(t_star=ex_p["t_star"], ntpc=nt, w=ex_p["w_star"])
        row_s += f" {nt:7.3f}"
    print(row_s, flush=True)

# --- итоговая сводка в json ---
summary = dict(
    regimes=[dict(Kout=r.K, Nspc=r.ns, dp_cal_kPa=r.dpi * r.case.rho_pc * r.case.w0**2 / 1e3,
                  env_pct=ENV[(r.K, r.ns)], t_star_exact=EX[(r.K, r.ns)]["t_star"],
                  t_star_ritz=RZ[(r.K, r.ns)]["t_star"], period_ritz=RZ[(r.K, r.ns)]["period"],
                  sin_theta=RZ[(r.K, r.ns)]["sin_theta"], ntpc_star_ritz=RZ[(r.K, r.ns)]["ntpc_star"],
                  ntpc_star_exact=EX[(r.K, r.ns)]["ntpc_star"], ntpc_table2=r.row["ntpc_table2"],
                  t_first_xlsx=r.row["t_first"], onset_fv=r.onset_fv,
                  t_star_dt0=CONV[(r.K, r.ns)]["t_star"], ntpc_star_dt0=CONV[(r.K, r.ns)]["ntpc"],
                  conv=CONV[(r.K, r.ns)]) for r in REG],
    map={f"K{K}_ns{ns}": v for (K, ns), v in MAP.items()})
json.dump(summary, open("v20_results.json", "w"), indent=1, default=float)
log("saved -> v20_results.json  ГОТОВО")
'''

MD_CONC = r"""### Выводы (заполняются прогоном)

Что проверяется: (1) калибровка Δp по холодной рабочей точке открывает ось K_out — эталон TempaFV
воспроизводит холодный расход всех восьми режимов; (2) одна ветвь `(z, t; p)` держит все восемь режимов
в воротах огибающей; (3) точный спектр линеаризованного LSFVP-оператора с состоянием `(h, G_in, I)`
даёт порог и период по каждому режиму — сверка с табл. 2 Churkin; (4) `SubspaceNet(z, t; p)` воспроизводит
α(t; p), ω(t; p) и порог Ритцем K×K во всех режимах сразу; (5) непрерывность по p — карта N_TPC на
линейном пороге в промежуточных точках плоскости, без единого марша."""

cells = base + [
    md(HEAD),
    md("## Режимы TEMPA-SC: восемь файлов, калибровка Δp, эталон"),
    code(C_REG),
    code(C_FVREF),
    md("## Облако частиц, общие замыкания, параметрические координаты режима"),
    code(C_CLOUD),
    md(MD_BRANCH),
    code(C_BRANCH),
    code(C_BRANCH_GATE),
    md(MD_OP),
    code(C_OP),
    md(MD_SUB),
    code(C_SUB),
    md(MD_VAL),
    code(C_VAL),
    md(MD_CONV),
    code(C_CONV),
    code(C_MAP),
    md(MD_CONC),
]

import uuid
for c in cells:
    c.setdefault("id", uuid.uuid4().hex[:8])
nb_out = dict(cells=cells, metadata=nb["metadata"], nbformat=nb["nbformat"], nbformat_minor=nb["nbformat_minor"])
json.dump(nb_out, open(DST, "w"), ensure_ascii=False, indent=1)
print(f"{DST}: {len(cells)} ячеек ({len(base)} из базы v19b + {len(cells)-len(base)} новых)")
