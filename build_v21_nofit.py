"""Сборка v21_landau.py — слабонелинейный анализ (Стюарт–Ландау) поверх гладкой ветви PINN v13.
Только сеть v13 + невязка LSFVP; никакого интегрирования (TempaFV используется лишь как
контейнер констант Case/tab — метод .run() не вызывается)."""
import json, re

nb = json.load(open("pinn_v19b_subspace_power.ipynb"))
base = "\n\n".join("".join(c["source"]) for c in nb["cells"][:21] if c["cell_type"] == "code")
cloud_cell = "".join(nb["cells"][21]["source"])          # облако + МНК-операторы граней
const_cell = "".join(nb["cells"][22]["source"])          # case_fv, tab, K_TIME, rho_of, Lambda_dyn (табличные)

HEAD = r'''
# ==================================================================================
# v21 — уравнение Стюарта–Ландау из гладкой ветви PINN v13
# ==================================================================================
import numpy as np, torch, math, time, os, scipy.linalg
from scipy.interpolate import make_interp_spline, PPoly
from torch.func import jvp
torch.set_grad_enabled(True)
CD = torch.complex128
'''

SMOOTH = r'''
# --------------------------------------------------------------------------------
# C4-гладкие замыкания: ρ*(h*) и μ(h) как полиномиальные сплайны 5-й степени в torch.
# Обязательно: кусочно-линейная табуляция даёт ρ'' ≡ 0, а вся нелинейность DWO — в
# кривизне ρ(h) у псевдокритической точки. Для N₂/N₃ нужен C⁴.
# --------------------------------------------------------------------------------
def _ppoly_torch(x, y, k=5):
    pp = PPoly.from_spline(make_interp_spline(x, y, k=k))
    xb = torch.tensor(pp.x, dtype=dtype, device=device)
    cf = torch.tensor(pp.c, dtype=dtype, device=device)          # (k+1, nint)
    keep = torch.isfinite(cf).all(0)
    return xb, cf, keep

class SmoothFn:
    """значение и производные полиномиального сплайна; autograd проходит через полином"""
    def __init__(self, x, y, k=5):
        pp = PPoly.from_spline(make_interp_spline(np.asarray(x, float), np.asarray(y, float), k=k))
        self.x = torch.tensor(pp.x, dtype=dtype, device=device)
        self.c = torch.tensor(pp.c, dtype=dtype, device=device)
        self.n = self.c.shape[1]
        self.lo, self.hi = float(pp.x[0]), float(pp.x[-1])
    def __call__(self, h, order=0):
        c = self.c
        for _ in range(order):                                    # производная полинома по кускам
            deg = c.shape[0] - 1
            if deg == 0: return torch.zeros_like(h)
            c = c[:-1] * torch.arange(deg, 0, -1, dtype=dtype, device=device).reshape(-1, 1)
        hc = h.clamp(self.lo + 1e-9, self.hi - 1e-9)
        i = (torch.searchsorted(self.x, hc.detach().contiguous(), right=True) - 1).clamp(0, self.n - 1)
        dx = hc - self.x[i]
        out = torch.zeros_like(hc)
        for k in range(c.shape[0]):
            out = out * dx + c[k, i]
        return out

_hs_np = np.asarray(tab.hs)
_rho_np = np.asarray(tab.rho_sp(tab.hs) * r_eos(tab.hs))
RHO = SmoothFn(_hs_np, _rho_np, k=5)
MU = SmoothFn(np.asarray(mu_spline.h_grid), np.asarray(mu_spline.mu_grid), k=5)

def rho_s(h):  return RHO(h, 0)
def chi_s(h):  return RHO(h, 1)

_chk = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=dtype, device=device)
print("контроль гладкой EOS (ρ*, dρ*/dh*, d²ρ*/dh²):")
for v, a, b, c in zip(_chk.tolist(), rho_s(_chk).tolist(), chi_s(_chk).tolist(), RHO(_chk, 2).tolist()):
    print(f"   h*={v:+5.1f}  rho*={a:8.4f}  chi={b:9.4f}  d2rho={c:10.3f}   (табличная rho*={float(rho_of(torch.tensor([v],dtype=dtype,device=device))[0]):8.4f})")
'''

BRANCH = r'''
# --------------------------------------------------------------------------------
# Ветвь PINN v13 и её состояние U = (h, G_in, I) вместе с U̇ — обе автоградом по t
# --------------------------------------------------------------------------------
import torch.nn as nn
class SmoothPINN(nn.Module):
    def __init__(self, t_end_star, width=128, depth=6, activation="tanh"):
        super().__init__(); self.t_end_star = float(t_end_star); act = nn.Tanh if activation == "tanh" else nn.SiLU
        layers = []; in_dim = 2
        for i in range(depth): layers += [nn.Linear(in_dim if i == 0 else width, width), act()]
        self.net = nn.Sequential(*layers); self.head = nn.Linear(width, 3)
    def forward(self, z, t):
        x = torch.cat([2.0 * z - 1.0, 2.0 * t / self.t_end_star - 1.0], dim=1); y = self.head(self.net(x))
        return y[:, 0:1], y[:, 1:2], y[:, 2:3]

T_END = (2100.0 - 2.0) / K_TIME
branch = SmoothPINN(t_end_star=T_END).to(device)
_ck = torch.load("v13_upwind_lsfvp_up.pt", map_location=device, weights_only=False)
branch.load_state_dict(_ck["model"]); branch = branch.double().eval()
for p_ in branch.parameters(): p_.requires_grad_(False)
print(f"\nветвь v13: {len(_ck['history'])} итераций, UPWIND={_ck.get('UPWIND')}, режим K_out={case_fv.kout:.0f}, N_SPC={case_fv.nspc}")

N = cloud.N; Vi = cloud.Vi; NS = N + 2

def branch_UV(t_sec):
    """U = (h, G_in, I) и U̇ = dU/dt*  — производные по времени автоградом сети.
       I берётся согласованно с неразрывностью: G(z) = G_in − ∫ρ_t, I = ∫G dz."""
    ts = torch.tensor([[(t_sec - 2.0) / K_TIME]], dtype=dtype, device=device).requires_grad_(True)
    Z = cloud.zp.reshape(-1, 1)
    T = ts.expand(N, 1)
    G_hat, h_hat, _ = branch(Z, T)
    h = (h_in + case_fv.nspc * Z * h_hat).reshape(-1)
    Gnet = (case_fv.G0_star * G_hat).reshape(-1)
    def dt_of(y):
        return torch.autograd.grad(y, ts, torch.ones_like(y).reshape(-1, 1).sum(1, keepdim=True) * 0 + 1.0,
                                   create_graph=True, retain_graph=True)[0]
    # покомпонентные ∂/∂t: grad от суммы с весами-единичными векторами
    h_t = torch.stack([torch.autograd.grad(h[i], ts, retain_graph=True, create_graph=True)[0].reshape(()) for i in range(N)])
    Gin = Gnet[0]
    Gin_t = torch.autograd.grad(Gnet[0], ts, retain_graph=True, create_graph=True)[0].reshape(())
    rho_t = chi_s(h) * h_t
    G = Gin - torch.cumsum(rho_t * Vi, 0)
    I = (G * Vi).sum()
    I_t = torch.autograd.grad(I, ts, retain_graph=True, create_graph=True)[0].reshape(())
    U = torch.cat([h, Gin.reshape(1), I.reshape(1)]).detach()
    V = torch.cat([h_t, Gin_t.reshape(1), I_t.reshape(1)]).detach()
    return U, V

def branch_UV_fast(t_sec, eps=1e-4):
    """то же, но ∂/∂t одним обратным проходом через jacrev по скалярному t (быстрее покомпонентного)"""
    def state(ts_scalar):
        Z = cloud.zp.reshape(-1, 1)
        T = ts_scalar.reshape(1, 1).expand(N, 1)
        G_hat, h_hat, _ = branch(Z, T)
        h = (h_in + case_fv.nspc * Z * h_hat).reshape(-1)
        Gin = (case_fv.G0_star * G_hat).reshape(-1)[0]
        return h, Gin
    ts = torch.tensor((t_sec - 2.0) / K_TIME, dtype=dtype, device=device)
    (h, Gin), (h_t, Gin_t) = jvp(state, (ts,), (torch.ones((), dtype=dtype, device=device),))
    # I и I_t — через неразрывность, ещё один jvp (нужен h_tt)
    def state2(ts_scalar):
        h_, Gin_ = state(ts_scalar)
        return h_, Gin_
    def rho_t_of(ts_scalar):
        (h_, Gin_), (h_t_, Gin_t_) = jvp(state2, (ts_scalar,), (torch.ones((), dtype=dtype, device=device),))
        rt = chi_s(h_) * h_t_
        G_ = Gin_ - torch.cumsum(rt * Vi, 0)
        return (G_ * Vi).sum()
    I, I_t = jvp(rho_t_of, (ts,), (torch.ones((), dtype=dtype, device=device),))
    U = torch.cat([h, Gin.reshape(1), I.reshape(1)]).detach()
    V = torch.cat([h_t, Gin_t.reshape(1), I_t.reshape(1)]).detach()
    return U, V
'''

RESID = r'''
# --------------------------------------------------------------------------------
# Невязка LSFVP v13 как функция (U, U̇). Никакого Δt: производная по времени — аргумент.
# --------------------------------------------------------------------------------
def NQ_at(t_sec):
    return float(physics.NQ_prime(torch.tensor([(t_sec - 2.0) / K_TIME])).reshape(()))

def Lambda_s(G, h):
    c = case_fv
    h_abs = c.h_pc + c.Cp_pc / c.beta_pc * h.clamp(tab.h_lo, tab.h_hi)
    mu = MU(h_abs.clamp(MU.lo + 1e-9, MU.hi - 1e-9))
    Re = torch.clamp(c.rho_pc * c.w0 * torch.sqrt(G * G + 1e-12) * c.Dh / mu, min=1.0)
    s = torch.sigmoid((Re - 2300.0) / 200.0)
    return ((1 - s) * 64.0 / Re + s * 0.3164 / Re**0.25) * c.L / (2.0 * c.Dh)

def R_state(U, Ud, NQ):
    """R(U, U̇) ∈ ℝ^{N+2}: (E) донорная энергия, (M) интегральный импульс, (IG) ∫G = I"""
    c = case_fv
    h, Gin, I = U[:N], U[N], U[N + 1]
    h_t, Gin_t, I_t = Ud[:N], Ud[N], Ud[N + 1]
    rho = rho_s(h); rho_t = chi_s(h) * h_t
    G = Gin - torch.cumsum(rho_t * Vi, 0)
    Gm, hm = G.reshape(1, -1), h.reshape(1, -1)
    sgn = (cloud.A_C @ Gm.T).T
    G_f = torch.where(sgn >= 0, (cloud.A_L @ Gm.T).T, (cloud.A_R @ Gm.T).T)
    Gh_f = torch.where(sgn >= 0, (cloud.A_L @ (Gm * hm).T).T, (cloud.A_R @ (Gm * hm).T).T)
    G_f = torch.cat([Gin.reshape(1, 1), G_f[:, 1:]], 1)
    Gh_f = torch.cat([G_f[:, :1] * h_in, Gh_f[:, 1:]], 1)
    R_E = (rho * h_t + h * rho_t) + (Gh_f[0, 1:] - Gh_f[0, :-1]) / Vi - NQ
    Gout, rout = G_f[0, -1], rho[-1]
    dpc = (rho / c.Fr * Vi).sum() + (Lambda_s(G, h) * G * G.abs() / rho * Vi).sum() \
          + 0.5 * c.kin * Gin * Gin.abs() / rho_in + 0.5 * c.kout * Gout * Gout.abs() / rout
    R_M = I_t - (c.dpi_star - dpc)
    R_IG = I - (G * Vi).sum()
    return torch.cat([R_E / c.energy_scale, (R_M / c.dpi_star).reshape(1), R_IG.reshape(1)])

def make_RX(NQ):
    """R как функция X = (U, U̇) ∈ ℝ^{2(N+2)} — удобно для кратных jvp"""
    def RX(X): return R_state(X[:NS], X[NS:], NQ)
    return RX
'''

WNL = r'''
# --------------------------------------------------------------------------------
# Пучок (λM + F), сопряжённая мода, второй порядок, коэффициент Ландау
# --------------------------------------------------------------------------------
def D1(RX, X0, a):  return jvp(RX, (X0,), (a,))[1]
def D2(RX, X0, a, b): return jvp(lambda X: D1(RX, X, a), (X0,), (b,))[1]
def D3(RX, X0, a, b, c): return jvp(lambda X: D2(RX, X, a, b), (X0,), (c,))[1]

def D2c(RX, X0, a, b):
    """билинейная форма на комплексных направлениях (продолжение по полилинейности)"""
    ar, ai, br, bi = a.real.contiguous(), a.imag.contiguous(), b.real.contiguous(), b.imag.contiguous()
    re = D2(RX, X0, ar, br) - D2(RX, X0, ai, bi)
    im = D2(RX, X0, ar, bi) + D2(RX, X0, ai, br)
    return torch.complex(re, im)

def D3c(RX, X0, a, b, c):
    ar, ai = a.real.contiguous(), a.imag.contiguous()
    br, bi = b.real.contiguous(), b.imag.contiguous()
    cr, ci = c.real.contiguous(), c.imag.contiguous()
    re = D3(RX, X0, ar, br, cr) - D3(RX, X0, ai, bi, cr) - D3(RX, X0, ai, br, ci) - D3(RX, X0, ar, bi, ci)
    im = D3(RX, X0, ai, br, cr) + D3(RX, X0, ar, bi, cr) + D3(RX, X0, ar, br, ci) - D3(RX, X0, ai, bi, ci)
    return torch.complex(re, im)

# BASE: 'fix' — истинная неподвижная точка R(U,0)=0 (стандартная база линеаризации);
#       'drift' — R(U,V0)=0 с U̇ от сети;  'net' — сырое состояние сети
BASE = os.environ.get("V21_BASE", "fix")
def newton_base(U0, V0, NQ, iters=6):
    """Ньютон по U при заданной U̇; для 'fix' U̇ = 0 (квазистационарная неподвижная точка)"""
    Vt = torch.zeros_like(V0) if BASE == "fix" else V0
    U = U0.clone().detach()
    for _ in range(iters):
        Rv = R_state(U.requires_grad_(True), Vt, NQ).detach()
        Jv = torch.autograd.functional.jacobian(lambda x: R_state(x, Vt, NQ), U.detach(), vectorize=True)
        U = (U.detach() + torch.linalg.solve(Jv, -Rv)).detach()
    return U, Vt

def pencil(t_sec):
    """M, F, спектр пучка (QZ) в 1/с; состояние ветви; невязка ветви"""
    U0, V0 = branch_UV_fast(t_sec)
    NQ = NQ_at(t_sec); RX = make_RX(NQ)
    Unet = U0.clone()
    if BASE != "net": U0, V0 = newton_base(U0, V0, NQ)
    X0 = torch.cat([U0, V0]).detach()
    dev_state = float((U0 - Unet).norm() / Unet.norm())
    dev_flow = float(abs(U0[N] - Unet[N]) / abs(Unet[N]))
    J = torch.autograd.functional.jacobian(RX, X0, vectorize=True)      # (NS, 2NS)
    F, M = J[:, :NS], J[:, NS:]
    R0 = RX(X0)
    Fn, Mn = F.cpu().numpy(), M.cpu().numpy()
    w, VR = scipy.linalg.eig(Fn, -Mn)                                    # (λM+F)v=0
    fin = np.isfinite(w)
    lam = w[fin] / K_TIME                                                # 1/с
    VR = VR[:, fin]
    o = np.argsort(-lam.real)
    return dict(U0=U0, V0=V0, X0=X0, RX=RX, F=F, M=M, R0=R0, dev_state=dev_state, dev_flow=dev_flow,
                lam=lam[o], V=VR[:, o], Fn=Fn, Mn=Mn)

def modes(P, k=0):
    """ведущая пара: λ, ψ (правый нуль-вектор), ψ† (левый), нормировка ⟨ψ†,Mψ⟩=1"""
    lam = P["lam"][k]
    if lam.imag < 0: lam = np.conj(lam)      # из пары α±iω всегда берём Im λ > 0 (иначе l выходит сопряжённым)
    lam_star = lam * K_TIME                                              # в единицах t*
    A = lam_star * P["Mn"] + P["Fn"]
    Us, Ss, Vh = np.linalg.svd(A)
    psi = Vh[-1].conj()                                                  # правый нуль-вектор
    psid = Us[:, -1]                                                     # левый нуль-вектор
    i0 = int(np.argmax(np.abs(psi[:N])))                                 # калибровка: max|ψ_h| = 1, фаза 0
    psi = psi / psi[i0]
    nrm = psid.conj() @ (P["Mn"] @ psi)
    psid = psid / np.conj(nrm)
    return lam, psi, psid, float(Ss[-1] / Ss[0])

def landau(t_sec, verbose=True):
    """коэффициент Ландау l из (U, U̇): второй порядок + резонансный третий"""
    P = pencil(t_sec); lam, psi, psid, sv = modes(P)
    lam_s = lam * K_TIME                                                  # в t*
    X0, RX = P["X0"], P["RX"]
    tc = lambda v: torch.tensor(v, dtype=CD, device=device)
    def Xh(vec, mult):                                                    # направление (u, u̇) для гармоники
        u = tc(vec); return torch.cat([u, mult * u])
    Xp = Xh(psi, lam_s)                                                   # первая гармоника
    Xm = Xp.conj()
    Q_pp = 0.5 * D2c(RX, X0, Xp, Xp)                                      # Q[ψ,ψ]
    Q_pm = 0.5 * D2c(RX, X0, Xp, Xm)                                      # Q[ψ,ψ̄]
    Fc = P["Fn"].astype(np.complex128); Mc = P["Mn"].astype(np.complex128)
    u20 = np.linalg.solve(Fc, -2.0 * Q_pm.cpu().numpy())                  # F u₂₀ = −2Q[ψ,ψ̄]
    A22 = 2.0 * lam_s * Mc + Fc
    u22 = np.linalg.solve(A22, -Q_pp.cpu().numpy())                       # (2λM+F) u₂₂ = −Q[ψ,ψ]
    X20 = Xh(u20, 0.0 + 0j)
    X22 = Xh(u22, 2.0 * lam_s)
    Q_p20 = 0.5 * D2c(RX, X0, Xp, X20)
    Q_m22 = 0.5 * D2c(RX, X0, Xm, X22)
    C_ppm = (1.0 / 6.0) * D3c(RX, X0, Xp, Xp, Xm)
    rhs = (2.0 * Q_p20 + 2.0 * Q_m22 + 3.0 * C_ppm).cpu().numpy()
    l = complex(psid.conj() @ rhs)                                        # ⟨ψ†,Mψ⟩ = 1 по нормировке
    l_sec = l / K_TIME                                                    # 1/с на единицу |A|²
    out = dict(t=t_sec, lam=lam, alpha=lam.real, omega=abs(lam.imag), psi=psi, psid=psid,
               u20=u20, u22=u22, l=l_sec, R0=float(P["R0"].abs().max()),
               cond22=float(np.linalg.cond(A22)), condF=float(np.linalg.cond(Fc)), sv=sv,
               nrm_check=complex(psid.conj() @ (P["Mn"] @ psi)))
    if verbose:
        print(f"t={t_sec:7.1f} s | α={out['alpha']:+.5f} 1/с  ω={out['omega']:.4f} рад/с  T={2*np.pi/out['omega']:.3f} с"
              f" | l = {l_sec.real:+.4e} {l_sec.imag:+.4e}i | ‖R₀‖∞={out['R0']:.2e}"
              f" | cond(F)={out['condF']:.1e} cond(2λM+F)={out['cond22']:.1e}", flush=True)
    return out
'''


PLOTS = r"""
# ==================================================================================
# Честное решение уравнения Стюарта-Ландау: ничего не подгоняется под бейзлайн.
#   Свободных параметров ноль. Начальное условие для A(t) НЕ подбирается:
#   основная кривая - насыщенное (адиабатическое) решение |A|^2 = alpha/Re l,
#   которое начального условия не требует вообще.
# ==================================================================================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("\n[1] свип по пучку: alpha(t), omega(t), база")
TS = np.arange(1500.0, 2000.0, 5.0)
AL, OM, GB = [], [], []
for ts in TS:
    P = pencil(float(ts)); lam = P["lam"][0]
    if lam.imag < 0: lam = np.conj(lam)
    AL.append(lam.real); OM.append(abs(lam.imag)); GB.append(float(P["U0"][N]))
AL, OM, GB = np.array(AL), np.array(OM), np.array(GB)
k = np.where((AL[:-1] < 0) & (AL[1:] >= 0))[0]
tstar = float(TS[k[0]] + (TS[1]-TS[0]) * (-AL[k[0]]) / (AL[k[0]+1] - AL[k[0]]))
print(f"    t* = {tstar:.1f} с, период у порога {2*np.pi/np.interp(tstar,TS,OM):.3f} с")

print("[2] коэффициент Ландау в точке порога (канонический)")
L0 = landau(tstar, verbose=True)
psi, u20, u22, lc = L0["psi"], L0["u20"], L0["u22"], L0["l"]
lr, li = lc.real, lc.imag

# ---------------- насыщенное решение: |A|^2 = alpha/Re l, фаза = интеграл omega_nl ----------
dt = 0.005
tt = np.arange(tstar, 1990.0, dt)
al_i = np.interp(tt, TS, AL); om_i = np.interp(tt, TS, OM)
Amod = np.sqrt(np.clip(al_i, 0.0, None) / lr)               # адиабатическая амплитуда
om_nl = om_i - li * Amod**2                                  # нелинейный сдвиг частоты
theta = np.cumsum(om_nl) * dt
A_sat = Amod * np.exp(1j*theta)

def mdot_of(t_arr, A):
    base = np.interp(t_arr, TS, GB)
    d = 2*np.real(A*psi[N]) + np.abs(A)**2*np.real(u20[N]) + 2*np.real(A**2*u22[N])
    return (base + d) * K_FLOW

pp_sat = 4*Amod*abs(psi[N])*K_FLOW                            # размах по первой гармонике

# граница применимости куба: вклад второго порядка = 30% от первого
r2 = (Amod**2*abs(u20[N]) + 2*Amod**2*abs(u22[N])) / np.maximum(2*Amod*abs(psi[N]), 1e-30)
t_valid = tt[np.argmax(r2 > 0.3)] if (r2 > 0.3).any() else tt[-1]
print(f"    граница применимости кубического усечения (2-й порядок = 30% от 1-го): t = {t_valid:.0f} с")

# ---------------- решение задачи Коши: НЕ подгоняется, просто объявленное н.у. --------------
def integrate(eps, t0, t1=1990.0, dt=0.005):
    t_ = np.arange(t0, t1, dt); A = np.zeros(len(t_), complex); A[0] = eps
    a_i = lambda t: np.interp(t, TS, AL); w_i = lambda t: np.interp(t, TS, OM)
    f = lambda t, a: (a_i(t) + 1j*w_i(t))*a - lc*abs(a)**2*a
    for j_ in range(len(t_)-1):
        t, a = t_[j_], A[j_]
        k1 = f(t,a); k2 = f(t+dt/2,a+dt/2*k1); k3 = f(t+dt/2,a+dt/2*k2); k4 = f(t+dt,a+dt*k3)
        A[j_+1] = a + dt/6*(k1+2*k2+2*k3+k4)
    return t_, A
IVP = {e: integrate(e, tstar) for e in (1e-6, 1e-4, 1e-2)}    # н.у. в точке порога, три объявленных значения

def envelope(t, y, win=12.0, t_from=200.0):
    tu = np.arange(max(t[0], t_from), t[-1], 0.1); yu = np.interp(tu, t, y)
    n = int(win/0.1); pp = np.array([np.ptp(yu[max(0,j-n//2):j+n//2+1]) for j in range(len(tu))])
    return tu, pp
te, pe = envelope(tb, fib)

# ==================================== РИСУНОК ====================================
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1], hspace=0.34, wspace=0.22)

ax = fig.add_subplot(gs[0, :])
ax.plot(tb, fib, lw=0.7, color="0.45", label="TEMPA-SC (бейзлайн Churkin)")
m = tt <= 1830
ax.plot(tt[m], mdot_of(tt[m], A_sat[m]), lw=0.8, color="tab:blue",
        label="Ландау, насыщенное решение |A|=√(α/Re l) — свободных параметров нет")
ax.plot(TS, GB*K_FLOW, lw=1.6, ls="--", color="tab:red", label="квазистационарная база (неподвижная точка)")
ax.axvline(tstar, color="tab:green", ls=":", lw=1.5, label=f"линейный порог t*={tstar:.0f} с")
ax.axvspan(t_valid, 1830, color="0.85", alpha=0.5, label="вне применимости куба")
ax.set_xlim(1600, 1830); ax.set_xlabel("t [с]"); ax.set_ylabel("ṁ вход [кг/с]")
ax.set_title(f"Уравнение Ландау без подгонки против TEMPA-SC  (K_out={case_fv.kout:.0f}, N_SPC={case_fv.nspc})")
ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2, loc="lower left")

ax = fig.add_subplot(gs[1, 0])
ax.plot(tb, fib, lw=1.2, color="0.45", label="TEMPA-SC")
ax.plot(tt, mdot_of(tt, A_sat), lw=1.2, color="tab:blue", label="Ландау (насыщение)")
ax.set_xlim(1770, 1800); ax.set_xlabel("t [с]"); ax.set_ylabel("ṁ вход [кг/с]")
ax.set_title("как есть, без сдвига: период совпадает, фаза произвольна", fontsize=10)
ax.grid(alpha=0.3); ax.legend(fontsize=8)

ax = fig.add_subplot(gs[1, 1])
ax.plot(te, 100*pe/case_fv.mdot0, lw=1.2, color="0.45", label="TEMPA-SC")
ax.plot(tt, 100*pp_sat/case_fv.mdot0, lw=2.0, color="tab:blue", label="Ландау: √(α/Re l), без параметров")
for e, c in zip((1e-6, 1e-4, 1e-2), ("navy", "tab:blue", "tab:cyan")):
    t_, A_ = IVP[e]
    ax.plot(t_, 100*4*np.abs(A_)*abs(psi[N])*K_FLOW/case_fv.mdot0, lw=0.8, ls=":", color=c,
            label=f"задача Коши, A(t*)={e:.0e}")
ax.axvline(tstar, color="tab:green", ls=":", lw=1.5)
ax.axvspan(t_valid, 1830, color="0.85", alpha=0.5)
ax.set_xlim(1650, 1830); ax.set_ylim(0, 60); ax.set_xlabel("t [с]"); ax.set_ylabel("размах ṁ, % от ṁ₀")
ax.set_title("огибающая: насыщение — предсказание, рост — зависит от н.у.", fontsize=10)
ax.grid(alpha=0.3); ax.legend(fontsize=7)

ax = fig.add_subplot(gs[2, 0])
ax.plot(TS, AL, lw=1.5, color="tab:blue"); ax.axhline(0, color="k", ls=":")
ax.axvline(tstar, color="tab:green", ls=":", lw=1.5)
ax.set_xlabel("t [с]"); ax.set_ylabel("α [1/с]", color="tab:blue"); ax.grid(alpha=0.3)
ax.set_title("инкремент и период ведущей моды (пучок, Δt отсутствует)", fontsize=10)
ax2 = ax.twinx(); ax2.plot(TS, 2*np.pi/OM, lw=1.2, color="tab:orange", label="линейный период 2π/ω")
ax2.plot(tt, 2*np.pi/om_nl, lw=1.2, ls="--", color="tab:purple", label="с нелинейной поправкой")
ax2.axhline(5.63, color="k", ls="--", lw=1.0)
ax2.text(1505, 5.66, "TEMPA-SC 5.63 с", fontsize=7)
ax2.set_ylabel("период [с]"); ax2.set_ylim(5.0, 6.6); ax2.legend(fontsize=7, loc="upper right")

ax = fig.add_subplot(gs[2, 1])
zz = cloud.z_p; amp = np.abs(psi[:N]); amp = amp/amp.max(); ph = np.unwrap(np.angle(psi[:N]))
ax.plot(zz, amp, lw=1.6, color="tab:blue", label="|ψ_h(z)|")
ax.set_xlabel("z"); ax.set_ylabel("|ψ_h| (норм.)", color="tab:blue"); ax.grid(alpha=0.3)
ax.set_title("форма моды и фаза (волновой фронт)", fontsize=10)
ax3 = ax.twinx(); ax3.plot(zz, ph, lw=1.6, color="tab:orange")
ax3.set_ylabel("arg ψ_h [рад]", color="tab:orange")
ax3.text(0.04, ph.min()+0.18, f"Δφ = {ph[-1]-ph[0]:+.2f} рад = {(ph[-1]-ph[0])/(2*np.pi):+.2f} периода\nτ = {abs(ph[-1]-ph[0])/L0['omega']:.2f} с (транзит {case_fv.L/case_fv.w0:.2f} с)", fontsize=7)
plt.savefig("v21_landau_nofit.png", dpi=140, bbox_inches="tight")
print("    -> v21_landau_nofit.png")

# ==================================== ЧИСЛА ====================================
print("\n[3] предсказания без единого подогнанного параметра")
print(f"    линейный порог t*            = {tstar:8.1f} с")
print(f"    период у порога              = {2*np.pi/np.interp(tstar,TS,OM):8.3f} с   | TEMPA-SC: 5.630 с")
print(f"    коэффициент Ландау l(t*)     = {lr:+.4f} {li:+.4f}i  -> {'суперкритическая' if lr>0 else 'СУБкритическая'}")
print(f"\n    насыщенный размах ṁ (предсказание) против бейзлайна:")
print(f"    {'t, с':>7} {'α, 1/с':>9} {'|A|':>8} {'Ландау, %':>10} {'TEMPA-SC, %':>12} {'2-й пор./1-й':>12}")
for tq in (1700., 1720., 1740., 1760., 1780., 1790., 1800.):
    if tq < tstar: continue
    j = np.argmin(np.abs(tt - tq))
    b = np.interp(tq, te, pe)/case_fv.mdot0*100 if tq <= te[-1] else float("nan")
    print(f"    {tq:7.0f} {al_i[j]:+9.4f} {Amod[j]:8.4f} {100*pp_sat[j]/case_fv.mdot0:10.2f} {b:12.2f} {r2[j]:12.2f}")
print(f"    (данные бейзлайна кончаются на t = {te[-1]:.0f} с; серая зона на графике — где куб уже неприменим)")
np.savez("v21_nofit.npz", t=tt, A=A_sat, mdot=mdot_of(tt, A_sat), pp=pp_sat, TS=TS, AL=AL, OM=OM, GB=GB,
         psi=psi, u20=u20, u22=u22, l=lc, tstar=tstar, z=zz, tb=tb, fib=fib, t_valid=t_valid)
print("    -> v21_nofit.npz")
"""

open("v21_nofit.py", "w").write("\n\n".join([base, cloud_cell, const_cell, HEAD, SMOOTH, BRANCH, RESID, WNL, PLOTS]))
print("v21_nofit.py собран")
