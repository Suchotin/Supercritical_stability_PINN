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

def pencil(t_sec):
    """M, F, спектр пучка (QZ) в 1/с; состояние ветви; невязка ветви"""
    U0, V0 = branch_UV_fast(t_sec)
    NQ = NQ_at(t_sec); RX = make_RX(NQ)
    X0 = torch.cat([U0, V0]).detach()
    J = torch.autograd.functional.jacobian(RX, X0, vectorize=True)      # (NS, 2NS)
    F, M = J[:, :NS], J[:, NS:]
    R0 = RX(X0)
    Fn, Mn = F.cpu().numpy(), M.cpu().numpy()
    w, VR = scipy.linalg.eig(Fn, -Mn)                                    # (λM+F)v=0
    fin = np.isfinite(w)
    lam = w[fin] / K_TIME                                                # 1/с
    VR = VR[:, fin]
    o = np.argsort(-lam.real)
    return dict(U0=U0, V0=V0, X0=X0, RX=RX, F=F, M=M, R0=R0,
                lam=lam[o], V=VR[:, o], Fn=Fn, Mn=Mn)

def modes(P, k=0):
    """ведущая пара: λ, ψ (правый нуль-вектор), ψ† (левый), нормировка ⟨ψ†,Mψ⟩=1"""
    lam = P["lam"][k]; lam_star = lam * K_TIME                           # в единицах t*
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


DIAG = r'''
# --------------------------------------------------------------------------------
# Диагностика: откуда берётся невязка ветви и насколько надёжен куб
# --------------------------------------------------------------------------------
TS0 = 1682.3
P = pencil(TS0); lam, psi, psid, sv = modes(P)
R0 = P["R0"].cpu().numpy()
print(f"\n[1] невязка ветви R₀ при t={TS0}:")
print(f"    R_E: rms={np.sqrt((R0[:N]**2).mean()):.3e}  max={np.abs(R0[:N]).max():.3e} (частица {int(np.argmax(np.abs(R0[:N])))} из {N})")
print(f"    R_M = {R0[N]:+.3e}   R_IG = {R0[N+1]:+.3e}")
print(f"    ‖R_E‖∞ по зонам: вход(0-5) {np.abs(R0[:6]).max():.2e}, середина {np.abs(R0[6:-6]).max():.2e}, выход {np.abs(R0[-6:]).max():.2e}")

A = lam * K_TIME * P["Mn"] + P["Fn"]
print(f"\n[2] качество собственной пары: σ_min/σ_max = {sv:.3e}, ‖(λM+F)ψ‖/‖ψ‖ = {np.linalg.norm(A@psi)/np.linalg.norm(psi):.3e}")
print(f"    ⟨ψ†,Mψ⟩ = {complex(psid.conj()@(P['Mn']@psi)):.6f} (должно быть 1)")

print(f"\n[3] автоград против центральных разностей (направление ψ_re):")
RX, X0 = P["RX"], P["X0"]
a = torch.cat([torch.tensor(psi.real, dtype=dtype, device=device), torch.tensor((lam*K_TIME*psi).real, dtype=dtype, device=device)])
a = a / a.norm()
for eps in (1e-2, 1e-3, 1e-4):
    fp, fm, f0 = RX(X0+eps*a), RX(X0-eps*a), RX(X0)
    d2_fd = ((fp - 2*f0 + fm) / eps**2)
    d2_ag = D2(RX, X0, a, a)
    fpp, fmm = RX(X0+2*eps*a), RX(X0-2*eps*a)
    d3_fd = ((fpp - 2*fp + 2*fm - fmm) / (2*eps**3))
    d3_ag = D3(RX, X0, a, a, a)
    e2 = float((d2_fd-d2_ag).abs().max()/d2_ag.abs().max()); e3 = float((d3_fd-d3_ag).abs().max()/d3_ag.abs().max())
    print(f"    eps={eps:.0e}: отн. расхождение D2 {e2:.2e}, D3 {e3:.2e}   (|D2|max={float(d2_ag.abs().max()):.3e}, |D3|max={float(d3_ag.abs().max()):.3e})")

print(f"\n[4] вклады в числитель l (проверка на взаимное сокращение):")
lam_s = lam*K_TIME
tc = lambda v: torch.tensor(v, dtype=CD, device=device)
Xh = lambda vec, m: torch.cat([tc(vec), m*tc(vec)])
Xp = Xh(psi, lam_s); Xm = Xp.conj()
Q_pp = 0.5*D2c(RX, X0, Xp, Xp); Q_pm = 0.5*D2c(RX, X0, Xp, Xm)
Fc = P["Fn"].astype(np.complex128); Mc = P["Mn"].astype(np.complex128)
u20 = np.linalg.solve(Fc, -2.0*Q_pm.cpu().numpy()); u22 = np.linalg.solve(2.0*lam_s*Mc+Fc, -Q_pp.cpu().numpy())
t1 = 2.0*(0.5*D2c(RX, X0, Xp, Xh(u20, 0.0+0j))).cpu().numpy()
t2 = 2.0*(0.5*D2c(RX, X0, Xm, Xh(u22, 2.0*lam_s))).cpu().numpy()
t3 = 3.0*((1.0/6.0)*D3c(RX, X0, Xp, Xp, Xm)).cpu().numpy()
for nm, v in (("2Q[ψ,u₂₀]", t1), ("2Q[ψ̄,u₂₂]", t2), ("3C[ψ,ψ,ψ̄]", t3), ("сумма", t1+t2+t3)):
    print(f"    {nm:>12}: ‖·‖ = {np.linalg.norm(v):10.3e},  ⟨ψ†,·⟩ = {complex(psid.conj()@v):+.4e}")
print(f"    ‖u₂₀‖={np.linalg.norm(u20):.3e}  ‖u₂₀‖/‖ψ‖={np.linalg.norm(u20)/np.linalg.norm(psi):.3f}   ‖u₂₂‖/‖ψ‖={np.linalg.norm(u22)/np.linalg.norm(psi):.3f}")

print(f"\n[5] вклад кривизны EOS: l при гладкой ρ против кусочно-линейной таблицы")
_saved = (rho_s, chi_s)
def _rho_lin(h): return rho_of(h)
def _chi_lin(h):
    e = 1e-3; return (rho_of(h+e)-rho_of(h-e))/(2*e)
for nm, (rf, cf) in (("гладкая C4", _saved), ("линейная табл.", (_rho_lin, _chi_lin))):
    globals()["rho_s"], globals()["chi_s"] = rf, cf
    try:
        L = landau(TS0, verbose=False)
        print(f"    {nm:>16}: α={L['alpha']:+.5f}  ω={L['omega']:.4f}  l = {L['l'].real:+.4e} {L['l'].imag:+.4e}i")
    except Exception as e:
        print(f"    {nm:>16}: ошибка {e}")
globals()["rho_s"], globals()["chi_s"] = _saved

print(f"\n[6] ньютоновская поправка базового состояния (U̇ от сети заморожена) и её влияние на l")
U0, V0 = branch_UV_fast(TS0); NQ = NQ_at(TS0)
U = U0.clone()
for it in range(12):
    Uv = U.detach().requires_grad_(True)
    Rv = R_state(Uv, V0, NQ)
    Jv = torch.autograd.functional.jacobian(lambda x: R_state(x, V0, NQ), U.detach(), vectorize=True)
    step = torch.linalg.solve(Jv, -Rv.detach())
    U = (U + step).detach()
    if it % 4 == 0 or it == 11:
        print(f"    Newton {it:2d}: ‖R‖∞ = {float(R_state(U, V0, NQ).abs().max()):.3e}, ‖ΔU‖ = {float(step.norm()):.3e}")
print(f"    сдвиг состояния ‖U_newton − U_сети‖/‖U_сети‖ = {float((U-U0).norm()/U0.norm()):.3e}")
X0n = torch.cat([U, V0]).detach()
Jn = torch.autograd.functional.jacobian(make_RX(NQ), X0n, vectorize=True)
Fn2, Mn2 = Jn[:, :NS].cpu().numpy(), Jn[:, NS:].cpu().numpy()
w2, _ = scipy.linalg.eig(Fn2, -Mn2); w2 = w2[np.isfinite(w2)]/K_TIME; w2 = w2[np.argsort(-w2.real)]
print(f"    спектр после Ньютона: α={w2[0].real:+.5f} (было {lam.real:+.5f}), T={2*np.pi/abs(w2[0].imag):.3f} с (было {2*np.pi/abs(lam.imag):.3f})")
'''

open("v21_diag.py", "w").write("\n\n".join([base, cloud_cell, const_cell, HEAD, SMOOTH, BRANCH, RESID, WNL, DIAG]))
print("v21_diag.py собран")
