"""Параметрическая SubspaceNet: инвариантное подпространство, условленное на режиме.

Это масштабирование СОБСТВЕННО v19b (не ветви v13): сеть выдаёт

    Q(z, N_TPC,0, N_SPC, K_out)  in  R^{(N+2) x K},   Q^T Q = I  (жёсткий QR),

то есть ортонормированный базис K-мерного подпространства в (N+2)-мерном пространстве
состояний U = (h на N частицах, G_in, int G dz). Ведущая мода достаётся алгеброй K x K,
а не градиентным спуском.

Отличия от v19b:
  * входы (z, tau, n, k) вместо (z, tau) — иначе подпространство, обученное на одном
    режиме, натягивает инвариантное подпространство ЧУЖОГО якобиана (период моды
    меняется с 1.6 до 7.7 с по N_SPC), и проекция Ритца попадает мимо;
  * банк якобианов набирается по континууму (N_SPC, K_out, N_TPC,0), а не вдоль времени
    одного режима;
  * извлечение моды — через Dt-СВОБОДНЫЙ пучок, спроецированный на подпространство:
        Q^T (A+B) Q c = lambda Q^T (dt B) Q c,
    вместо ln(mu)/dt у отображения шага (см. param_stability).

Обучение — как в v19b: нейросетевая подпространственная итерация
    L = L_pow + L_inv,   L_pow = 1 - ||Q^T orth(J^m Q)||_F^2 / K,   J = -A^{-1} B,
    L_inv = ||B Q + A Q S||_F^2 / ||B Q||_F^2,   S = -(Q^T A Q)^{-1} (Q^T B Q).
Чистый L_inv НЕЛЬЗЯ: в v19 он сходился к чужому инвариантному подпространству
(sinTheta = 0.21) — инвариантность не выбирает ведущие моды.
"""
import math
import os
import sys
import time
import warnings

import numpy as np
import scipy.linalg as sla
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
import param_regime as pr
import param_branch as pb
import param_stability as ps

dtype, device = pb.dtype, pb.device
K_SUB = int(os.environ.get("PS_K", "6"))
M_POW = int(os.environ.get("PS_MPOW", "16"))
SEED = int(os.environ.get("PS_SEED", "0"))
DT_LIN = 0.1                       # шаг линеаризации; в пучок не входит, нужен лишь для J


class ParamSubspaceNet(nn.Module):
    """K базисных функций: h-часть q_k(z, tau, n, k) через RFF по z; скалярные части
    (G_in, int G) — малый MLP по (tau, n, k). Выход (N+2, K), ортонормирован QR."""

    def __init__(self, K=K_SUB, m=16, sigma=2.0, width=96, seed=SEED):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.K = K
        self.register_buffer("kz", torch.randn(m, generator=gen).to(dtype) * sigma)
        act = nn.Tanh
        self.fz = nn.Sequential(nn.Linear(2 * m + 4, width), act(),
                                nn.Linear(width, width), act(),
                                nn.Linear(width, width), act(),
                                nn.Linear(width, K)).to(dtype)
        self.fs = nn.Sequential(nn.Linear(3, 48), act(),
                                nn.Linear(48, 48), act(),
                                nn.Linear(48, 2 * K)).to(dtype)

    def ctx(self, ntpc0, nspc, kout, like):
        n0, n1 = pb.NSPC_RANGE
        k0, k1 = pb.KOUT_RANGE
        t = 2.0 * ntpc0 / pb.NTPC0_MAX - 1.0
        n = 2.0 * (nspc - n0) / (n1 - n0) - 1.0
        k = 2.0 * (math.log(kout) - math.log(k0)) / (math.log(k1) - math.log(k0)) - 1.0
        return [torch.full_like(like, v) for v in (t, n, k)]

    def raw(self, cloud, ntpc0, nspc, kout):
        z = cloud["zp"].reshape(-1, 1)
        tv, nv, kv = self.ctx(ntpc0, nspc, kout, z)
        arg = 2 * math.pi * z * self.kz.reshape(1, -1)
        qh = self.fz(torch.cat([torch.cos(arg), torch.sin(arg), 2 * z - 1, tv, nv, kv], 1))
        qs = self.fs(torch.cat([tv[:1], nv[:1], kv[:1]], 1)).reshape(2, self.K)
        return torch.cat([qh, qs], 0)

    def forward(self, cloud, ntpc0, nspc, kout):
        Q, _ = torch.linalg.qr(self.raw(cloud, ntpc0, nspc, kout))
        return Q


# ------------------------------------------------------------------ Ритц на пучке
def ritz_matrices(Q, A, B):
    """S = -(Q^T A Q)^{-1}(Q^T B Q) — проекция отображения шага; и невязка инвариантности."""
    AQ, BQ = A @ Q, B @ Q
    S = -torch.linalg.solve(Q.T @ AQ, Q.T @ BQ)
    return S, ((BQ + AQ @ S) ** 2).sum() / (BQ ** 2).sum()


def ritz_lambda(Q, Asum, B, dts, K_TIME):
    """Ведущее lambda [1/s] из ПУЧКА, спроецированного на подпространство:
        Q^T(A+B)Q c = lambda Q^T(dt B)Q c   — Dt в ответ не входит."""
    Fk = (Q.T @ (Asum @ Q)).detach().cpu().numpy()
    Mk = (Q.T @ ((dts * B) @ Q)).detach().cpu().numpy()
    alpha, beta = sla.eig(Fk, Mk, homogeneous_eigvals=True, right=False)
    ok = np.abs(beta) > 1e-11 * max(np.max(np.abs(beta)), 1e-300)
    if not ok.any():
        return complex("nan")
    lam = alpha[ok] / beta[ok] / K_TIME
    k = int(np.argmax(lam.real))
    return complex(lam[k].real, abs(lam[k].imag))


def power_target(J, Q, m=M_POW):
    """orth(J^m Q) — доминирующее по |mu| подпространство, без градиента."""
    with torch.no_grad():
        T = Q.detach()
        for _ in range(m):
            T, _ = torch.linalg.qr(J @ T)
    return T


def subspace_dist(Q, T):
    return 1.0 - ((Q.T @ T) ** 2).sum() / Q.shape[1]


# ------------------------------------------------------------------ банк якобианов
def build_bank(branch, cloud, n_pts=1500, seed=0, verbose=True):
    """Якобианы A, B, A+B и отображение J на континууме (N_SPC, K_out, N_TPC,0)."""
    model, coord, cmax = branch
    rng = np.random.default_rng(seed)
    bank = []
    t0 = time.time()
    n_lo, n_hi = pb.NSPC_RANGE
    k_lo, k_hi = pb.KOUT_RANGE
    while len(bank) < n_pts:
        nspc = float(rng.uniform(n_lo, n_hi))
        kout = float(np.exp(rng.uniform(math.log(k_lo), math.log(k_hi))))
        hi = ps.hi_trained(coord, cmax, nspc)
        x = float(rng.uniform(0.25, hi))
        sc = ps.regime_scalars(nspc, kout, x)
        U = ps.branch_state(model, coord, cmax, cloud, x, nspc, kout, sc)
        if not torch.isfinite(U).all():
            continue
        dts = DT_LIN / sc["K_TIME"]
        f = lambda a, b: ps.step_residual(a, b, cloud, sc, dts)
        try:
            _, B = torch.autograd.functional.jacobian(f, (U.clone(), U.clone()), vectorize=True)
            Asum = torch.autograd.functional.jacobian(lambda u: f(u, u), U.clone(), vectorize=True)
            A = Asum - B
            J = -torch.linalg.solve(A, B)
        except Exception:
            continue
        if not (torch.isfinite(J).all() and torch.isfinite(Asum).all()):
            continue
        bank.append(dict(A=A, B=B, Asum=Asum, J=J, nspc=nspc, kout=kout, ntpc0=x,
                         K_TIME=sc["K_TIME"], dts=dts))
        if verbose and len(bank) % 300 == 0:
            print(f"   банк: {len(bank)}/{n_pts}  ({time.time()-t0:.0f} с)", flush=True)
    if verbose:
        print(f"банк якобианов: {len(bank)} точек континуума, {time.time()-t0:.0f} с")
    return bank


def train(bank, cloud, iters=4000, batch=24, lr=2e-3, k=K_SUB, seed=SEED, ckpt=None):
    snet = ParamSubspaceNet(K=k, seed=seed).to(device)
    opt = torch.optim.Adam(snet.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    hist = []
    t0 = time.time()
    for it in range(1, iters + 1):
        idx = rng.choice(len(bank), batch, replace=False)
        Lp = Li = 0.0
        for j in idx:
            e = bank[j]
            Q = snet(cloud, e["ntpc0"], e["nspc"], e["kout"])
            Lp = Lp + subspace_dist(Q, power_target(e["J"], Q))
            Li = Li + ritz_matrices(Q, e["A"], e["B"])[1]
        Lp, Li = Lp / batch, Li / batch
        opt.zero_grad(set_to_none=True)
        (Lp + Li).backward()
        torch.nn.utils.clip_grad_norm_(snet.parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append((float(Lp), float(Li)))
        if it % max(1, iters // 20) == 0 or it == 1:
            print(f"it {it:6d}  L_pow={float(Lp):.3e}  L_inv={float(Li):.3e}"
                  f"   ({time.time()-t0:.0f} с)", flush=True)
    if ckpt:
        torch.save({"model": snet.state_dict(), "hist": hist, "K": k, "seed": seed}, ckpt)
        print("saved ->", ckpt)
    return snet, hist


# ------------------------------------------------------------------ валидация
def validate(snet, branch, cloud, pts, verbose=True):
    """Ритц против ТОЧНОГО пучка в точках континуума: Dalpha, Domega/omega, sinTheta."""
    model, coord, cmax = branch
    rows = []
    for (nspc, kout, x) in pts:
        sc = ps.regime_scalars(nspc, kout, x)
        U = ps.branch_state(model, coord, cmax, cloud, x, nspc, kout, sc)
        dts = DT_LIN / sc["K_TIME"]
        f = lambda a, b: ps.step_residual(a, b, cloud, sc, dts)
        _, B = torch.autograd.functional.jacobian(f, (U.clone(), U.clone()), vectorize=True)
        Asum = torch.autograd.functional.jacobian(lambda u: f(u, u), U.clone(), vectorize=True)
        lam_ex = ps.leading_lambda(U, cloud, sc, dt=DT_LIN)
        with torch.no_grad():
            Q = snet(cloud, x, nspc, kout)
        lam_rz = ritz_lambda(Q, Asum, B, dts, sc["K_TIME"])
        # угол между точным ведущим вектором и подпространством
        Fk = Asum.detach().cpu().numpy()
        Mk = (dts * B).detach().cpu().numpy()
        w, vr = sla.eig(Fk, Mk)
        ok = np.isfinite(w)
        w, vr = w[ok], vr[:, ok]
        v = vr[:, int(np.argmax(w.real))]
        Qn = Q.detach().cpu().numpy()
        proj = lambda u: u - Qn @ (Qn.T @ u)
        sinT = max(np.linalg.norm(proj(v.real)) / max(np.linalg.norm(v.real), 1e-30),
                   np.linalg.norm(proj(v.imag)) / max(np.linalg.norm(v.imag), 1e-30))
        rows.append(dict(nspc=nspc, kout=kout, ntpc0=x, a_ex=lam_ex.real, a_rz=lam_rz.real,
                         w_ex=abs(lam_ex.imag), w_rz=abs(lam_rz.imag), sinT=float(sinT)))
    if verbose:
        da = np.array([abs(r["a_rz"] - r["a_ex"]) for r in rows])
        dw = np.array([abs(r["w_rz"] / max(r["w_ex"], 1e-9) - 1) for r in rows])
        st = np.array([r["sinT"] for r in rows])
        print(f"валидация на {len(rows)} точках континуума:")
        print(f"   |Δα|      медиана {np.median(da):.2e}, макс {da.max():.2e} 1/с")
        print(f"   |Δω/ω|    медиана {100*np.median(dw):.2f} %, макс {100*dw.max():.2f} %"
              f"   (ворота v19b: 5 %)")
        print(f"   sinΘ      медиана {np.median(st):.4f}, макс {st.max():.4f}"
              f"   (ворота v19b: 0.05)")
    return rows
