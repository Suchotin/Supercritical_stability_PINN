"""Прямой расчёт предельного цикла DWO: периодическое решение как краевая задача.

Вместо интегрирования во времени (долго, и стадия роста зависит от затравки) ищем
петлю сразу, методом Ньютона:

    неизвестные: U_0 … U_{n-1} (состояние в n точках по периоду) и период T
    уравнения:   R(U_{j+1}, U_j; dt = T/n) = 0,  j = 0…n-1,  U_n = U_0  (кольцо)
                 + условие фазы (начало отсчёта времени произвольно)

Подгоняемых величин ноль: невязка R — та же, что в пучке устойчивости, мощность
заморожена (система автономна), а PINN-ветвь и линейная мода дают только НАЧАЛЬНОЕ
ПРИБЛИЖЕНИЕ — Ньютон уводит его на точное решение нелинейных уравнений.

Плотность берётся C2-гладкой (`rho_smooth`): кусочно-линейная таблица даёт
кусочно-постоянный якобиан и портит сходимость Ньютона.
"""
import warnings

import numpy as np
import scipy.linalg as sla
import torch

warnings.filterwarnings("ignore")
import param_regime as pr
import param_branch as pb
import param_stability as ps

dtype, device = pb.dtype, pb.device


def step_residual_smooth(U1, U0, cloud, sc, dt):
    """Та же невязка, что в param_stability, но на C2-гладкой плотности."""
    rho_save = pb.rho_of
    pb.rho_of = pb.rho_smooth
    try:
        return ps.step_residual(U1, U0, cloud, sc, dt)
    finally:
        pb.rho_of = rho_save


def leading_mode(U, cloud, sc, dt=0.1):
    """λ и правый собственный вектор ведущей моды из Δt-свободного пучка."""
    dts = dt / sc["K_TIME"]
    f = lambda a, b: step_residual_smooth(a, b, cloud, sc, dts)
    _, B = torch.autograd.functional.jacobian(f, (U.clone(), U.clone()), vectorize=True)
    Asum = torch.autograd.functional.jacobian(lambda u: f(u, u), U.clone(), vectorize=True)
    w, vr = sla.eig(Asum.detach().cpu().numpy(), (dts * B).detach().cpu().numpy())
    ok = np.isfinite(w)
    w, vr = w[ok] / sc["K_TIME"], vr[:, ok]
    j = int(np.argmax(w.real))
    return complex(w[j].real, abs(w[j].imag)), vr[:, j]


def cycle_residual(Y, cloud, sc, n_t):
    """Невязка краевой задачи: кольцо BE-шагов + условие фазы."""
    d = cloud["N"] + 2
    U = Y[: n_t * d].reshape(n_t, d)
    T = Y[-1]
    dts = T / n_t / sc["K_TIME"]
    parts = [step_residual_smooth(U[(j + 1) % n_t], U[j], cloud, sc, dts) for j in range(n_t)]
    # фаза: G_in имеет экстремум в узле 0 (симметрия соседей)
    parts.append((U[1, cloud["N"]] - U[n_t - 1, cloud["N"]]).reshape(1))
    return torch.cat(parts)


def initial_guess(U0, lam, q, cloud, n_t, amp_rel):
    """u_s + A·Re[q e^{2πij/n}]; амплитуда задаётся долей от G_in ветви."""
    N = cloud["N"]
    qn = q / q[N]                       # фаза: G_in-компонента вещественна и = 1
    A = amp_rel * float(U0[N])
    ph = 2 * np.pi * np.arange(n_t) / n_t
    pert = A * np.real(np.outer(np.exp(1j * ph), qn))
    U = U0.detach().cpu().numpy().reshape(1, -1) + pert
    T = 2 * np.pi / max(abs(lam.imag), 1e-9)
    return torch.tensor(np.concatenate([U.reshape(-1), [T]]), dtype=dtype, device=device)


def solve_cycle(nspc, kout, ntpc0, branch, cloud, n_t=32, amp_rel=0.05,
                iters=40, tol=1e-10, verbose=True):
    """Найти предельный цикл при замороженной мощности ntpc0."""
    model, coord, cmax = branch
    sc = ps.regime_scalars(nspc, kout, ntpc0)
    U0 = ps.branch_state(model, coord, cmax, cloud, ntpc0, nspc, kout, sc)
    lam, q = leading_mode(U0, cloud, sc)
    if verbose:
        print(f"  база: α={lam.real:+.4f} 1/с, период {2*np.pi/max(abs(lam.imag),1e-9):.3f} с")
    if lam.real <= 0:
        if verbose:
            print("  α ≤ 0 — режим устойчив, предельного цикла нет")
        return None
    Y = initial_guess(U0, lam, q, cloud, n_t, amp_rel)
    f = lambda y: cycle_residual(y, cloud, sc, n_t)
    K_FLOW = pr.RHO_PC * sc["w0"] * pr.A
    for it in range(iters):
        R = f(Y)
        nr = float(torch.linalg.norm(R))
        J = torch.autograd.functional.jacobian(f, Y, vectorize=True)
        try:
            dY = torch.linalg.solve(J, -R)
        except Exception:
            dY = torch.linalg.lstsq(J, -R.reshape(-1, 1)).solution.reshape(-1)
        step = 1.0
        for _ in range(12):                       # демпфирование
            Yn = Y + step * dY
            if float(Yn[-1]) > 0 and float(torch.linalg.norm(f(Yn))) < nr:
                break
            step *= 0.5
        Y = Y + step * dY
        d = cloud["N"] + 2
        gin = Y[: n_t * d].reshape(n_t, d)[:, cloud["N"]]
        amp = float((gin.max() - gin.min()) / 2) * K_FLOW
        if verbose and (it % 5 == 0 or it == iters - 1):
            print(f"  Ньютон {it:3d}: |R|={nr:.3e}  шаг={step:.3f}  T={float(Y[-1]):.3f} с  "
                  f"амплитуда={amp:.3e} кг/с")
        if nr < tol:
            break
    d = cloud["N"] + 2
    U = Y[: n_t * d].reshape(n_t, d)
    gin = U[:, cloud["N"]] * K_FLOW
    return dict(Y=Y, U=U.detach(), T=float(Y[-1]), resid=float(torch.linalg.norm(f(Y))),
                amp=float((gin.max() - gin.min()) / 2), gin=gin.detach().cpu().numpy(),
                gmean=float(gin.mean()), lam=lam, sc=sc)


# ---------------------------------------------------------------------------------
# Продолжение по амплитуде от точки Хопфа.
# Тривиальное решение U_j = const удовлетворяет кольцу при ЛЮБОМ T, поэтому Ньютон в
# него сваливается. Лечится сменой ролей: амплитуду ФИКСИРУЕМ, мощность отпускаем.
#   неизвестные: U (n·d), T, x (мощность)     уравнения: кольцо (n·d), фаза, амплитуда
# Ведём A от нуля вверх — получается диаграмма бифуркации (амплитуда против мощности).
# ---------------------------------------------------------------------------------
def _amp2(U, N, n_t):
    g = U[:, N]
    return ((g - g.mean()) ** 2).sum() * 2.0 / n_t          # квадрат СКЗ-амплитуды


def cycle_residual_fixA(Y, cloud, n_t, nspc, kout, A2_target):
    d = cloud["N"] + 2
    U = Y[: n_t * d].reshape(n_t, d)
    T, x = Y[-2], Y[-1]
    sc = ps.regime_scalars(nspc, kout, float(x.detach()))
    sc = dict(sc, NQ=pr.BETA_PC / pr.CP_PC * (x * sc["q_scale"]) / (pr.RHO_PC * sc["w0"] * pr.A))
    dts = T / n_t / sc["K_TIME"]
    parts = [step_residual_smooth(U[(j + 1) % n_t], U[j], cloud, sc, dts) for j in range(n_t)]
    parts.append((U[1, cloud["N"]] - U[n_t - 1, cloud["N"]]).reshape(1))
    parts.append((_amp2(U, cloud["N"], n_t) - A2_target).reshape(1))
    return torch.cat(parts)


def continue_cycle(nspc, kout, branch, cloud, n_t=32, amps=(2e-3, 5e-3, 1e-2, 2e-2, 4e-2,
                                                            7e-2, 1e-1, 1.5e-1, 2e-1),
                   iters=25, tol=1e-9, verbose=True):
    """Ветвь предельных циклов: амплитуда (доля от G_in) -> мощность, период, форма."""
    model, coord, cmax = branch
    thr = ps.threshold(*branch, cloud, nspc, kout, hi=ps.hi_trained(coord, cmax, nspc))
    if thr is None:
        return []
    x0 = thr["ntpc0"]
    sc0 = ps.regime_scalars(nspc, kout, x0)
    U0 = ps.branch_state(model, coord, cmax, cloud, x0, nspc, kout, sc0)
    lam, q = leading_mode(U0, cloud, sc0)
    K_FLOW = pr.RHO_PC * sc0["w0"] * pr.A
    if verbose:
        print(f"  точка Хопфа: N_TPC,0 = {x0:.4f}, период {2*np.pi/max(abs(lam.imag),1e-9):.3f} с")
    d = cloud["N"] + 2
    Y = torch.cat([initial_guess(U0, lam, q, cloud, n_t, amps[0])[:-1],
                   torch.tensor([2 * np.pi / max(abs(lam.imag), 1e-9), x0],
                                dtype=dtype, device=device)])
    out = []
    for A_rel in amps:
        A2 = (A_rel * float(U0[cloud["N"]])) ** 2
        f = lambda y: cycle_residual_fixA(y, cloud, n_t, nspc, kout, A2)
        ok = False
        for it in range(iters):
            R = f(Y); nr = float(torch.linalg.norm(R))
            if nr < tol:
                ok = True
                break
            J = torch.autograd.functional.jacobian(f, Y, vectorize=True)
            try:
                dY = torch.linalg.solve(J, -R)
            except Exception:
                break
            step = 1.0
            for _ in range(15):
                Yn = Y + step * dY
                if float(Yn[-2]) > 0 and float(torch.linalg.norm(f(Yn))) < nr:
                    break
                step *= 0.5
            Y = Y + step * dY
        else:
            ok = float(torch.linalg.norm(f(Y))) < 1e-6
        U = Y[: n_t * d].reshape(n_t, d)
        gin = (U[:, cloud["N"]] * K_FLOW).detach().cpu().numpy()
        rec = dict(A_rel=A_rel, T=float(Y[-2]), x=float(Y[-1]), ok=ok,
                   resid=float(torch.linalg.norm(f(Y))),
                   amp_pp=float(gin.max() - gin.min()), gmean=float(gin.mean()), gin=gin,
                   U=U.detach().cpu().numpy())
        out.append(rec)
        if verbose:
            print(f"  A={A_rel:6.3f}: N_TPC,0={rec['x']:.4f}  T={rec['T']:6.3f} с  "
                  f"размах={rec['amp_pp']:.4e} кг/с ({100*rec['amp_pp']/rec['gmean']:5.2f} %)  "
                  f"|R|={rec['resid']:.1e} {'ok' if ok else 'НЕ СОШЁЛСЯ'}")
        if not ok:
            break
    return out
