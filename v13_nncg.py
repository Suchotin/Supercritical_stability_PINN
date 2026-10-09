"""Matrix-free NysNewton-CG for a fixed deterministic neural objective.

Independent implementation of Rathore et al. (2024), Appendix E.2:
https://arxiv.org/abs/2402.01868 ; reference code:
https://github.com/pratikrathore8/opt_for_pinns/blob/main/src/opts/nys_newton_cg.py

Uses the true Hessian, not J.T @ J. Extra safeguards: bounded Armijo,
finite checks, negative-curvature detection, adaptive damping and rollback.
The oracle owns the neural objective; this module never changes physical time.
"""
from dataclasses import dataclass
import math
import time
import torch


@dataclass
class NNCGConfig:
    rank: int = 32
    refresh: int = 10
    damping: float = .1
    cg_rtol: float = 1e-3
    cg_atol: float = 1e-12
    cg_max: int = 100
    armijo: float = .1
    backtrack: float = .5
    line_search_max: int = 24
    damping_retries: int = 4
    seed: int = 15092026


def nystrom(hvp, x, rank, generator):
    """Return orthonormal U, nonnegative eigenvalue estimates, diagnostics."""
    rank = min(rank, x.numel())
    q = torch.linalg.qr(torch.randn(x.numel(), rank, device=x.device,
                                    dtype=x.dtype, generator=generator), mode='reduced')[0]
    y = torch.stack([hvp(v) for v in q.T], dim=1)
    if not bool(torch.isfinite(y).all()):
        raise FloatingPointError('Nonfinite Hessian sketch')
    small = q.T @ y
    small = (small + small.T) * .5
    eigmin = float(torch.linalg.eigvalsh(small)[0])
    # Shift both the projected operator and its sketch consistently. On a
    # positive semidefinite Hessian this is only a roundoff-sized stabilizer.
    eps = torch.finfo(x.dtype).eps
    nu = math.sqrt(x.numel()) * eps * max(float(torch.linalg.norm(y)), 1.)
    shift = max(nu, -eigmin + nu)
    eye = torch.eye(rank, dtype=x.dtype, device=x.device)
    for _ in range(6):
        chol, info = torch.linalg.cholesky_ex(small + shift * eye)
        if int(info) == 0:
            break
        shift = max(10 * shift, nu)
    else:
        raise FloatingPointError('Nyström factorization failed')
    ys = y + shift * q
    b = torch.linalg.solve_triangular(chol, ys.T, upper=False).T
    u, sigma, _ = torch.linalg.svd(b, full_matrices=False)
    lam = (sigma.square() - shift).clamp_min(0)
    return u.detach(), lam.detach(), dict(sketch_min=eigmin, sketch_shift=shift,
                                         spectrum_max=float(lam[0]), spectrum_min=float(lam[-1]))


def precondition(r, u, lam, damping):
    projected = u.T @ r
    return r + u @ (((lam[-1] + damping) / (lam + damping) - 1) * projected)


def pcg(hvp, gradient, old_direction, u, lam, damping, cfg):
    x = old_direction.detach().clone()
    residual = gradient - (hvp(x) + damping*x) if bool(x.any()) else gradient.clone()
    threshold = max(cfg.cg_atol, cfg.cg_rtol * float(gradient.norm()))
    z = precondition(residual, u, lam, damping)
    direction = z.clone()
    rz = residual @ z
    status = 'max_iterations'
    iterations = 0
    for i in range(cfg.cg_max):
        if float(residual.norm()) <= threshold:
            status = 'converged'
            break
        product = hvp(direction) + damping*direction
        curvature = direction @ product
        if not bool(torch.isfinite(curvature)) or float(curvature) <= 0:
            status = 'negative_curvature'
            break
        alpha = rz / curvature
        x = x + alpha*direction
        residual = residual - alpha*product
        z = precondition(residual, u, lam, damping)
        new_rz = residual @ z
        direction = z + (new_rz / rz)*direction
        rz = new_rz
        iterations = i+1
    # A recomputed residual detects recursive CG residual drift.
    true_residual = gradient - (hvp(x) + damping*x)
    norm = float(true_residual.norm())
    if status != 'negative_curvature':
        status = 'converged' if norm <= threshold else 'max_iterations'
    return x.detach(), dict(cg=iterations, cg_status=status, cg_residual=norm,
                           cg_relative=norm/max(float(gradient.norm()), 1e-300))


class NysNewtonCG:
    """oracle.value(x), oracle.value_grad(x), oracle.hvp(x, v) are pure calls."""
    def __init__(self, oracle, initial, config=None):
        self.oracle = oracle
        self.cfg = config or NNCGConfig()
        self.generator = torch.Generator(device=initial.device).manual_seed(self.cfg.seed)
        self.damping = self.cfg.damping
        self.old_direction = torch.zeros_like(initial)
        self.u = self.lam = None
        self.iteration = 0

    def step(self, x):
        start = time.perf_counter()
        loss, gradient = self.oracle.value_grad(x)
        loss = float(loss)
        gradient = gradient.detach()
        if not math.isfinite(loss) or not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError('Nonfinite objective/gradient')
        if float(gradient.norm()) <= self.cfg.cg_atol:
            return x.clone(), dict(accepted=False, reason='stationary', loss=loss,
                                   next_loss=loss, seconds=time.perf_counter()-start)
        calls = 0
        def hvp(v):
            nonlocal calls
            calls += 1
            return self.oracle.hvp(x, v).detach()
        sketch = {}
        if self.u is None or self.iteration % self.cfg.refresh == 0:
            self.u, self.lam, sketch = nystrom(hvp, x, self.cfg.rank, self.generator)
        best = x.clone()
        accepted = False
        next_loss = loss
        alpha = 0.
        evaluations = 0
        cg_info = {}
        for retry in range(self.cfg.damping_retries):
            d, cg_info = pcg(hvp, gradient, self.old_direction, self.u, self.lam,
                             self.damping, self.cfg)
            descent = float(gradient @ d)
            if cg_info['cg_status'] == 'negative_curvature' or not math.isfinite(descent) or descent <= 0:
                self.damping *= 10
                self.old_direction.zero_()
                continue
            alpha = 1.
            for _ in range(self.cfg.line_search_max):
                candidate = x - alpha*d
                value = float(self.oracle.value(candidate))
                evaluations += 1
                if math.isfinite(value) and value <= loss-self.cfg.armijo*alpha*descent:
                    best, next_loss, accepted = candidate.detach(), value, True
                    break
                alpha *= self.cfg.backtrack
            if accepted:
                self.old_direction = d
                break
            self.damping *= 10
            self.old_direction.zero_()
        self.iteration += 1
        return best, dict(iteration=self.iteration, accepted=accepted, loss=loss,
                         next_loss=next_loss, gradient_norm=float(gradient.norm()),
                         damping=self.damping, alpha=alpha if accepted else 0.,
                         damping_retry=retry, line_search_evaluations=evaluations,
                         hvp_calls=calls, seconds=time.perf_counter()-start, **cg_info, **sketch)
