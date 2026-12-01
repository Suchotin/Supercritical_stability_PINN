"""Оценки параметров колебаний по решению (ВКР, глава 3; 07.10.2026).

Методы (литература — work/chapter3/verification/methods/lit_signal_report.md):
  matrix_pencil   — метод матричного пучка (Hua & Sarkar 1990, IEEE Trans. ASSP 38(5):814): по равноотстоящим
                    отсчётам y_k = Σ R_i z_i^k находит полюса z_i = exp(λ_i Δt) — инкремент σ = Re λ,
                    круговую частоту ω = Im λ и амплитуды; ганкелева матрица, SVD ранга M, z = eig(V1⁺V2);
  sliding_pencil  — тот же метод в скользящем окне длиной в несколько местных периодов; оценка относится к центру
                    окна (для медленно меняющихся параметров — локальные σ(t), ω(t), A(t));
  cycles          — оценки по циклам (логарифмический декремент): амплитуда цикла — половина размаха
                    «максимум → следующий минимум», период — интервал между соседними максимумами,
                    σ_k = ln(A_{k+1}/A_k)/T_k (Behringer & Hennig 2002; при медленном изменении — среднее σ за цикл);
  sprague_geers   — ошибки амплитуды M и фазы P двух переходных процессов (Sprague & Geers 2004; формулы по
                    Schwer 2007, Eng. Comput. 23:295): M = sqrt(ϑcc/ϑmm) − 1, P = arccos(ϑmc/sqrt(ϑmm ϑcc))/π.
"""
import numpy as np


def matrix_pencil(y, dt, order, L=None):
    """Полюса λ_i (1/с) и комплексные амплитуды R_i (в отсчёте k = 0) для y_k ≈ Σ R_i exp(λ_i k dt)."""
    y = np.asarray(y, float)
    N = len(y)
    L = int(round(N/3)) if L is None else int(L)
    if not (order <= L <= N - order):
        raise ValueError('pencil parameter L out of range')
    Y = np.lib.stride_tricks.sliding_window_view(y, L + 1)            # (N − L) × (L + 1), Y[i, j] = y_{i+j}
    _, s, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh.conj().T[:, :order]                                         # (L + 1) × M
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    lam = np.log(z.astype(complex))/dt
    Z = z[None, :]**np.arange(N)[:, None]
    R = np.linalg.lstsq(Z, y.astype(complex), rcond=None)[0]
    return lam, R, s


def dominant_pair(lam, R, omega_ref):
    """Колебательный полюс с ω > 0, ближайший по частоте к omega_ref; амплитуда пары — 2|R|."""
    k = [i for i in range(len(lam)) if lam[i].imag > 1e-9]
    if not k:
        return None
    i = min(k, key=lambda j: abs(lam[j].imag - omega_ref))
    return lam[i], R[i]


def fit_damped(tg, yg, lam0, trend_degree=2):
    """Нелинейный МНК: y = e^{στ}(a cos ωτ + b sin ωτ) + Σ c_k τ^k, τ — время от центра окна.

    При фиксированных σ, ω коэффициенты a, b, c_k линейны (метод разделения переменных); σ, ω уточняются
    методом Гаусса–Ньютона (scipy.optimize.least_squares) от начального приближения lam0 (по матричному пучку).
    Возвращает σ, ω, амплитуду в центре окна sqrt(a² + b²) и относительную невязку.
    """
    from scipy.optimize import least_squares
    tau = tg - .5*(tg[0] + tg[-1])
    scale = np.abs(yg).max() or 1.

    def design(prm):
        sg, w = prm
        e = np.exp(sg*tau)
        cols = [e*np.cos(w*tau), e*np.sin(w*tau)] + [tau**k for k in range(trend_degree + 1)]
        return np.stack(cols, 1)

    def resid(prm):
        D = design(prm)
        coef = np.linalg.lstsq(D, yg/scale, rcond=None)[0]
        return D @ coef - yg/scale
    sol = least_squares(resid, [lam0.real, abs(lam0.imag)], method='lm', xtol=1e-12, ftol=1e-12)
    D = design(sol.x)
    coef = np.linalg.lstsq(D, yg/scale, rcond=None)[0]*scale
    osc = D[:, :2] @ coef[:2]
    rel = float(np.linalg.norm(D @ coef - yg)/max(np.linalg.norm(osc), 1e-300))
    return float(sol.x[0]), float(sol.x[1]), float(np.hypot(coef[0], coef[1])), rel


def sliding_pencil(t, x, period_of, periods=2.5, per_period=16, step=None, order=4, t_from=None, t_to=None,
                   refine=True):
    """Локальные σ̂, ω̂, A по скользящему окну. period_of(t) — местный период (с), задаёт окно и частоту отсчётов.

    Возвращает массивы: центр окна, σ̂ (1/с), ω̂ (рад/с), A (амплитуда колебания в центре окна, в единицах x),
    отношение 4-го сингулярного числа к 1-му (мера однокомпонентности).
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    t_from = t[0] if t_from is None else max(t_from, t[0])
    t_to = t[-1] if t_to is None else min(t_to, t[-1])
    out = dict(t=[], sigma=[], omega=[], amp=[], sv_ratio=[])
    c = t_from + periods*period_of(t_from)/2
    while True:
        P = float(period_of(c))
        half = periods*P/2
        if c + half > t_to:
            break
        dt = P/per_period
        tg = np.arange(c - half, c + half + 1e-9, dt)
        yg = np.interp(tg, t, x)
        try:
            lam, R, s = matrix_pencil(yg, dt, order)
            pair = dominant_pair(lam, R, 2*np.pi/P)
        except (ValueError, np.linalg.LinAlgError):
            pair = None
        if pair is not None:
            lm, r = pair
            kc = (c - tg[0])/dt
            amp = 2*abs(r*np.exp(lm*kc*dt))
            if refine:                                  # уточнение: затухающая синусоида + квадратичный тренд
                lam0 = lm if abs(lm.imag - 2*np.pi/P) < .5*2*np.pi/P else complex(0., 2*np.pi/P)
                try:
                    sg_, w_, amp, rel = fit_damped(tg, yg, lam0)
                    lm = complex(sg_, w_)
                except (ValueError, np.linalg.LinAlgError):
                    pass
            out['t'].append(c)
            out['sigma'].append(lm.real)
            out['omega'].append(lm.imag)
            out['amp'].append(amp)
            out['sv_ratio'].append(s[min(order, len(s) - 1)]/s[0])
        c += P/4 if step is None else step
    return {k: np.asarray(v) for k, v in out.items()}


def cycles(t, x, period_of, t_from=None, t_to=None):
    """Оценки по циклам: колебательная составляющая — x минус скользящее среднее за местный период."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    k = np.ones(len(t), bool)
    if t_from is not None:
        k &= t >= t_from
    if t_to is not None:
        k &= t <= t_to
    t, x = t[k], x[k]
    dt = np.median(np.diff(t))
    tg = np.arange(t[0], t[-1], dt)
    xg = np.interp(tg, t, x)
    P = period_of(tg)
    n = np.maximum(3, np.round(P/dt).astype(int))
    cs = np.r_[0., np.cumsum(xg)]
    lo = np.clip(np.arange(len(tg)) - n//2, 0, len(tg))
    hi = np.clip(np.arange(len(tg)) + n - n//2, 0, len(tg))
    trend = (cs[hi] - cs[lo])/np.maximum(hi - lo, 1)
    y = xg - trend
    ok = (np.arange(len(tg)) >= n//2) & (np.arange(len(tg)) < len(tg) - n//2)
    d = np.diff(y)
    ext = np.flatnonzero((np.sign(d[1:]) != np.sign(d[:-1])) & ok[1:-1]) + 1
    kinds = np.where(d[ext - 1] > 0, 1, -1)                            # 1 — максимум, −1 — минимум
    # отбросить экстремумы ближе 0,3 периода (мелкие изломы) — парами
    keep = []
    for e, kd in zip(ext, kinds):
        if keep and tg[e] - tg[keep[-1][0]] < .3*period_of(tg[e]):
            keep.pop()
            continue
        if keep and keep[-1][1] == kd:
            continue
        keep.append((e, kd))
    cyc = []
    for (e1, k1), (e2, k2) in zip(keep[:-1], keep[1:]):
        if k1 == 1 and k2 == -1:
            cyc.append((tg[e1], .5*(y[e1] - y[e2]), tg[e2]))
    rows = []
    for (ta, aa, _), (tb, ab, _) in zip(cyc[:-1], cyc[1:]):
        if aa > 0 and ab > 0:
            rows.append(dict(t=.5*(ta + tb), period=tb - ta, amp=aa, amp_next=ab, sigma=np.log(ab/aa)/(tb - ta)))
    return rows


def sprague_geers(t, c, m, t1, t2):
    """Ошибки амплитуды и фазы расчёта c относительно эталона m на [t1, t2] (Sprague & Geers; Schwer 2007)."""
    k = (t >= t1) & (t <= t2)
    tt, cc, mm = t[k], c[k], m[k]
    th = lambda a, b: np.trapezoid(a*b, tt)/(tt[-1] - tt[0])
    mcc, mmm, mmc = th(cc, cc), th(mm, mm), th(mm, cc)
    M = np.sqrt(mcc/mmm) - 1
    P = np.arccos(np.clip(mmc/np.sqrt(mmm*mcc), -1, 1))/np.pi
    return dict(M=float(M), P=float(P), C=float(np.hypot(M, P)))


def decay_ratio(sigma, omega):
    """Коэффициент затухания за период DR = exp(2πσ/ω)."""
    return np.exp(2*np.pi*np.asarray(sigma)/np.asarray(omega))
