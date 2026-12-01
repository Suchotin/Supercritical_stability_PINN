"""Оценки параметров колебаний для верификации нейросетевого решения (ВКР, глава 3; 07.10.2026).

Сигнал — отклонение расхода на входе от квазистационарного значения δṁ(t) = ṁ_in(t) − ṁ*(t), где ṁ* — расход
стационарного режима при мощности момента t (Newton, dense_scan.py). Методы (литература —
work/chapter3/verification/methods/lit_signal_report.md, lit_dwo_report.md):

local_fit      — местная модель на окне [t_c − W/2, t_c + W/2]:
                     δṁ(t) ≈ e^{σ̂τ}(a cos ω̂τ + b sin ω̂τ) + c₀ + c₁τ + c₂τ²,  τ = t − t_c;
                 local_fit_chirp — то же с линейно меняющимися инкрементом и частотой:
                     e^{σ̂τ + σ̂′τ²/2}(a cos(ω̂τ + ω̂′τ²/2) + b sin(ω̂τ + ω̂′τ²/2)) + c₀ + c₁τ + c₂τ²;
                 начальное приближение (σ, ω) — метод матричного пучка (Hua, Sarkar 1990), уточнение — нелинейный
                 МНК с исключением линейных параметров (Golub, Pereyra 1973). Стандартные ошибки σ̂, ω̂ —
                 s²(JᵀJ)⁻¹ по матрице Якоби спроецированной невязки, s² = ‖r‖²/(n − 7). Амплитуда A = sqrt(a² + b²)
                 относится к центру окна, отношение сигнал/остаток SNR = A/rms(r).
sliding        — local_fit_chirp в скользящем окне W = 3 местных периода, шаг четверть периода, 16 отсчётов на период.
cycles         — оценки по циклам на равномерной сетке (логарифмический декремент):
                 A_k = (max_k − min_k)/2 — полуразмах цикла δṁ; P_k — интервал между соседними максимумами;
                 σ_k = ln(A_{k+1}/A_k)/P_k (March-Leuba, Rey 1993; Behringer, Hennig 2002).
sprague_geers  — ошибки амплитуды M, фазы P и общая C расчёта c относительно эталона m на [t1, t2]
                 (Sprague, Geers 2004; формулы — Schwer 2007).
decay_ratio    — DR = exp(2πσ/ω) (D'Auria et al., IAEA-TECDOC-1474, 2005).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from oscillation_methods import matrix_pencil, dominant_pair


def _design(tau, sg, w, deg=2):
    e = np.exp(sg*tau)
    return np.stack([e*np.cos(w*tau), e*np.sin(w*tau)] + [tau**k for k in range(deg + 1)], 1)


def local_fit(tg, yg, lam0, deg=2):
    """Нелинейный МНК для одного окна; tg — равномерная сетка, yg — значения. Возвращает dict или None."""
    tau = tg - .5*(tg[0] + tg[-1])
    scale = np.abs(yg - yg.mean()).max() or 1.
    y = yg/scale

    def resid(prm):
        D = _design(tau, prm[0], prm[1], deg)
        coef = np.linalg.lstsq(D, y, rcond=None)[0]
        return D @ coef - y

    x0 = [lam0.real, abs(lam0.imag)]
    try:
        sol = least_squares(resid, x0, method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
    except (ValueError, np.linalg.LinAlgError):
        return None
    sg, w = sol.x
    if not (np.isfinite(sg) and np.isfinite(w)) or w <= 0:
        return None
    D = _design(tau, sg, w, deg)
    coef = np.linalg.lstsq(D, y, rcond=None)[0]
    r = (D @ coef - y)*scale
    n, p = len(y), 2 + D.shape[1]
    s2 = float(r @ r)/max(n - p, 1)
    J = sol.jac*scale
    try:
        cov = s2*np.linalg.inv(J.T @ J)
        se_s, se_w = float(np.sqrt(max(cov[0, 0], 0))), float(np.sqrt(max(cov[1, 1], 0)))
    except np.linalg.LinAlgError:
        se_s = se_w = np.inf
    amp = float(np.hypot(coef[0], coef[1])*scale)
    rms = float(np.sqrt(np.mean(r**2)))
    phase = float(np.arctan2(-coef[1], coef[0]))          # δṁ ≈ A e^{στ} cos(ωτ + φ)
    return dict(sigma=float(sg), omega=float(w), amp=amp, phase=phase, rms=rms,
                snr=amp/rms if rms > 0 else np.inf, se_sigma=se_s, se_omega=se_w)


def sliding(t, x, period_of, periods=3., per_period=16, step_frac=.25, t_from=None, t_to=None, order=4, chirp=True):
    """Скользящая оценка: dict массивов t, sigma, omega, amp, phase, rms, snr, se_sigma, se_omega.

    chirp=True — местная модель с линейно меняющимися σ и ω (local_fit_chirp): на синтетическом сигнале с
    σ′ = 1,2·10⁻³ с⁻² и окном 3 периода смещение σ̂ — 6·10⁻⁶ с⁻¹ (медиана), против 8·10⁻⁴ у модели с постоянными
    σ, ω (local_fit)."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    t_from = t[0] if t_from is None else max(t_from, t[0])
    t_to = t[-1] if t_to is None else min(t_to, t[-1])
    keys = ('t', 'sigma', 'omega', 'amp', 'phase', 'rms', 'snr', 'se_sigma', 'se_omega')
    out = {k: [] for k in keys}
    c = t_from + periods*float(period_of(t_from))/2
    while True:
        P = float(period_of(c))
        half = periods*P/2
        if c + half > t_to + 1e-9:
            break
        if c - half < t_from - 1e-9:
            c += step_frac*P
            continue
        dt = P/per_period
        tg = c + np.arange(-half, half + 1e-9, dt)
        yg = np.interp(tg, t, x)
        lam0 = complex(0., 2*np.pi/P)
        try:
            lam, R, _ = matrix_pencil(yg - yg.mean(), dt, order)
            pair = dominant_pair(lam, R, 2*np.pi/P)
            if pair is not None and abs(pair[0].imag - 2*np.pi/P) < .5*2*np.pi/P and abs(pair[0].real) < 2.:
                lam0 = pair[0]
        except (ValueError, np.linalg.LinAlgError):
            pass
        f = (local_fit_chirp if chirp else local_fit)(tg, yg, lam0)
        if f is not None and abs(f['omega'] - 2*np.pi/P) < .5*2*np.pi/P:
            out['t'].append(c)
            for k in keys[1:]:
                out[k].append(f[k])
        c += step_frac*P
    return {k: np.asarray(v) for k, v in out.items()}


def cycles(t, x, t_from=None, t_to=None, dt=None, min_sep=None):
    """Оценки по циклам на равномерной сетке dt; min_sep — наименьшее расстояние между соседними экстремумами."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    t_from = t[0] if t_from is None else t_from
    t_to = t[-1] if t_to is None else t_to
    dt = np.median(np.diff(t)) if dt is None else dt
    g = np.arange(t_from, t_to + 1e-12, dt)
    y = np.interp(g, t, x)
    d = np.diff(y)
    idx = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])) + 1
    ex = []
    for i in idx:
        kind = 1 if d[i - 1] > 0 else -1
        if ex and ex[-1][0] == kind:
            if (kind == 1 and y[i] > ex[-1][2]) or (kind == -1 and y[i] < ex[-1][2]):
                ex[-1] = (kind, g[i], y[i])
            continue
        if ex and min_sep is not None and g[i] - ex[-1][1] < min_sep:
            ex.pop()
            continue
        ex.append((kind, g[i], y[i]))
    mx = [(tt, yy) for kd, tt, yy in ex if kd == 1]
    rows = []
    for (ta, ya), (tb, yb) in zip(mx[:-1], mx[1:]):
        mins = [yy for kd, tt, yy in ex if kd == -1 and ta < tt < tb]
        if mins:
            rows.append(dict(t=.5*(ta + tb), t_max=ta, period=tb - ta, amp=.5*(.5*(ya + yb) - min(mins))))
    out = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        if r0['amp'] > 0 and r1['amp'] > 0:
            out.append(dict(t=.5*(r0['t'] + r1['t']), period=.5*(r0['period'] + r1['period']), amp=r0['amp'],
                            sigma=np.log(r1['amp']/r0['amp'])/(r1['t'] - r0['t'])))
    return out


def sprague_geers(t, c, m, t1, t2):
    """M = sqrt(ϑcc/ϑmm) − 1, P = arccos(ϑmc/sqrt(ϑmm ϑcc))/π, C = sqrt(M² + P²); ϑab = ∫ab dt/(t2 − t1)."""
    k = (t >= t1 - 1e-12) & (t <= t2 + 1e-12)
    tt, cc, mm = t[k], c[k], m[k]
    th = lambda a, b: np.trapezoid(a*b, tt)/(tt[-1] - tt[0])
    mcc, mmm, mmc = th(cc, cc), th(mm, mm), th(mm, cc)
    M = np.sqrt(mcc/mmm) - 1
    P = np.arccos(np.clip(mmc/np.sqrt(mmm*mcc), -1, 1))/np.pi
    return dict(M=float(M), P=float(P), C=float(np.hypot(M, P)))


def decay_ratio(sigma, omega):
    return np.exp(2*np.pi*np.asarray(sigma)/np.asarray(omega))


def complex_fit(t, a, t1, t2):
    """λ̂ по комплексной амплитуде моды a(t) ≈ c·e^{λ̂ t} на [t1, t2]: МНК для ln|a| и непрерывной фазы."""
    k = (t >= t1) & (t <= t2)
    tt, aa = t[k], a[k]
    s = np.polyfit(tt, np.log(np.abs(aa)), 1)[0]
    w = np.polyfit(tt, np.unwrap(np.angle(aa)), 1)[0]
    return complex(s, w)


def _design_chirp(tau, sg, w, dsg, dw, deg=2):
    """Местная модель с линейно меняющимися инкрементом и частотой: e^{στ + σ′τ²/2}·cos/sin(ωτ + ω′τ²/2)."""
    e = np.exp(sg*tau + .5*dsg*tau**2)
    ph = w*tau + .5*dw*tau**2
    return np.stack([e*np.cos(ph), e*np.sin(ph)] + [tau**k for k in range(deg + 1)], 1)


def local_fit_chirp(tg, yg, lam0, deg=2):
    """Как local_fit, но с четырьмя нелинейными параметрами (σ̂, ω̂, σ̂′, ω̂′); σ̂, ω̂ относятся к центру окна."""
    tau = tg - .5*(tg[0] + tg[-1])
    scale = np.abs(yg - yg.mean()).max() or 1.
    y = yg/scale

    def resid(prm):
        D = _design_chirp(tau, *prm, deg)
        coef = np.linalg.lstsq(D, y, rcond=None)[0]
        return D @ coef - y

    x0 = [lam0.real, abs(lam0.imag), 0., 0.]
    try:
        sol = least_squares(resid, x0, method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
    except (ValueError, np.linalg.LinAlgError):
        return None
    sg, w, dsg, dw = sol.x
    if not np.all(np.isfinite(sol.x)) or w <= 0:
        return None
    D = _design_chirp(tau, sg, w, dsg, dw, deg)
    coef = np.linalg.lstsq(D, y, rcond=None)[0]
    r = (D @ coef - y)*scale
    n, p = len(y), 4 + D.shape[1]
    s2 = float(r @ r)/max(n - p, 1)
    J = sol.jac*scale
    try:
        cov = s2*np.linalg.inv(J.T @ J)
        se_s, se_w = float(np.sqrt(max(cov[0, 0], 0))), float(np.sqrt(max(cov[1, 1], 0)))
    except np.linalg.LinAlgError:
        se_s = se_w = np.inf
    amp = float(np.hypot(coef[0], coef[1])*scale)
    rms = float(np.sqrt(np.mean(r**2)))
    phase = float(np.arctan2(-coef[1], coef[0]))
    return dict(sigma=float(sg), omega=float(w), dsigma=float(dsg), domega=float(dw), amp=amp, phase=phase, rms=rms,
                snr=amp/rms if rms > 0 else np.inf, se_sigma=se_s, se_omega=se_w)


def complex_chirp_fit(tg, ag, lam0, deg=2):
    """Комплексная амплитуда моды на окне: a(τ) ≈ C·exp(λ̂τ + λ̂′τ²/2) + b₀ + b₁τ + b₂τ² (C, b_k, λ̂, λ̂′ — комплексные),
    τ — время от центра окна. Нелинейные параметры (Re λ̂, Im λ̂, Re λ̂′, Im λ̂′) — МНК с исключением линейных;
    возвращает σ̂ = Re λ̂, ω̂ = Im λ̂, |C| (амплитуда моды в центре окна), отношение |C| к среднеквадратичному остатку
    и стандартные ошибки σ̂, ω̂."""
    tau = tg - .5*(tg[0] + tg[-1])
    scale = np.abs(ag - ag.mean()).max() or 1.
    y = ag/scale

    def design(prm):
        lm, dl = complex(prm[0], prm[1]), complex(prm[2], prm[3])
        return np.stack([np.exp(lm*tau + .5*dl*tau**2)] + [tau.astype(complex)**k for k in range(deg + 1)], 1)

    def resid(prm):
        D = design(prm)
        coef = np.linalg.lstsq(D, y, rcond=None)[0]
        r = D @ coef - y
        return np.r_[r.real, r.imag]

    try:
        sol = least_squares(resid, [lam0.real, lam0.imag, 0., 0.], method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.all(np.isfinite(sol.x)):
        return None
    D = design(sol.x)
    coef = np.linalg.lstsq(D, y, rcond=None)[0]
    r = (D @ coef - y)*scale
    n, p = 2*len(y), 4 + 2*D.shape[1]
    s2 = float(np.sum(np.abs(r)**2))/max(n - p, 1)
    J = sol.jac*scale
    try:
        cov = s2*np.linalg.inv(J.T @ J)
        se_s, se_w = float(np.sqrt(max(cov[0, 0], 0))), float(np.sqrt(max(cov[1, 1], 0)))
    except np.linalg.LinAlgError:
        se_s = se_w = np.inf
    amp = float(np.abs(coef[0])*scale)
    rms = float(np.sqrt(np.mean(np.abs(r)**2)))
    return dict(sigma=float(sol.x[0]), omega=float(sol.x[1]), dsigma=float(sol.x[2]), domega=float(sol.x[3]),
                amp=amp, rms=rms, snr=amp/rms if rms > 0 else np.inf, se_sigma=se_s, se_omega=se_w,
                c=complex(coef[0]*scale))
