"""Small sanity checks of the signal-analysis formulas used in the report.
Synthetic signals only; runs in a few seconds on a laptop.
"""
import numpy as np
from scipy.signal import hilbert
from scipy.integrate import cumulative_trapezoid as ctz

rng = np.random.default_rng(0)
T0 = 5.0
w0 = 2 * np.pi / T0
dt = 0.02


def analytic(x, t, pad=None):
    n = len(x)
    if pad == "reflect":
        k = n // 2
        xe = np.concatenate([x[k:0:-1], x, x[-2:-k - 2:-1]])
        z = hilbert(xe)[k:k + n]
    else:
        z = hilbert(x)
    A = np.abs(z)
    ph = np.unwrap(np.angle(z))
    return A, np.gradient(np.log(A), t), np.gradient(ph, t)


def mpm(y, dt, M=2, Lfrac=1 / 3):
    """Matrix pencil (Hua & Sarkar 1990): continuous-time poles of the M dominant modes."""
    N = len(y)
    L = max(M, int(N * Lfrac))
    Y = np.array([y[i:i + L + 1] for i in range(N - L)])
    _, _, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh.conj().T[:, :M]
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1, :]) @ V[1:, :])
    return np.log(z.astype(complex)) / dt


print("=== A. Hilbert (FFT) edge effects, x=e^{s t}cos(w t+0.3), 20 periods ===")
print("    error in sigma_hat and omega_hat (relative to omega) vs distance from record ends")
for ratio in [0.0, 0.01, 0.03, -0.03]:
    s0 = ratio * w0
    t = np.arange(0, 20 * T0, dt)
    x = np.exp(s0 * t) * np.cos(w0 * t + 0.3)
    for pad in [None, "reflect"]:
        A, sig, om = analytic(x, t, pad)
        row = []
        for kper in [1, 2, 4]:
            m = (t > kper * T0) & (t < t[-1] - kper * T0)
            e = max(np.max(np.abs(sig[m] - s0)), np.max(np.abs(om[m] - w0))) / w0
            row.append(f"{kper}T:{e:.1e}")
        print(f"  sigma/omega={ratio:+.2f} pad={str(pad):7s} " + "  ".join(row))

print("\n=== B. Slow ramp: sigma=s1(t-tc), omega=w0+w1(t-tc), slowly varying mean ===")
t = np.arange(0, 600, dt)
tc, s1, w1 = 300.0, 1e-4, -1e-4
sig_true = s1 * (t - tc)
om_true = w0 + w1 * (t - tc)
lnA = ctz(sig_true, t, initial=0.0)
phi = ctz(om_true, t, initial=0.0)
base = 1.0 + 0.2 * (t / t[-1]) ** 2
osc = 1e-2 * np.exp(lnA - lnA.max()) * np.cos(phi)
x = base + osc
m = (t > 4 * T0) & (t < t[-1] - 4 * T0)
mid = (t > 0.25 * t[-1]) & (t < 0.75 * t[-1])
kma = int(round(T0 / dt))
xpad = np.pad(x, kma, mode="reflect")
xma = np.convolve(xpad, np.ones(kma) / kma, "same")[kma:-kma]
for name, xd in [("known base x*(P(t))", x - base),
                 ("1-period moving average", x - xma)]:
    A, sig, om = analytic(xd, t, "reflect")
    # local linear regression of ln A and phase over 2 periods (log-decrement-like smoothing)
    w2 = int(round(2 * T0 / dt))
    idx = np.arange(w2, len(t) - w2, 25)
    lA = np.log(A)
    phs = np.unwrap(np.angle(hilbert(np.pad(xd, len(xd) // 2, mode="reflect"))))[len(xd) // 2:len(xd) // 2 + len(xd)]
    s_lr = np.array([np.polyfit(t[i - w2 // 2:i + w2 // 2] - t[i], lA[i - w2 // 2:i + w2 // 2], 1)[0] for i in idx])
    o_lr = np.array([np.polyfit(t[i - w2 // 2:i + w2 // 2] - t[i], phs[i - w2 // 2:i + w2 // 2], 1)[0] for i in idx])
    mi = (t[idx] > 0.25 * t[-1]) & (t[idx] < 0.75 * t[-1])
    print(f"  detrend={name:24s}: pointwise, |t|>4T from ends: max|dsig|={np.max(np.abs(sig[m]-sig_true[m])):.1e} 1/s, "
          f"max|dom|/w0={np.max(np.abs(om[m]-om_true[m]))/w0:.1e}; middle half: "
          f"{np.max(np.abs(sig[mid]-sig_true[mid])):.1e} / {np.max(np.abs(om[mid]-om_true[mid]))/w0:.1e}; "
          f"2T-regression, middle half: {np.max(np.abs(s_lr[mi]-sig_true[idx][mi])):.1e} / "
          f"{np.max(np.abs(o_lr[mi]-om_true[idx][mi]))/w0:.1e}; argmin A at t={t[m][np.argmin(A[m])]:.1f} (tc={tc:.0f})")

print("\n=== C. Additive noise floor eta (relative to max amplitude 1e-2) ===")
w = int(round(2 * T0 / dt))
for eta_rel in [1e-6, 1e-4, 1e-3]:
    eta = 1e-2 * eta_rel
    xn = osc + eta * rng.standard_normal(len(t))
    A, sig, om = analytic(xn, t, "reflect")
    lA = np.log(A)
    idx = np.arange(w, len(t) - w, 25)
    sig_lr = np.array([np.polyfit(t[i - w // 2:i + w // 2] - t[i], lA[i - w // 2:i + w // 2], 1)[0] for i in idx])
    good = (A[idx] > 30 * eta) & (t[idx] > 4 * T0) & (t[idx] < t[-1] - 4 * T0)
    p = np.polyfit(t[idx][good], sig_lr[good], 1)
    print(f"  eta/Amax={eta_rel:.0e}: argmin A at t={t[m][np.argmin(A[m])]:6.1f}; "
          f"tc from fit sigma_hat(t)=a(t-tc) on A>30eta: {-p[1]/p[0]:6.1f} s; a={p[0]:.2e} (true {s1:.0e})")

print("\n=== D. Onset time vs seed/noise: z'=(s1(t-tc)+i w0)z + eta*xi, z(t0)=A0 ===")
dts = 0.01
t0 = tc - 300.0
tt = np.arange(t0, tc + 800.0, dts)
Ath, A0 = 1e-1, 1e-3
for eta in [0.0, 1e-8, 1e-6, 1e-4]:
    nrep = 200 if eta > 0 else 1
    z = np.full(nrep, A0 + 0j)
    ons = np.full(nrep, np.nan)
    for i, ti in enumerate(tt[:-1]):
        z = z * np.exp((s1 * (ti - tc) + 1j * w0) * dts)
        if eta > 0:
            z += eta * np.sqrt(dts) * (rng.standard_normal(nrep) + 1j * rng.standard_normal(nrep)) / np.sqrt(2)
        hit = np.isnan(ons) & (np.abs(z) > Ath)
        ons[hit] = tt[i + 1]
        if not np.isnan(ons).any():
            break
    Amin = np.hypot(A0 * np.exp(-s1 * (t0 - tc) ** 2 / 2), eta * (np.pi / s1) ** 0.25)
    pred = np.sqrt(2 * np.log(Ath / Amin) / s1)
    print(f"  eta={eta:.0e}: t_on-tc = {np.nanmean(ons)-tc:6.1f} s (sd {np.nanstd(ons):4.1f}); "
          f"formula sqrt(2 ln(Ath/Amin)/s1) = {pred:6.1f} s; Amin={Amin:.1e}")

print("\n=== E. Sliding-window matrix pencil on the ramp signal (case B, no noise) ===")
for Tw in [2 * T0, 3 * T0]:
    nw = int(round(Tw / dt))
    es, ew = [], []
    for i0 in range(int(20 / dt), len(t) - nw - int(20 / dt), int(10 / dt)):
        lam = mpm(osc[i0:i0 + nw][::5], dt * 5, M=2)
        lam = lam[np.argmax(lam.imag)]
        tcen = t[i0] + Tw / 2
        es.append(lam.real - s1 * (tcen - tc))
        ew.append((lam.imag - (w0 + w1 * (tcen - tc))) / w0)
    print(f"  window {Tw/T0:.0f} periods: max|sigma err|={np.max(np.abs(es)):.1e} 1/s, "
          f"max rel|omega err|={np.max(np.abs(ew)):.1e}")

print("\n=== F. Sprague-Geers M,P for c(t)=m(t) with 1% longer period ===")
for ncyc in [5, 10, 20, 40]:
    t = np.arange(0, ncyc * T0, dt)
    for gname, env in [("const", np.ones_like(t)), ("growing s/w=0.02", np.exp(0.02 * w0 * t))]:
        m_, c_ = env * np.cos(w0 * t), env * np.cos(w0 * t / 1.01)
        Jmm, Jcc, Jmc = np.mean(m_ * m_), np.mean(c_ * c_), np.mean(m_ * c_)
        M = np.sqrt(Jcc / Jmm) - 1
        P = np.arccos(Jmc / np.sqrt(Jmm * Jcc)) / np.pi
        print(f"  {ncyc:3d} cycles, env={gname:17s}: M_SG={M:+.3f}  P_SG={P:.3f}  C_SG={np.hypot(M, P):.3f}")
