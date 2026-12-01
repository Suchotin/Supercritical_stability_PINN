"""Check first-order adiabatic (WKB) correction for the growth rate measured on an observable
x' = A(t) x,  A = S(t) [[s(t), -w],[w, s(t)]] S(t)^-1,  S = [[1, k(t)],[0, g(t)]] (non-normal, slowly varying)
prediction:  sigma_y = Re lam + d/dt ln|e^T v| - Re(w^H v'),  omega_y = Im lam + d/dt arg(e^T v) - Im(w^H v')
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
T0 = 5.0; w0 = 2*np.pi/T0
tc, s1 = 300.0, 1e-4
def sig(t): return s1*(t-tc)
def k(t): return 0.8*np.sin(2*np.pi*t/400.0)        # slowly varying shear
def g(t): return 1.0 + 0.5*np.cos(2*np.pi*t/300.0)  # slowly varying scaling
def Amat(t):
    S = np.array([[1.0, k(t)], [0.0, g(t)]])
    B = np.array([[sig(t), -w0], [w0, sig(t)]])
    return S @ B @ np.linalg.inv(S)
sol = solve_ivp(lambda t, x: Amat(t) @ x, (0, 600), [1e-3, 0.0], rtol=1e-11, atol=1e-16, max_step=0.05, dense_output=True)
dt = 0.01
t = np.arange(0, 600, dt)
y = sol.sol(t)[0]                      # observable e^T x, e=(1,0)
# eigen-structure of frozen A(t): eigenvector of B for lam = s + i w0 is (1, -i)/sqrt2 -> v = S (1,-i)
def vw(t):
    S = np.array([[1.0, k(t)], [0.0, g(t)]])
    v = S @ np.array([1.0, -1j])
    wH = np.array([1.0, 1j]) @ np.linalg.inv(S) / 2.0   # left eigenvector, wH v = 1
    return v, wH
h = 1e-3
corr_s, corr_w = [], []
for ti in t:
    v, wH = vw(ti); vp = (vw(ti+h)[0]-vw(ti-h)[0])/(2*h)
    ey = v[0]; eyp = vp[0]
    dln = (eyp/ey)                       # d/dt ln(e^T v) (complex)
    q = wH @ vp
    corr_s.append(dln.real - q.real); corr_w.append(dln.imag - q.imag)
corr_s = np.array(corr_s); corr_w = np.array(corr_w)
# measured growth rate via log of successive peak heights (log decrement), assigned to mid-point
pk, _ = find_peaks(y); pk = pk[1:-1]
tp = t[pk]; hp = y[pk]
s_meas = np.diff(np.log(hp))/np.diff(tp); tm = 0.5*(tp[1:]+tp[:-1])
w_meas = 2*np.pi/np.diff(tp)
sel = (tm > 50) & (tm < 550)
s_froz = sig(tm[sel]); s_corr = s_froz + np.interp(tm[sel], t, corr_s)
w_corr = w0 + np.interp(tm[sel], t, corr_w)
print("max |sigma_meas - Re lam|            =", np.max(np.abs(s_meas[sel]-s_froz)))
print("max |sigma_meas - (Re lam + corr)|   =", np.max(np.abs(s_meas[sel]-s_corr)))
print("max |omega_meas - w0|/w0             =", np.max(np.abs(w_meas[sel]-w0))/w0)
print("max |omega_meas - (w0+corr)|/w0      =", np.max(np.abs(w_meas[sel]-w_corr))/w0)
# threshold estimate: zero of linear fit of s_meas vs t (naive) vs corrected
p = np.polyfit(tm[sel], s_meas[sel], 1); print("naive tc from sigma_meas(t) fit:", -p[1]/p[0], "(true 300)")
p2 = np.polyfit(tm[sel], s_meas[sel]-np.interp(tm[sel], t, corr_s), 1); print("tc after adiabatic correction:", -p2[1]/p2[0])
