import numpy as np
from scipy.integrate import solve_ivp
s1, tc, kap = 1e-4, 300.0, 50.0          # sigma = s1 (t - tc), Re c1 = -kap
def f(t, u): s = s1*(t-tc); return [2*u[0]*(s - kap*u[0])]
sol = solve_ivp(f, (0, 1500), [1e-6], rtol=1e-10, atol=1e-30, dense_output=True)
for tq in [700, 800, 1000, 1200, 1500]:
    s = s1*(tq-tc); ueq = s/kap
    print(f"t-tc={tq-tc:5.0f}: A^2/A*^2 = {sol.sol(tq)[0]/ueq:.4f}; formula 1 - sdot/(2 s^2) = {1 - s1/(2*s*s):.4f}")
