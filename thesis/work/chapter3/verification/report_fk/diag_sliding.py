"""Диагностический рисунок скользящих оценок (внутренний)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
case = sys.argv[1]
z = np.load(f"data/verify/sliding_{case}.npz")
runs = sorted({k.split("__")[0] for k in z.files})
col = dict(num="k", pinn="C0", pinn_net="C9", slow="C2", tempa="C1")
fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
for r in runs:
    g = lambda q: z[f"{r}__{q}"]
    v = g("valid").astype(bool)
    t = g("t_eq")
    ax[0].semilogy(t, g("rel_amp"), ".", ms=1.5, color=col.get(r, "C3"), alpha=.3)
    ax[0].semilogy(t[v], g("rel_amp")[v], ".", ms=4, color=col.get(r, "C3"), label=r)
    ax[1].plot(t[v], g("sigma")[v] - g("sigma_ref")[v], ".", ms=4, color=col.get(r, "C3"), label=r)
    ax[2].plot(t[v], (g("omega")[v] - g("omega_ref")[v])/g("omega_ref")[v], ".", ms=4, color=col.get(r, "C3"), label=r)
ax[0].legend(); ax[0].set_ylabel("A/ṁ*")
ax[1].set_ylabel("σ̂ − σ_ref"); ax[1].set_ylim(-.1, .1); ax[1].axhline(0, color="gray")
ax[2].set_ylabel("ω̂/ω_ref − 1"); ax[2].set_ylim(-.1, .1); ax[2].axhline(0, color="gray")
fig.tight_layout(); fig.savefig(f"fig_verify/diag_sliding_{case}.png", dpi=110)
