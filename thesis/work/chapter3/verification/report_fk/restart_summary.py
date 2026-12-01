"""Сводка расчётов от состояния нейросетевого решения по классам амплитуды (внутренний сценарий)."""
import json
import numpy as np
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
BINS = [(0, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 3e-2), (3e-2, 1e9)]
out = {}
for c in CASES:
    z = np.load(f"data/restart/restart_{c}.npz")
    kf = float(z["K_FLOW"])
    h = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
    t0 = h["tau0"] + 2
    A = 2*h["m_amp_N"]*kf/h["mstar"]          # амплитуда колебаний расхода моды численного решения, доля ṁ*
    okN = (h["m_snr_N"] >= 30) & (h["m_se_N"] <= 3e-3)
    okP = (h["m_snr_P"] >= 30) & (h["m_se_P"] <= 3e-3)
    if c == "K20_N2p5":
        okN &= t0 >= 1317; okP &= t0 >= 1317
    sref = h["sigma0"] - h["kappa_re"]
    rows = []
    print(f"=== {c}: коротких расчётов {len(t0)}; численное от состояния PINN годно {okN.sum()}, PINN {okP.sum()}")
    for lo, hi in BINS:
        k = (A >= lo) & (A < hi)
        kn = k & okN
        kb = k & okN & okP
        if not k.any():
            continue
        r = dict(lo=lo, hi=hi, n=int(k.sum()), n_valid_N=int(kn.sum()), n_both=int(kb.sum()))
        if kb.any():
            ds = h["m_sigma_P"][kb] - h["m_sigma_N"][kb]
            dw = h["m_omega_P"][kb]/h["m_omega_N"][kb] - 1
            r.update(dsig_med=float(np.median(ds)), dsig_max=float(ds[np.argmax(np.abs(ds))]),
                     dw_med=float(np.median(dw)), dw_max=float(dw[np.argmax(np.abs(dw))]))
        r.update(C_med=float(np.median(h["m_C"][k])), erel_med=float(np.median(h["m_erel_end"][k])),
                 t_range=[float(t0[k].min()), float(t0[k].max())])
        rows.append(r)
        print(f"  A {lo:g}–{hi:g}: n={r['n']:3d} (числ. {r['n_valid_N']}, оба {r['n_both']})  C мед {r['C_med']:.3f}  |e|/|a| мед {r['erel_med']:.2f}"
              + (f"  Δσ мед {r['dsig_med']:+.4f} (max {r['dsig_max']:+.4f})  Δω/ω мед {r['dw_med']:+.4f}" if 'dsig_med' in r else ""))
    # проверка эталона на численном решении от состояния PINN
    dsN = (h["m_sigma_N"] - sref)[okN]
    print(f"  численное от состояния PINN: σ̂ − (σ − Re κ) медиана {np.median(dsN):+.5f}, |.|₉₀ {np.quantile(np.abs(dsN), .9):.5f}")
    out[c] = rows
json.dump(out, open("restart_summary.json", "w"), ensure_ascii=False, indent=1)
