"""Верификация колебаний единого прогона: численное решение, нейросетевое решение, численное решение при вдвое
меньшей скорости роста мощности и расчёт по программе ТЕМПА-СК (ВКР, глава 3; 07.10.2026; внутренний сценарий).

Данные (data/):
  dense/dense_FK_<режим>.npz     — квазистационарные режимы через 1 с: ṁ*, N_TPC*, λ, v, ŵ (dense_scan.py);
  verify/adiabatic_<режим>.npz   — c = ∂G_in/∂u·v (adiabatic.py);
  grid/FK_<режим>_n<N>_<TAG>.npz — численное решение на сетках из N объёмов (ṁ_in через 0,01 с);
  slow/FK_<режим>_slow2.npz      — численное решение при вдвое меньшей скорости роста мощности (slow_ramp.py);
  verify/states_<режим>.npz      — состояние нейросетевого решения по сетям окон (pinn_states.py);
  ТЕМПА-СК — книги XLSX (verify_tempa.load_series).

Сигнал — отклонение расхода на входе от квазистационарного δṁ(t) = ṁ_in(t) − ṁ*(P(t)). Эталон местного инкремента
и частоты δṁ — собственное значение с поправками первого порядка на медленное изменение режима:
    λ_ref = λ(J(u_s + η)) − κ,   η = J⁻¹ du_s/dt* (отставание медленной траектории, lag_eigs.py),
    κ = ŵ'ᴴ dv'/dt (поворот собственного вектора; v' = v/c, ŵ' = ŵ c̄, расход моды 2 Re a').
Обе поправки пропорциональны скорости роста мощности; при вдвое меньшей скорости они уменьшаются вдвое.
Результат: verify_osc.json и data/verify/sliding_<режим>.npz. Запуск: /Users/suchotin/pinn/.venv/bin/python -B verify_osc.py [режим ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/"tempa"))
import osc_lib as ol  # noqa: E402

DATA = HERE/"data"
TAG = "Radau_rtol1e-10_atol1e-12_ms0.05"
CASES = ["K20_N0p5", "K20_N1p0", "K20_N1p5", "K20_N2p0", "K20_N2p5", "K10_N1p5", "K05_N1p5", "K02_N1p5"]
SNR_MIN = 30.0          # отношение амплитуды к среднеквадратичному остатку местной модели
SE_MAX = 3e-3           # наибольшая допустимая стандартная ошибка σ̂, 1/с
DW_MAX = 0.1            # оценка относится к моде, если |ω̂/ω_ref − 1| ≤ 0,1
FACTOR_SLOW = 2.0


class Reference:
    """Квазистационарные режимы и эталон местных σ, ω для δṁ."""

    def __init__(self, case):
        dn = np.load(DATA/"dense"/f"dense_FK_{case}.npz")
        ad = np.load(DATA/"verify"/f"adiabatic_{case}.npz")
        if not np.allclose(dn["t"], ad["t"]):
            raise RuntimeError("сетки dense и adiabatic не совпадают")
        self.t = dn["t"]
        self.lam = dn["lam"]
        self.mdot = dn["mdot"]
        self.ntpc = dn["ntpc"]
        self.power = dn["power"]
        self.kflow = float(dn["K_FLOW"])
        c = ad["c"]
        vp = dn["v"]/c[:, None]
        wp = dn["w"]*np.conj(c)[:, None]
        norm = np.einsum("ij,ij->i", wp.conj(), vp)
        if np.abs(norm - 1).max() > 1e-8:
            raise RuntimeError(f"ŵ'ᴴv' ≠ 1: {np.abs(norm - 1).max():.1e}")
        dv = np.gradient(vp, self.t, axis=0)
        self.kappa = np.einsum("ij,ij->i", wp.conj(), dv)
        self.vp, self.wp, self.us = vp, wp, dn["u_s"]
        lg = np.load(DATA/"verify"/f"lag_{case}.npz")
        if not np.allclose(lg["t"], self.t):
            raise RuntimeError("сетки dense и lag не совпадают")
        self.dlag = lg["lam_lag"] - self.lam             # сдвиг из-за отставания медленной траектории
        k = np.flatnonzero(np.diff(np.sign(self.lam.real)) > 0)
        self.t_th = None
        if len(k):
            i = k[0]
            s0, s1 = self.lam.real[i], self.lam.real[i + 1]
            self.t_th = float(self.t[i] - s0*(self.t[i + 1] - self.t[i])/(s1 - s0))

    def at(self, t, rate=1.0):
        """σ, ω, σ_ref, ω_ref, ṁ*, N_TPC* в моменты t; rate — доля скорости роста мощности (1 или 1/2)."""
        f = lambda y: np.interp(t, self.t, y)
        s, w = f(self.lam.real), f(self.lam.imag)
        corr = rate*(f(self.dlag.real) - f(self.kappa.real)) + 1j*rate*(f(self.dlag.imag) - f(self.kappa.imag))
        return dict(sigma=s, omega=w, sigma_ref=s + corr.real, omega_ref=w + corr.imag,
                    sigma_frozen_kappa=s - rate*f(self.kappa.real), mdot=f(self.mdot), ntpc=f(self.ntpc))

    def mdot_star(self, t):
        from scipy.interpolate import CubicSpline
        if not hasattr(self, "_cs"):
            self._cs = CubicSpline(self.t, self.mdot)
        return self._cs(t)

    def period(self, t):
        return 2*np.pi/np.abs(np.interp(t, self.t, self.lam.imag))


def numerical(case, n=128):
    p = DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz"
    z = np.load(p)
    return z["grid_tau"] + 2.0, z["grid_mdot_in"]


def slow(case):
    """Численное решение при вдвое меньшей скорости: время приводится к моменту основной рампы с той же мощностью."""
    p = DATA/"slow"/f"FK_{case}_slow{FACTOR_SLOW:g}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    ts = z["grid_tau"]
    teq = np.where(ts > 10., 10. + (ts - 10.)/FACTOR_SLOW, ts) + 2.0
    return ts + 2.0, teq, z["grid_mdot_in"]


def pinn(case):
    z = np.load(DATA/"verify"/f"states_{case}.npz")
    k = np.isfinite(z["gin"])
    kf = float(z["K_FLOW"])
    return z["tau"][k] + 2.0, z["gin"][k]*kf, z["gin_net"][k]*kf


def tempa(case):
    import verify_tempa as vt
    S = vt.load_series()
    T = S[(case, "tempa")]
    return T.t, T.m_in


def interp_rows(tq, tg, M):
    tq = np.atleast_1d(tq)
    i = np.clip(np.searchsorted(tg, tq) - 1, 0, len(tg) - 2)
    w = ((tq - tg[i])/(tg[i + 1] - tg[i]))[:, None]
    return (1 - w)*M[i] + w*M[i + 1]


def modal_amplitude(ref, t_eq, U):
    """a(t) = ŵ'ᴴ(u − u_s): ŵ', u_s квазистационарного режима с той же мощностью (линейная интерполяция по 1 с)."""
    return np.einsum("ij,ij->i", interp_rows(t_eq, ref.t, ref.wp).conj(), U - interp_rows(t_eq, ref.t, ref.us))


def sliding_modal(ref, t, a, t_eq=None, rate=1.0, periods=2.0, per_period=16, t_from=None, t_to=None):
    """Скользящая оценка по комплексной амплитуде моды (osc_lib.complex_chirp_fit)."""
    t_eq = t if t_eq is None else t_eq
    per = lambda tt: ref.period(np.interp(tt, t, t_eq))
    t_from = t[0] if t_from is None else max(t_from, t[0])
    t_to = t[-1] if t_to is None else min(t_to, t[-1])
    keys = ("t", "sigma", "omega", "amp", "rms", "snr", "se_sigma", "se_omega")
    out = {k: [] for k in keys}
    c = t_from + periods*per(t_from)/2
    while True:
        P = float(per(c))
        half = periods*P/2
        if c + half > t_to + 1e-9:
            break
        if c - half >= t_from - 1e-9:
            tg = c + np.arange(-half, half + 1e-9, P/per_period)
            ag = np.interp(tg, t, a.real) + 1j*np.interp(tg, t, a.imag)
            lam0 = complex(ref.at(np.interp(c, t, t_eq), rate)["sigma_ref"], ref.at(np.interp(c, t, t_eq), rate)["omega_ref"])
            f = ol.complex_chirp_fit(tg, ag, lam0)
            if f is not None:
                out["t"].append(c)
                for k in keys[1:]:
                    out[k].append(f[k])
        c += P/4
    r = {k: np.asarray(v) for k, v in out.items()}
    te = np.interp(r["t"], t, t_eq)
    a_ = ref.at(te, rate)
    r.update(t_eq=te, sigma_ref=a_["sigma_ref"], omega_ref=a_["omega_ref"], sigma0=a_["sigma"], omega0=a_["omega"],
             ntpc=a_["ntpc"], rel_amp=2*r["amp"]*ref.kflow/a_["mdot"])
    r["valid"] = valid(r)
    return r


def valid(r):
    return (r["snr"] >= SNR_MIN) & (r["se_sigma"] <= SE_MAX) & (np.abs(r["omega"]/r["omega_ref"] - 1) <= DW_MAX)


def run_sliding(ref, t, m, t_from=20.0, t_to=None, teq=None, rate=1.0):
    """Скользящие оценки δṁ; teq — время основной рампы с той же мощностью (для медленного расчёта)."""
    if teq is None:
        dm = m - ref.mdot_star(t)
        per = ref.period
    else:
        dm = m - ref.mdot_star(teq)
        per = lambda tt: ref.period(np.interp(tt, t, teq))
    r = ol.sliding(t, dm, per, t_from=t_from, t_to=t_to)
    te = r["t"] if teq is None else np.interp(r["t"], t, teq)
    a = ref.at(te, rate)
    r.update(t_eq=te, sigma_ref=a["sigma_ref"], omega_ref=a["omega_ref"], sigma0=a["sigma"], omega0=a["omega"],
             ntpc=a["ntpc"], rel_amp=r["amp"]/a["mdot"])
    r["valid"] = valid(r)
    if teq is not None:                    # σ̂ и ω̂ медленного расчёта — в единицах его собственного времени
        pass
    return r


def main(cases):
    out = {}
    for case in cases:
        ref = Reference(case)
        res = {}
        tn, mn = numerical(case)
        res["num"] = run_sliding(ref, tn, mn)
        for n in (61, 256):                # влияние сетки: решение на 61 и 256 объёмах относительно эталона 128 объёмов
            if (DATA/"grid"/f"FK_{case}_n{n}_{TAG}.npz").exists():
                tq, mq = numerical(case, n)
                res[f"num{n}"] = run_sliding(ref, tq, mq)
        tp, mp, mp_net = pinn(case)
        res["pinn"] = run_sliding(ref, tp, mp)
        res["pinn_net"] = run_sliding(ref, tp, mp_net)
        sl = slow(case)
        if sl is not None:
            res["slow"] = run_sliding(ref, sl[0], sl[2], teq=sl[1], rate=1/FACTOR_SLOW)
        tt, mt = tempa(case)
        res["tempa"] = run_sliding(ref, tt, mt)
        # по амплитуде моды: численное решение (ramp_modal_all, 0,05 с), PINN (по сетям окон, 0,05 с)
        rm = DATA/"ramp_modal_all"/f"{case}.npz"
        if rm.exists():
            z = np.load(rm, allow_pickle=True)
            tz = z["tau"] + 2.0
            k = (tz >= ref.t[0]) & (tz <= ref.t[-1]) & np.isfinite(z["U_int"][:, 0])
            if case == "K20_N2p5":
                k &= tz >= 1317.0          # раньше ведущей колебательной модой была другая (переход при 1315 с)
            res["num_m"] = sliding_modal(ref, tz[k], modal_amplitude(ref, tz[k], z["U_int"][k]))
            zp = np.load(DATA/"verify"/f"states_{case}.npz")
            tp_ = zp["tau"] + 2.0
            kp = np.isfinite(zp["U"][:, 0]) & (tp_ >= tz[k][0]) & (tp_ <= ref.t[-1])
            res["pinn_m"] = sliding_modal(ref, tp_[kp], modal_amplitude(ref, tp_[kp], zp["U"][kp]))
        np.savez_compressed(DATA/"verify"/f"sliding_{case}.npz",
                            **{f"{k}__{q}": v for k, r in res.items() for q, v in r.items()})
        summ = dict(t_th=ref.t_th)
        for k, r in res.items():
            v = r["valid"]
            ds = (r["sigma"] - r["sigma_ref"])[v]
            dw = (r["omega"] - r["omega_ref"])[v]
            summ[k] = dict(n=int(len(r["t"])), n_valid=int(v.sum()),
                           dsigma_med=float(np.median(ds)) if v.any() else None,
                           dsigma_absmax=float(np.abs(ds).max()) if v.any() else None,
                           domega_rel_med=float(np.median(dw/r["omega_ref"][v])) if v.any() else None)
        out[case] = summ
        print(case, json.dumps(summ, ensure_ascii=False))
    (HERE/"verify_osc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or CASES)
