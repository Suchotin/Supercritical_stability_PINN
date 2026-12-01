"""Стационарное решение действующей донорной МКО-системы, без нейросети.

Исходная физика и уравнения импортируются без изменений. Численное решение
ищется непосредственно из стационарных уравнений, не временным выходом на
стационар. Ошибки оцениваются в центрах КО относительно непрерывного решения
той же физической модели; нормировка энтальпии — полный непрерывный нагрев.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq
import torch

from reference import build_context, numerical_reference
from stability_eigs import steady_state

HERE = Path(__file__).resolve().parent


def _metrics(error, scale):
    error = np.asarray(error, dtype=float)
    return {
        "max_absolute": float(np.abs(error).max()),
        "rms_absolute": float(np.sqrt(np.mean(error**2))),
        "max_relative_to_scale": float(np.abs(error).max() / scale),
        "rms_relative_to_scale": float(np.sqrt(np.mean(error**2)) / scale),
        "mean_signed_relative_to_scale": float(error.mean() / scale),
        "normalization_scale": float(scale),
    }


def central_discrete_reference(ctx, z, g_reference):
    """Контроль центральной дискретизации: линейный h, midpoint-импульс.

    Полная Type-B реконструкция воспроизводит постоянный G и линейный h на
    гранях. Здесь корень находится непосредственно для этого стационарного
    профиля. Это контроль пространственной дискретизации, не код статьи.
    """
    start = time.perf_counter()
    zt = ctx.tensor(z)
    wt = torch.ones_like(zt) / len(z)
    evaluations = 0

    def balance(g):
        nonlocal evaluations
        evaluations += 1
        with torch.no_grad():
            dp = ctx.pressure(torch.full_like(zt, g), ctx.profile(g, zt),
                              g, g, ctx.profile(g, 1.0), wt)
        return float(dp) - ctx.c.dpi_star

    admissible, roots = [], []
    for g in np.geomspace(0.05, 10.0, 200):
        if not ctx.system.h_lo < ctx.profile(g, 1.0) < ctx.system.h_hi:
            continue
        residual = balance(g)
        if admissible and residual * admissible[-1][1] < 0:
            roots.append(brentq(balance, admissible[-1][0], g, xtol=1e-13))
        admissible.append((g, residual))
    if not roots:
        raise RuntimeError("Не найден допустимый central_discrete стационарный корень")
    g = roots[-1]
    solve_seconds = time.perf_counter() - start
    h = ctx.h_in + ctx.q / g * z
    G = np.full_like(z, g)
    h_cont = ctx.h_in + ctx.q / g_reference * z
    rise = ctx.q / g_reference
    with torch.no_grad():
        parts = ctx.pressure_terms(ctx.tensor(G), ctx.tensor(h), g, g,
                                   ctx.profile(g, 1.0), wt)
    faces = np.linspace(0.0, 1.0, len(z) + 1)
    face_h = ctx.h_in + ctx.q / g * faces
    face_G = np.full_like(faces, g)
    mass = np.diff(face_G) * len(z)
    energy = np.diff(face_G * face_h) * len(z) - ctx.q
    data = {
        "definition": "constant G and affine h; full polynomial reproduction on shared faces; midpoint pressure integral",
        "is_article_implementation": False,
        "N": len(z),
        "g_star": g,
        "Gin_star": g, "Gout_star": g,
        "mdot_kg_s": g * ctx.system.kflow,
        "h_out_star": ctx.profile(g, 1.0),
        "pressure_terms_star": {k: float(v) for k, v in parts.items()},
        "pressure_residual_star": float(parts["total"]) - ctx.c.dpi_star,
        "mass_residual_raw_max": float(np.abs(mass).max()),
        "energy_residual_raw_max": float(np.abs(energy).max()),
        "errors_at_cv_centers": {
            "G_star": _metrics(G - g_reference, g_reference),
            "h_star_normalized_by_rise": _metrics(h - h_cont, rise),
        },
        "timings_seconds": {"scalar_scan_and_brent": solve_seconds},
        "balance_evaluations": evaluations,
        "admissible_roots_g_star": roots,
        "note": "MLS roundoff or regularization is not folded into this analytic polynomial-reproduction control.",
    }
    assert abs(data["pressure_residual_star"]) < 1e-10, data
    return data, {
        "central_G_star": G,
        "central_h_star": h,
        "central_Gin_star": np.array(g),
        "central_Gout_star": np.array(g),
        "central_G_error_star": G - g_reference,
        "central_h_error_star": h - h_cont,
        "central_mass_face_flux_star": face_G,
        "central_enthalpy_face_flux_star": face_G * face_h,
    }


def run_fvm_reference(ctx=None, ref=None):
    """Возвращает (JSON-совместимый словарь, словарь массивов для npz).

    При переданном ctx загрузка физики не повторяется. ref — результат
    numerical_reference или содержимое reference.json. Время scalar root
    отделено от общего steady_state, который дополнительно строит Якобиан.
    """
    begin = time.perf_counter()
    if ctx is None:
        ctx = build_context()
        load_seconds = time.perf_counter() - begin
    else:
        load_seconds = 0.0
    if ctx.system.n != 128:
        raise ValueError("Этот контрольный расчёт определён для 128 КО")
    reference_begin = time.perf_counter()
    if ref is None:
        path = HERE / "reference.json"
        if path.exists():
            ref = json.loads(path.read_text())
        else:
            ref = numerical_reference(ctx)
    meta = ref["metadata"]
    if (meta["case"] != ctx.case or meta["regime_original_time_s"] != ctx.regime_s
            or not np.isclose(meta["q_star"], ctx.q, rtol=1e-13, atol=0)
            or meta["physics_id"] != ctx.ns.get("PHYSICS_ID")):
        raise ValueError("Непрерывный эталон относится к другой постановке")
    reference_seconds = time.perf_counter() - reference_begin

    # Изолированный shallow-copy пространства имён: исходный загрузчик и его
    # глобальные функции не меняются. Обёртка только измеряет вызов scalar root.
    measured = []
    original_steady_profile = ctx.ns["steady_profile"]

    def timed_profile(ns, regime):
        t0 = time.perf_counter()
        value = original_steady_profile(ns, regime)
        measured.append(time.perf_counter() - t0)
        return value

    timed_ns = dict(ctx.ns, steady_profile=timed_profile)
    solve_begin = time.perf_counter()
    u, q, power, jacobian, residual_initial, residual_final, profile_g = steady_state(
        ctx.system, timed_ns, ctx.regime_s,
    )
    solve_seconds = time.perf_counter() - solve_begin
    post_begin = time.perf_counter()
    s, c = ctx.system, ctx.c
    state = ctx.tensor(u)
    h = state[:-1].reshape(1, -1)
    integral = state[-1:].reshape(1)
    with torch.no_grad():
        G, Gin, dh, rho, chi, faces = s.reduce(h, integral, ctx.tensor([q]))
        Gout = faces[:, -1]
        pressure_parts = s.pressure_terms(
            G, rho, s.friction(G, h, power), s.v, Gin, Gout,
            s.rho_in, c.Fr, c.kin, c.kout,
        )
        tstar = (ctx.regime_s - 2.0) / s.kt
        zeros = torch.zeros_like(G)
        residuals = s.residual(G, h, Gin, zeros, zeros, np.array([tstar]))
        gf, ghf = s.transport(G, h, Gin.reshape(1, 1), s.h_in, ctx.ns["A_C"],
                             ctx.ns["A_L"], ctx.ns["A_R"], ctx.ns["UPWIND"])
        rm_raw = (gf[:, 1:] - gf[:, :-1]) / s.v
        re_raw = (ghf[:, 1:] - ghf[:, :-1]) / s.v - q

    z = ctx.ns["zp_t"].detach().cpu().numpy().reshape(-1)
    gv = G.cpu().numpy().reshape(-1)
    hv = h.cpu().numpy().reshape(-1)
    gs = float(ref["continuous"]["g_star"])
    g_cont = np.full_like(z, gs)
    h_cont = s.h_in + q / gs * z
    rise = q / gs
    hscale = c.Cp_pc / c.beta_pc
    gin, gout = float(Gin), float(Gout)
    gerror, herror = gv - g_cont, hv - h_cont
    solver = {
        "method": "steady_profile: admissible scalar flow scan + Brent; RHS Newton refinement",
        "uses_time_integrator": False,
        "spatial_scheme": "original conservative donor finite volumes, positive-flow branch",
        "N": s.n,
        "max_rhs_before_newton": residual_initial,
        "max_rhs_after_newton": residual_final,
        "max_enthalpy_time_derivative": float(dh.abs().max()),
        "normalized_residual_max": dict(zip(
            ("mass", "energy", "momentum"),
            [float(r.abs().max()) for r in residuals],
        )),
        "raw_stationary_mass_residual_max": float(rm_raw.abs().max()),
        "raw_stationary_energy_residual_max": float(re_raw.abs().max()),
        "raw_pressure_residual_star": float(pressure_parts["total"]) - c.dpi_star,
        "jacobian_shape": list(jacobian.shape),
    }
    result = {
        "metadata": ctx.metadata(),
        "solver": solver,
        "solution": {
            "G_min_star": float(gv.min()), "G_max_star": float(gv.max()),
            "Gin_star": gin, "Gout_star": gout,
            "mdot_in_kg_s": gin * s.kflow,
            "mdot_out_kg_s": gout * s.kflow,
            "I_star": float(integral),
            "h_last_cv_star": float(hv[-1]),
            "h_last_cv_J_kg": float(c.h_pc + hv[-1] * hscale),
            "scalar_profile_g_before_newton": profile_g,
            "pressure_terms_star": {key: float(value) for key, value in pressure_parts.items()},
        },
        "continuous_reference": {
            "G_star": gs, "mdot_kg_s": gs * s.kflow,
            "h_rise_star": rise,
            "h_rise_J_kg": rise * hscale,
            "quadrature_order": ref["continuous"]["quadrature_order"],
        },
        "errors_at_cv_centers": {
            "G_star": _metrics(gerror, gs),
            "mdot_kg_s": _metrics(gerror * s.kflow, gs * s.kflow),
            "h_star_normalized_by_rise": _metrics(herror, rise),
            "h_J_kg_normalized_by_rise": _metrics(herror * hscale, rise * hscale),
            "Gin_relative": gin / gs - 1.0,
            "Gout_relative": gout / gs - 1.0,
            "location_convention": "z_i=(i+1/2)/N, same physical center for both solutions",
            "enthalpy_normalization": "full continuous rise h(1)-h(0); not h itself",
            "donor_shift_is_included_in_error": True,
        },
        "timings_seconds": {
            "physics_load": load_seconds,
            "continuous_reference_read_or_compute": reference_seconds,
            "scalar_steady_profile_scan_and_brent": sum(measured),
            "steady_state_total_including_newton_and_jacobian": solve_seconds,
            "newton_and_jacobian_overhead": solve_seconds - sum(measured),
            "postprocess": time.perf_counter() - post_begin,
        },
        "limitations": [
            "Single steady positive-flow case; no transient accuracy comparison.",
            "Timings are one CPU run, not a performance benchmark.",
            "The donor enthalpy half-cell shift is retained, not fitted to the continuous profile.",
        ],
    }
    central_result, central_arrays = central_discrete_reference(ctx, z, gs)
    result["central_discrete"] = central_result
    arrays = {
        "z_star": z, "z_m": z * c.L,
        "G_star": gv, "h_star": hv,
        "Gin_star": np.array(gin), "Gout_star": np.array(gout),
        "mdot_kg_s": gv * s.kflow,
        "h_J_kg": c.h_pc + hv * hscale,
        "G_reference_star": g_cont, "h_reference_star": h_cont,
        "mdot_reference_kg_s": g_cont * s.kflow,
        "h_reference_J_kg": c.h_pc + h_cont * hscale,
        "G_error_star": gerror, "h_error_star": herror,
        "mass_face_flux_star": gf.cpu().numpy().reshape(-1),
        "enthalpy_face_flux_star": ghf.cpu().numpy().reshape(-1),
        "cv_volume_star": s.v.cpu().numpy().reshape(-1),
        "reduced_state": np.asarray(u),
        "mass_residual_raw": rm_raw.cpu().numpy().reshape(-1),
        "energy_residual_raw": re_raw.cpu().numpy().reshape(-1),
        "q_star": np.array(q), "power_W": np.array(power),
    }
    arrays.update(central_arrays)
    assert max(solver["normalized_residual_max"].values()) < 1e-10, solver
    return result, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "fvm_reference.json")
    args = parser.parse_args()
    result, arrays = run_fvm_reference()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    print(json.dumps({"output": str(args.output), "solver": result["solver"],
                      "errors": result["errors_at_cv_centers"],
                      "timings": result["timings_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
