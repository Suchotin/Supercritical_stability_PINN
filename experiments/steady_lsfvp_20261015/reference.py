"""Стационарный эталон и действующие замыкания модели канала.

Физика импортируется из исходного пакета FK; исходники не изменяются.
Непрерывный эталон использует G=const, h=h_in+q*z/G и скалярный баланс
импульса. Стационарное решение донорных 128 КО доступно только отдельно:
его смещение профиля энтальпии на полшага не переносится в эталон PDE.
Все величины функций pressure/profile безразмерные, мощность power_W в Вт.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
INTEGRATOR = PROJECT / "independent_integrator_v5_20261004"
if str(INTEGRATOR) not in sys.path:
    sys.path.insert(0, str(INTEGRATOR))
from v5_system import BUNDLES, V5System, load_namespace  # noqa: E402


@dataclass
class SteadyContext:
    ns: dict
    system: V5System
    case: str
    regime_s: float
    q: float
    power_W: float

    @property
    def c(self):
        return self.system.c

    @property
    def dtype(self):
        return self.system.dtype

    @property
    def device(self):
        return self.system.device

    @property
    def h_in(self):
        return self.system.h_in

    @property
    def rho_in(self):
        return self.system.rho_in

    def tensor(self, value):
        return torch.as_tensor(value, dtype=self.dtype, device=self.device)

    def gauss(self, n: int):
        """Узлы и веса Gauss–Legendre для интеграла по 0 <= z* <= 1."""
        nodes, weights = np.polynomial.legendre.leggauss(int(n))
        return self.tensor((nodes + 1.0) / 2.0), self.tensor(weights / 2.0)

    def profile(self, g, z):
        """Энтальпия непрерывного стационарного решения при заданном g."""
        return self.h_in + self.q / g * z

    def pressure_terms(self, Gquad, hquad, Gin, Gout, hout, quad_weights):
        """Члены Δπ*; плотность выхода вычисляется именно при z*=1.

        Аргументы описывают один стационарный профиль. Gquad/hquad/weights
        допускают формы (n,) и (n,1); граничные значения скалярные.
        Сохраняет граф autograd для расхода, энтальпии и граничных значений.
        Граничная модель камер соответствует действующей прямоточной задаче.
        """
        g = self.tensor(Gquad).reshape(-1)
        h = self.tensor(hquad).reshape(-1)
        weights = self.tensor(quad_weights).reshape(-1)
        gin = self.tensor(Gin).reshape(())
        gout = self.tensor(Gout).reshape(())
        h_out = self.tensor(hout).reshape(())
        if g.numel() != h.numel() or g.numel() != weights.numel():
            raise ValueError("Gquad, hquad и quad_weights должны иметь одинаковую длину")
        rho = self.system.rho_chi(h)[0]
        rho_out = self.system.rho_chi(h_out.reshape(1))[0].reshape(())
        lam = self.system.friction(g, h, self.power_W).reshape(-1)
        c = self.c
        result = {
            "gravity": (weights * rho / c.Fr).sum(),
            "friction": (weights * lam * g * g.abs() / rho).sum(),
            "local_in": 0.5 * c.kin * gin * gin.abs() / self.rho_in,
            "local_out": 0.5 * c.kout * gout * gout.abs() / rho_out,
            "convection": gout.square() / rho_out - gin.square() / self.rho_in,
            "reversible_in": 0.5 * gin.square() / self.rho_in,
            "reversible_out": -0.5 * gout.square() / rho_out,
        }
        result["total"] = sum(result.values())
        return result

    def pressure(self, Gquad, hquad, Gin, Gout, hout, quad_weights):
        return self.pressure_terms(Gquad, hquad, Gin, Gout, hout, quad_weights)["total"]

    def metadata(self):
        c = self.c
        return {
            "case": self.case,
            "regime_original_time_s": self.regime_s,
            "power_W": self.power_W,
            "q_star": self.q,
            "physics_id": self.ns.get("PHYSICS_ID"),
            "friction_model": c.friction_model,
            "eos_model": "IAPWS-95",
            "viscosity_model": "IAPWS R12-08",
            "eos_sha256": self.ns["eos25_ext"].fingerprint,
            "thermal_sha256": self.ns["kirillov74"].fingerprint,
            "L_m": float(c.L),
            "Dh_m": float(c.Dh),
            "A_m2": float(c.A),
            "property_pressure_Pa": float(c.p_ref),
            "pressure_drop_Pa": float(c.dp_ch),
            "dpi_star": float(c.dpi_star),
            "kin": float(c.kin),
            "kout": float(c.kout),
            "h_in_star": self.h_in,
            "rho_in_star": self.rho_in,
            "h_in_J_kg": float(c.h_pc + self.h_in * c.Cp_pc / c.beta_pc),
            "K_FLOW_kg_s": self.system.kflow,
            "K_TIME_s": self.system.kt,
            "rho_pc_kg_m3": float(c.rho_pc),
            "h_pc_J_kg": float(c.h_pc),
            "enthalpy_scale_J_kg": float(c.Cp_pc / c.beta_pc),
            "eos_hstar_bounds": [self.system.h_lo, self.system.h_hi],
        }


def build_context(case="FK_K20_N1p5", regime_s=1000.0, n_cv=128):
    """Загрузить актуальные EOS и замыкания без обучения/временного расчёта."""
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        ns = load_namespace(BUNDLES[case], int(n_cv))
    system = V5System(ns)
    tstar = (float(regime_s) - 2.0) / system.kt
    return SteadyContext(ns, system, case, float(regime_s), system.q(tstar),
                         float(system.power_W(tstar)))


def numerical_reference(ctx: SteadyContext, orders=(1024, 2048), include_donor=False):
    """Непрерывное стационарное решение, уточнение квадратуры, отдельно donor."""
    rows = []
    for order in orders:
        z, w = ctx.gauss(order)

        def balance(g):
            with torch.no_grad():
                p = ctx.pressure(torch.full_like(z, g), ctx.profile(g, z), g, g,
                                 ctx.profile(g, 1.0), w)
            return float(p) - ctx.c.dpi_star

        # Сохраняем высокорасходную ветвь, как в исходном steady_profile.
        admissible, roots = [], []
        for g in np.geomspace(0.05, 10.0, 200):
            hout = ctx.profile(g, 1.0)
            if not ctx.system.h_lo < hout < ctx.system.h_hi:
                continue
            value = balance(g)
            if admissible and value * admissible[-1][1] < 0:
                roots.append(brentq(balance, admissible[-1][0], g, xtol=1e-13))
            admissible.append((g, value))
        if not roots:
            raise RuntimeError("Не найден допустимый стационарный корень расхода")
        g = roots[-1]
        with torch.no_grad():
            parts = ctx.pressure_terms(torch.full_like(z, g), ctx.profile(g, z),
                                       g, g, ctx.profile(g, 1.0), w)
        rows.append({
            "quadrature_order": int(order),
            "g_star": g,
            "mdot_kg_s": g * ctx.system.kflow,
            "h_out_star": ctx.profile(g, 1.0),
            "h_out_J_kg": float(ctx.c.h_pc + ctx.profile(g, 1.0) * ctx.c.Cp_pc / ctx.c.beta_pc),
            "pressure_residual_star": balance(g),
            "pressure_terms_star": {k: float(v) for k, v in parts.items()},
            "admissible_roots_g_star": roots,
        })
    result = {
        "metadata": ctx.metadata(),
        "reference_kind": "continuous steady PDE: constant G, affine h; scalar pressure root",
        "continuous": rows[-1],
        "quadrature_refinement": rows,
    }
    if len(rows) > 1:
        result["quadrature_relative_flow_change"] = abs(rows[-1]["g_star"] / rows[-2]["g_star"] - 1.0)
    if include_donor:
        from stability_eigs import steady_state
        u, q, power, _, r0, r1, g = steady_state(ctx.system, ctx.ns, ctx.regime_s)
        result["donor"] = {
            "N": ctx.system.n,
            "g_star": g,
            "mdot_kg_s": g * ctx.system.kflow,
            "h_out_star": float(u[-2]),
            "q_star": q,
            "power_W": power,
            "max_rhs_before_newton": r0,
            "max_rhs_after_newton": r1,
            "enthalpy_profile": "h_i=h_in+q/g*(z_i+Delta_z/2), up to donor weight regularization",
            "relative_flow_difference_from_continuous": g / rows[-1]["g_star"] - 1.0,
        }
    return result


def smoke_verification(ctx, ref):
    """Проверка баланса, сходимости квадратуры и дифференцируемости pressure."""
    g0 = ref["continuous"]["g_star"]
    z, w = ctx.gauss(1024)

    def fn(g):
        return ctx.pressure(g.expand_as(z), ctx.profile(g, z), g, g,
                            ctx.profile(g, 1.0), w)

    g = ctx.tensor(g0).requires_grad_(True)
    value = fn(g)
    derivative = torch.autograd.grad(value, g)[0]
    eps = 1e-5
    fd = (fn(ctx.tensor(g0 + eps)) - fn(ctx.tensor(g0 - eps))) / (2 * eps)
    error = abs(float(derivative / fd) - 1.0)
    out = {
        "pressure_residual_star": float(value.detach()) - ctx.c.dpi_star,
        "pressure_derivative_autograd": float(derivative),
        "pressure_derivative_central_difference": float(fd),
        "derivative_relative_difference": error,
        "quadrature_relative_flow_change": ref.get("quadrature_relative_flow_change"),
    }
    assert abs(out["pressure_residual_star"]) < 1e-7, out
    assert error < 1e-4, out
    if out["quadrature_relative_flow_change"] is not None:
        assert out["quadrature_relative_flow_change"] < 1e-8, out
    out["passed"] = True
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-donor", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "reference.json")
    args = parser.parse_args()
    ctx = build_context()
    ref = numerical_reference(ctx, include_donor=args.include_donor)
    ref["smoke_verification"] = smoke_verification(ctx, ref)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ref, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "reference": ref["continuous"],
                      "smoke": ref["smoke_verification"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
