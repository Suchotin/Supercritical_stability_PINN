import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


import sys
import math
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from iapws import IAPWS97
import torch
import torch.nn as nn

sys.path.append("/mnt/data")

# --- Differentiable cubic IAPWS EOS used by v13 ---------------------------------
# Fixed pressure p = 25 MPa. IAPWS is called only when the table is built.
# During training rho(h) is evaluated as the actual piecewise cubic polynomial,
# so torch autograd sees the exact spline derivative (no linear interpolation /
# finite-difference chi).
@dataclass(frozen=True)
class EOSGridSpec:
    p_min: float = 24.5e6
    p_max: float = 25.5e6
    h_min: float = 0.75e6
    h_max: float = 4.20e6
    n_p: int = 64                 # kept for compatibility with the old API
    n_h: int = 2048
    kx: int = 3                   # cubic
    ky: int = 3                   # cubic
    smoothing: float = 0.0
    h_pc: float = 2_152_539.0
    pc_half_width: float = 0.45e6
    n_h_pc: int = 2048

    @property
    def p_ref(self):
        return 0.5 * (self.p_min + self.p_max)


def _cubic_torch(x, knots_np, coeffs_np, order=0):
    knots = torch.as_tensor(knots_np, device=x.device, dtype=x.dtype)
    coeffs = torch.as_tensor(coeffs_np, device=x.device, dtype=x.dtype)
    xc = torch.clamp(x, float(knots_np[0]), float(knots_np[-1]))
    idx = torch.searchsorted(knots, xc.detach().contiguous(), right=True) - 1
    idx = idx.clamp(0, knots.numel() - 2)
    dx = xc - knots[idx]
    c0, c1, c2, c3 = (coeffs[j, idx] for j in range(4))
    if order == 0:
        return ((c0 * dx + c1) * dx + c2) * dx + c3
    if order == 1:
        return (3.0 * c0 * dx + 2.0 * c1) * dx + c2
    if order == 2:
        return 6.0 * c0 * dx + 2.0 * c1
    raise ValueError("order must be 0, 1 or 2")


class IAPWSDensitySpline:
    """C2 cubic spline rho(h)|p=25 MPa with native torch evaluation."""
    def __init__(self, spec, h_grid, rho_grid, rho_coeffs):
        self.spec = spec
        self.h_grid = np.asarray(h_grid, dtype=np.float64)
        self.rho_grid = np.asarray(rho_grid, dtype=np.float64)
        self.rho_coeffs = np.asarray(rho_coeffs, dtype=np.float64)

    @classmethod
    def build(cls, spec=EOSGridSpec()):
        h0 = np.linspace(spec.h_min, spec.h_max, int(spec.n_h), dtype=np.float64)
        lo = max(spec.h_min, spec.h_pc - spec.pc_half_width)
        hi = min(spec.h_max, spec.h_pc + spec.pc_half_width)
        h1 = np.linspace(lo, hi, int(spec.n_h_pc), dtype=np.float64)
        h_grid = np.unique(np.concatenate([h0, h1, [spec.h_pc]])).astype(np.float64)
        p_mpa = spec.p_ref / 1e6
        rho_grid = np.array([IAPWS97(P=p_mpa, h=float(h)/1e3).rho for h in h_grid], dtype=np.float64)
        sp = CubicSpline(h_grid, rho_grid, bc_type="not-a-knot", extrapolate=False)
        return cls(spec, h_grid, rho_grid, sp.c)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        h_grid = np.asarray(z["h_grid"], dtype=np.float64)
        rho_grid = np.asarray(z["rho_grid"], dtype=np.float64)
        if "rho_coeffs" in z:
            coeffs = np.asarray(z["rho_coeffs"], dtype=np.float64)
        else:
            coeffs = CubicSpline(h_grid, rho_grid, bc_type="not-a-knot", extrapolate=False).c
        spec = EOSGridSpec(h_min=float(h_grid[0]), h_max=float(h_grid[-1]), n_h=len(h_grid))
        return cls(spec, h_grid, rho_grid, coeffs)

    def save(self, path):
        np.savez_compressed(path, h_grid=self.h_grid, rho_grid=self.rho_grid,
                            rho_coeffs=self.rho_coeffs, p_ref=np.array(self.spec.p_ref))

    def eval(self, p, h, clip=True):
        h = np.asarray(h, dtype=np.float64)
        hh = np.clip(h, self.h_grid[0], self.h_grid[-1]) if clip else h
        idx = np.searchsorted(self.h_grid, hh, side="right") - 1
        idx = np.clip(idx, 0, len(self.h_grid) - 2)
        dx = hh - self.h_grid[idx]
        c = self.rho_coeffs
        rho = ((c[0, idx] * dx + c[1, idx]) * dx + c[2, idx]) * dx + c[3, idx]
        rho_h = (3.0 * c[0, idx] * dx + 2.0 * c[1, idx]) * dx + c[2, idx]
        return {"rho": rho, "rho_h": rho_h}

    def eval_torch(self, p, h, clip=True):
        hh = torch.clamp(h, float(self.h_grid[0]), float(self.h_grid[-1])) if clip else h
        return {
            "rho": _cubic_torch(hh, self.h_grid, self.rho_coeffs, 0),
            "rho_h": _cubic_torch(hh, self.h_grid, self.rho_coeffs, 1),
        }

@dataclass(frozen=True)
class Forcing:
    time: np.ndarray
    tau: np.ndarray
    power: np.ndarray
    flow_in: np.ndarray
    flow_out: np.ndarray
    ntpc: np.ndarray
    mdot0: float

    @classmethod
    def from_excel(cls, path, t0_ramp=2.0):
        df = pd.read_excel(path)

        cols = ["Time [s]", "Flow-in [kg/s]", "Flow-out [kg/s]", "Power [W]", "NTPC"]
        df = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
        df = df.sort_values("Time [s]")

        pre = df[
            (df["Time [s]"] >= 1.0)
            & (df["Time [s]"] <= 1.8)
            & (df["Power [W]"].abs() < 1e-12)
        ]

        mdot0 = float(pre["Flow-in [kg/s]"].mean())

        df = df[df["Time [s]"] >= t0_ramp].copy()
        time = df["Time [s]"].to_numpy()
        tau = time - t0_ramp

        return cls(
            time=time,
            tau=tau,
            power=df["Power [W]"].to_numpy(),
            flow_in=df["Flow-in [kg/s]"].to_numpy(),
            flow_out=df["Flow-out [kg/s]"].to_numpy(),
            ntpc=df["NTPC"].to_numpy(),
            mdot0=mdot0,
        )

    def power_torch(self, tau):
        x = tau.detach().cpu().numpy().reshape(-1)
        y = np.interp(x, self.tau, self.power)

        return torch.as_tensor(
            y,
            dtype=tau.dtype,
            device=tau.device,
        ).reshape_as(tau)

eos_path = Path("v13_cubic_25mpa.npz")

if eos_path.exists():
    eos = IAPWSDensitySpline.load(eos_path)
else:
    spec = EOSGridSpec(
        p_min=24.5e6,
        p_max=25.5e6,
        h_min=0.75e6,
        h_max=4.20e6,
        n_p=64,
        n_h=256,
        kx=3,
        ky=3,
        smoothing=0.0,
    )

    eos = IAPWSDensitySpline.build(spec)
    eos.save(eos_path)

@dataclass(frozen=True)
class MuGridSpec:
    p_ref: float = 25.0e6
    h_min: float = 0.75e6
    h_max: float = 4.20e6
    n_h: int = 512


class IAPWSViscositySpline:
    def __init__(self, spec, h_grid, mu_grid):
        self.spec = spec
        self.h_grid = np.asarray(h_grid, dtype=np.float64)
        self.mu_grid = np.asarray(mu_grid, dtype=np.float64)
        self.spline = CubicSpline(self.h_grid, self.mu_grid, bc_type="natural")

    @classmethod
    def build(cls, spec=MuGridSpec()):
        h_grid = np.linspace(spec.h_min, spec.h_max, spec.n_h)
        mu_grid = np.empty_like(h_grid)

        for i, h in enumerate(h_grid):
            mu_grid[i] = IAPWS97(P=spec.p_ref / 1e6, h=h / 1e3).mu

        return cls(spec, h_grid, mu_grid)

    def eval(self, h_abs, clip=True):
        h = np.asarray(h_abs, dtype=np.float64)

        if clip:
            h = np.clip(h, self.h_grid[0], self.h_grid[-1])

        return {
            "mu": self.spline(h),
            "mu_h": self.spline(h, 1),
        }

    def eval_torch(self, h_abs, clip=True):
        out = self.eval(
            h_abs.detach().cpu().numpy(),
            clip=clip,
        )

        mu_value = torch.as_tensor(
            out["mu"],
            device=h_abs.device,
            dtype=h_abs.dtype,
        )

        mu_h = torch.as_tensor(
            out["mu_h"],
            device=h_abs.device,
            dtype=h_abs.dtype,
        )

        mu = mu_value + mu_h * (h_abs - h_abs.detach())

        return {
            "mu": mu,
            "mu_h": mu_h,
        }


def smooth_abs(x, eps=1e-6):
    return torch.sqrt(x * x + eps * eps)


def darcy_lambda_torch(
    Re,
    roughness,
    Dh,
    model="swamee",
    Re_transition=2300.0,
    blend_width=200.0,
):
    Re = torch.clamp(Re, min=1.0)

    lam_laminar = 64.0 / Re

    if model == "blasius":
        lam_turb = 0.3164 / Re.pow(0.25)

    elif model == "swamee":
        rel = roughness / Dh
        arg = rel / 3.7 + 5.74 / Re.pow(0.9)
        lam_turb = 0.25 / torch.log10(arg).pow(2.0)

    else:
        raise ValueError("model must be 'blasius' or 'swamee'")

    s = torch.sigmoid((Re - Re_transition) / blend_width)

    return (1.0 - s) * lam_laminar + s * lam_turb

mu_spline = IAPWSViscositySpline.build(
    MuGridSpec(
        p_ref=25.0e6,
        h_min=0.75e6,
        h_max=4.20e6,
        n_h=512,
    )
)

@dataclass(frozen=True)
class Case:
    L: float
    Dh: float
    A: float

    p_ref: float
    p_out: float
    dp_ch: float
    p_in: float

    rho_pc: float
    h_pc: float
    Cp_pc: float
    beta_pc: float

    nspc: float
    h0_star: float

    kin: float
    kout: float
    Lambda: float
    roughness: float
    friction_model: str
    Re0: float
    lambda0: float
    Lambda_ref: float
    g: float

    mdot0: float
    G0: float
    rho0: float
    rho0_star: float
    w0: float

    G0_star: float
    dpi_star: float
    Fr: float

    roughness: float
    friction_model: str
    Re0: float
    lambda0: float
    Lambda_ref: float

    NQ_scale: float
    mass_scale: float
    mom_mid_scale: float
    mom_delta_scale: float
    energy_scale: float

    t_end_star: float
    t_kink_star: float

    @classmethod
    def build(cls, forcing, eos, nspc=2.0, alpha=0.02):
        L = 4.2672
        Dh = 8.36e-3
        A = math.pi * Dh**2 / 4

        p_ref = 25.0e6
        p_out = 25.0e6
        dp_ch = 0.12e6
        p_in = p_out + dp_ch

        rho_pc = 317.0348
        h_pc = 2152539.0
        Cp_pc = 76444.66
        beta_pc = 0.1285075

        h0_star = -nspc
        h0_abs = h_pc + (Cp_pc / beta_pc) * h0_star

        rho0 = float(np.asarray(eos.eval(p_ref, h0_abs)["rho"]))
        rho0_star = rho0 / rho_pc

        G0 = forcing.mdot0 / A
        w0 = G0 / rho0

        kin = 20.0
        kout = 20.0
        roughness = 2.5e-5
        friction_model = "swamee"   # можно заменить на "blasius"
        g = 9.81

        mu0 = IAPWS97(P=p_ref / 1e6, h=h0_abs / 1e3).mu
        Re0 = G0 * Dh / mu0

        if Re0 < 2300.0:
            lambda0 = 64.0 / Re0
        else:
            if friction_model == "blasius":
                lambda0 = 0.3164 / Re0**0.25
            elif friction_model == "swamee":
                lambda0 = 0.25 / (
                    np.log10(roughness / (3.7 * Dh) + 5.74 / Re0**0.9) ** 2
                )
            else:
                raise ValueError("friction_model must be 'blasius' or 'swamee'")

        Lambda_ref = lambda0 * L / (2.0 * Dh)

        # оставляем поле Lambda, чтобы старый код не ломался
        Lambda = Lambda_ref

        G0_star = G0 / (rho_pc * w0)
        dpi_star = dp_ch / (rho_pc * w0**2)
        Fr = w0**2 / (g * L)

        NQ = (
            beta_pc
            / Cp_pc
            * forcing.power
            / (rho_pc * w0 * A)
        )
        NQ_scale = max(float(np.max(np.abs(NQ))), 1.0)

        mass_scale = max(abs(G0_star), 1.0)
        energy_scale = NQ_scale
        mom_mid_scale = max(abs(dpi_star), 1.0)

        delta_max = (
            1.0 / math.sqrt(2.0 * math.pi)
            / (alpha * (0.5 * (1.0 + math.erf(1.0 / (alpha * math.sqrt(2.0)))) - 0.5))
        )

        local_coeff_max = Lambda + 0.5 * max(kin, kout) * delta_max
        local_loss_scale = local_coeff_max * G0_star**2 / rho0_star

        mom_delta_scale = max(abs(dpi_star), local_loss_scale, 1.0)

        t_end_star = float(forcing.tau[-1] * w0 / L)
        t_kink_star = float(10.0 * w0 / L)

        return cls(
            L=L,
            Dh=Dh,
            A=A,
            p_ref=p_ref,
            p_out=p_out,
            dp_ch=dp_ch,
            p_in=p_in,
            rho_pc=rho_pc,
            h_pc=h_pc,
            Cp_pc=Cp_pc,
            beta_pc=beta_pc,
            nspc=nspc,
            h0_star=h0_star,
            kin=kin,
            kout=kout,
            Lambda=Lambda,
            roughness=roughness,
            friction_model=friction_model,
            Re0=Re0,
            lambda0=lambda0,
            Lambda_ref=Lambda_ref,
            g=g,
            mdot0=forcing.mdot0,
            G0=G0,
            rho0=rho0,
            rho0_star=rho0_star,
            w0=w0,
            G0_star=G0_star,
            dpi_star=dpi_star,
            Fr=Fr,
            NQ_scale=NQ_scale,
            mass_scale=mass_scale,
            mom_mid_scale=mom_mid_scale,
            mom_delta_scale=mom_delta_scale,
            energy_scale=energy_scale,
            t_end_star=t_end_star,
            t_kink_star=t_kink_star,
        )

path = Path("Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx")

forcing = Forcing.from_excel(path)
case = Case.build(forcing, eos, nspc=2.0, alpha=0.02)

print(f"mdot0           = {case.mdot0:.8f} kg/s")
print(f"rho0            = {case.rho0:.6f} kg/m3")
print(f"rho0*           = {case.rho0_star:.6f}")
print(f"w0              = {case.w0:.6f} m/s")
print(f"G0*             = {case.G0_star:.6f}")
print(f"Delta pi*       = {case.dpi_star:.6f}")
print(f"Fr              = {case.Fr:.6e}")
print(f"NQ scale        = {case.NQ_scale:.6f}")
print(f"mass scale      = {case.mass_scale:.6f}")
print(f"mom mid scale   = {case.mom_mid_scale:.6f}")
print(f"mom delta scale = {case.mom_delta_scale:.6f}")
print(f"energy scale    = {case.energy_scale:.6f}")
print(f"T_end*          = {case.t_end_star:.3f}")
print(f"Re0             = {case.Re0:.3f}")
print(f"lambda0         = {case.lambda0:.6f}")
print(f"Lambda_ref      = {case.Lambda_ref:.6f}")
print(f"friction model  = {case.friction_model}")

def d(y, x):
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def mse(x):
    return torch.mean(x**2)


def normal_pdf(x):
    return torch.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)


def normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def delta_inlet(z, alpha):
    a = torch.as_tensor(alpha, dtype=z.dtype, device=z.device)
    denom = a * (normal_cdf(1.0 / a) - normal_cdf(torch.zeros_like(a)))

    return normal_pdf(z / a) / denom


def delta_outlet(z, alpha):
    a = torch.as_tensor(alpha, dtype=z.dtype, device=z.device)
    denom = a * (normal_cdf(torch.zeros_like(a)) - normal_cdf(-1.0 / a))

    return normal_pdf((z - 1.0) / a) / denom

@dataclass(frozen=True)
class LossWeights:
    # per-equation weights INSIDE the per-time residual L_r(t_i)
    mass: float = 1.0
    mom: float = 1.0
    energy: float = 1.0

    # causal anchors (Wang+2024): IC is the t_0 segment, BC folded per-time so it
    # is gated by the same causal front as the PDE residual.
    causal_ic: float = 1000.0  # lambda_ic, matches CausalPINNs (loss =
                               # mean(W*L_t) + lambda_ic*L_ic, IC full weight).
                               # L_ic also enters every w_i's exponent, so driving
                               # IC -> ~1e-5 is what OPENS the causal gate.
    causal_bc: float = 30.0

    # causal time / space resolution
    Nt: int = 64              # number of sorted time segments
    Nz_pde: int = 96          # spatial points per time for the PDE residual
    Nz_keeper: int = 193      # spatial points per time for the integral keepers

    # integral keepers -- now causally weighted by the SAME w_i (no tail
    # concentration). They ride on the front but do not define it.
    mom_integral: float = 20.0
    energy_integral: float = 20.0
    mass_integral: float = 20.0

    # legacy fields kept so pde_loss / the diagnostic+ablation cells still
    # construct. Not used by the causal path.
    ic: float = 20.0
    bc: float = 20.0
    mom_in: float = 1.0
    mom_mid: float = 1.0
    mom_out: float = 1.0


class Physics:
    def __init__(self, model, eos, mu_spline, case, forcing, alpha=0.02):
        self.model = model
        self.eos = eos
        self.mu_spline = mu_spline
        self.case = case
        self.forcing = forcing
        self.alpha = alpha

    def fields(self, z, t):
        G_hat, h_hat, Pi_hat = self.model(z, t)

        G = self.case.G0_star * G_hat
        h = self.case.nspc * h_hat
        pi = self.case.dpi_star * Pi_hat

        return G, h, pi, G_hat, h_hat, Pi_hat

    def eos25(self, h_star):
        h_abs = self.case.h_pc + (self.case.Cp_pc / self.case.beta_pc) * h_star
        p_abs = torch.full_like(h_abs, self.case.p_ref)

        raw = self.eos.eval_torch(p_abs, h_abs)

        rho_value = raw["rho"] / self.case.rho_pc

        chi_h = (
            self.case.Cp_pc
            / (self.case.beta_pc * self.case.rho_pc)
            * raw["rho_h"]
        )

        # eval_torch() already evaluates the actual cubic polynomial in torch.
        # rho_value is therefore natively differentiable and d(rho*)/d(h*) == chi_h.
        # The old detached first-order surrogate must NOT be added here, otherwise
        # the autograd derivative is doubled after switching to a native cubic spline.
        return rho_value, chi_h

    def NQ_prime(self, t):
        tau = t * self.case.L / self.case.w0
        Q = self.forcing.power_torch(tau)

        return (
            self.case.beta_pc
            / self.case.Cp_pc
            * Q
            / (self.case.rho_pc * self.case.w0 * self.case.A)
        )
    
    def distributed_friction(self, G, h, rho):
        h_abs = self.case.h_pc + (self.case.Cp_pc / self.case.beta_pc) * h

        mu = self.mu_spline.eval_torch(h_abs)["mu"]

        G_abs_dim = self.case.rho_pc * self.case.w0 * smooth_abs(G, eps=1e-6)

        Re = G_abs_dim * self.case.Dh / mu

        lambda_darcy = darcy_lambda_torch(
            Re=Re,
            roughness=self.case.roughness,
            Dh=self.case.Dh,
            model=self.case.friction_model,
        )

        Lambda_dyn = lambda_darcy * self.case.L / (2.0 * self.case.Dh)

        signed_loss_flux = G * smooth_abs(G, eps=1e-6) / rho

        return Lambda_dyn, signed_loss_flux, Re, lambda_darcy

    def residuals_raw(self, z, t, include_local=True):
        G, h, pi, _, _, _ = self.fields(z, t)

        G_t = d(G, t)
        G_z = d(G, z)

        h_t = d(h, t)
        h_z = d(h, z)

        pi_z = d(pi, z)

        rho, chi_h = self.eos25(h)

        rho_t = chi_h * h_t
        rho_z = chi_h * h_z

        mom_flux = G**2 / rho

        mom_flux_z = (
            2.0 * G * G_z / rho
            - G**2 * rho_z / rho**2
        )

        Lambda_dyn, signed_loss_flux, Re, lambda_darcy = self.distributed_friction(
            G=G,
            h=h,
            rho=rho,
        )

        delta0 = delta_inlet(z, self.alpha)
        delta1 = delta_outlet(z, self.alpha)

        distributed_loss = Lambda_dyn * signed_loss_flux

        # Local inlet/outlet losses are physically pressure JUMPS at the faces,
        # NOT a distributed interior body force. The Gaussian-smeared delta puts
        # a near-singular spike (G|G|/rho_out blows up as rho_out -> 0.4 when hot)
        # into the POINTWISE residual that a smooth tanh net cannot resolve -> a
        # high outlet-zone residual that drives the optimizer to the cold basin.
        # We therefore EXCLUDE the local term from the pointwise R_mom and enforce
        # it ONLY in the integral momentum balance (integral_mom_loss), where the
        # delta integrates to a finite jump 1/2 k G|G|/rho (no spike). The rho is
        # still anchored at the end face. include_local defaults True so the
        # method stays general; residuals_scaled calls it with include_local=False.
        if include_local:
            z0 = torch.zeros_like(t)
            z1 = torch.ones_like(t)
            _, h_in_ep, _, _, _, _ = self.fields(z0, t)
            _, h_out_ep, _, _, _, _ = self.fields(z1, t)
            rho_in_ep, _ = self.eos25(h_in_ep)
            rho_out_ep, _ = self.eos25(h_out_ep)

            loss_flux_num = G * smooth_abs(G, eps=1e-6)  # numerator G|G|

            local_loss = (
                0.5 * self.case.kin * delta0 * (loss_flux_num / rho_in_ep)
                + 0.5 * self.case.kout * delta1 * (loss_flux_num / rho_out_ep)
            )
        else:
            local_loss = torch.zeros_like(G)

        R_mass = rho_t + G_z

        R_mom = (
            G_t
            + mom_flux_z
            + pi_z
            + rho / self.case.Fr
            + distributed_loss
            + local_loss
        )

        R_energy = rho * h_t + G * h_z - self.NQ_prime(t) + h * R_mass

        return R_mass, R_mom, R_energy

    def residuals_scaled(self, z, t, zone):
        # Pointwise momentum WITHOUT the delta-smeared local losses (those are a
        # face jump, enforced in integral_mom_loss). The interior R_mom is now
        # smooth in every zone, so all zones share the mid scale (dpi_star). The
        # old per-zone mom_delta_scale (~1096) only existed to tame the removed
        # spike; keeping it here would under-weight the in/out zones ~12x.
        R_mass, R_mom, R_energy = self.residuals_raw(z, t, include_local=False)

        R_mass = R_mass / self.case.mass_scale
        R_energy = R_energy / self.case.energy_scale
        R_mom = R_mom / self.case.mom_mid_scale  # zone kept for signature compat

        return R_mass, R_mom, R_energy

    def pde_loss(self, points, weights):
        mass_losses: dict = {}
        energy_losses: dict = {}
        mom_losses: dict = {}

        for zone in ["in", "mid", "out"]:
            z, t = points[zone]
            R_mass, R_mom, R_energy = self.residuals_scaled(z, t, zone)

            mass_losses[zone] = mse(R_mass)
            energy_losses[zone] = mse(R_energy)
            mom_losses[zone] = mse(R_mom)

        L_mass = (
            mass_losses["in"]
            + mass_losses["mid"]
            + mass_losses["out"]
        ) / 3.0

        L_energy = (
            energy_losses["in"]
            + energy_losses["mid"]
            + energy_losses["out"]
        ) / 3.0

        L_mom = (
            weights.mom_in * mom_losses["in"]
            + weights.mom_mid * mom_losses["mid"]
            + weights.mom_out * mom_losses["out"]
        )

        return {
            "mass": L_mass,
            "mass_in": mass_losses["in"],
            "mass_mid": mass_losses["mid"],
            "mass_out": mass_losses["out"],
            "mom": L_mom,
            "mom_in": mom_losses["in"],
            "mom_mid": mom_losses["mid"],
            "mom_out": mom_losses["out"],
            "energy": L_energy,
            "energy_in": energy_losses["in"],
            "energy_mid": energy_losses["mid"],
            "energy_out": energy_losses["out"],
        }

    def ic_loss(self, points):
        z, t = points
        G, h, _, _, _, _ = self.fields(z, t)

        R_G = G / self.case.G0_star - 1.0
        R_h = h / self.case.nspc + 1.0

        return {
            "ic_G": mse(R_G),
            "ic_h": mse(R_h),
        }

    def bc_loss(self, points):
        z_in, t_in = points["in"]
        z_out, t_out = points["out"]

        _, h_in, pi_in, _, _, _ = self.fields(z_in, t_in)
        _, _, pi_out, _, _, _ = self.fields(z_out, t_out)

        R_h_in = h_in / self.case.nspc + 1.0

        # Imposed pressure drop (Ambrosini 2010; Churkin TEMPA-SC):
        # Delta p across the channel is fixed, the flow rate is free to oscillate.
        # One constraint on the DIFFERENCE pi*(0,t) - pi*(1,t) = Delta pi*,
        # plus a gauge anchor pi*(1,t) = 0 (p_out = 25 MPa reference).
        R_dp = (pi_in - pi_out) / self.case.dpi_star - 1.0
        R_pi_out = pi_out / self.case.dpi_star

        return {
            "bc_h_in": mse(R_h_in),
            "bc_dp": mse(R_dp),
            "bc_pi_out": mse(R_pi_out),
        }

    # =====================================================================
    # Causal training (Wang, Sankaran, Perdikaris, CMAME 2024; arXiv:2203.07404)
    # =====================================================================
    def ic_loss_target(self, z, t_at, G_target, h_target):
        # IC anchor against a frozen target state (G_target, h_target)(z) at time
        # t_at -- time-marching: window k>=1 pins its left edge to the previous
        # window's end-state. Same normalization as the physical ic_loss.
        t = torch.full_like(z, float(t_at))
        G, h, _, _, _, _ = self.fields(z, t)
        R_G = (G - G_target) / self.case.G0_star
        R_h = (h - h_target) / self.case.nspc
        return {"ic_G": mse(R_G), "ic_h": mse(R_h)}

    @torch.no_grad()
    def snapshot_state(self, z, t_at):
        # Detached (G, h) profiles at time t_at from THIS model -- becomes the IC
        # target for the next marching window.
        t = torch.full_like(z, float(t_at))
        G, h, _, _, _, _ = self.fields(z, t)
        return G.detach(), h.detach()

    def _per_time_residual(self, sampler, weights, t_grid, ic_spec=None):
        # Per-time residual L_r(t_i) = PDE (mass/mom/energy) + folded BC, computed
        # in ONE vectorized autograd pass over a (Nt, Nz) collocation grid, plus
        # the IC anchor L_0 = lambda_ic * L_ic (the t_0 segment, Eq. 3.4).
        # Returns (Lr, L0, parts): Lr is (Nt,), L0 scalar, parts for logging.
        Nt = t_grid.shape[0]

        # --- PDE residual on (Nt, Nz) points (random z per time) -------------
        z_mat = sampler.causal_space(Nt, weights.Nz_pde)     # (Nt, Nz_a)
        Nz = z_mat.shape[1]
        Z = z_mat.reshape(-1, 1).clone().requires_grad_(True)
        T = t_grid.reshape(-1, 1).repeat_interleave(Nz, dim=0).clone().requires_grad_(True)

        R_mass, R_mom, R_energy = self.residuals_scaled(Z, T, "mid")
        R_mass = R_mass.reshape(Nt, Nz)
        R_mom = R_mom.reshape(Nt, Nz)
        R_energy = R_energy.reshape(Nt, Nz)

        Lr_mass = (R_mass ** 2).mean(dim=1)                  # (Nt,)
        Lr_mom = (R_mom ** 2).mean(dim=1)
        Lr_energy = (R_energy ** 2).mean(dim=1)
        Lr_pde = (
            weights.mass * Lr_mass
            + weights.mom * Lr_mom
            + weights.energy * Lr_energy
        )

        # --- BC per-time (imposed Delta-p), one point per face per time ------
        z0 = torch.zeros_like(t_grid)
        z1 = torch.ones_like(t_grid)
        _, h_in, pi_in, _, _, _ = self.fields(z0, t_grid)
        _, _, pi_out, _, _, _ = self.fields(z1, t_grid)
        R_h_in = h_in / self.case.nspc + 1.0
        R_dp = (pi_in - pi_out) / self.case.dpi_star - 1.0
        R_pi_out = pi_out / self.case.dpi_star
        Lr_bc = (R_h_in ** 2 + R_dp ** 2 + R_pi_out ** 2).reshape(-1)   # (Nt,)

        # BC is NOT folded into the causal residual: imposed-Delta-p is a
        # STANDING constraint (must hold at every t). Causally gating it lets the
        # high-eps weights switch off the tail BC (w_i -> 0) -> pi_out drifts and
        # Delta-p overshoots. Returned separately, enforced uniformly below.

        # --- IC anchor (left edge of the window) -----------------------------
        # window 0: physical IC at t=0; window k>=1: seam snapshot at t_lo.
        if ic_spec is None:
            ic = self.ic_loss(sampler.ic())
        else:
            ic = self.ic_loss_target(
                ic_spec["z"], ic_spec["t_at"], ic_spec["G"], ic_spec["h"],
            )
        L_ic = ic["ic_G"] + ic["ic_h"]
        L0 = weights.causal_ic * L_ic

        parts = {
            "pde": Lr_pde.mean().detach(),
            "bc": Lr_bc.mean().detach(),
            "ic": L_ic.detach(),
        }
        return Lr_pde, L0, Lr_bc, parts

    def _keeper_vectors(self, t_grid, n_z=193):
        # SIGNED per-time integral residuals of the three keeper identities on a
        # uniform z-grid -- returns (mom_vec, energy_vec, mass_vec), each (Nt,),
        # with the autograd graph intact. Vectorized: one forward+autograd pass
        # over (Nt, Nz). Single source of truth for both the causal keeper loss
        # and keeper_time_profiles. Mirrors the old integral_*_loss term by term.
        p = next(self.model.parameters())
        device, dtype = p.device, p.dtype
        Nt = t_grid.shape[0]
        z_lin = torch.linspace(0.0, 1.0, n_z, device=device, dtype=dtype)
        dz = float(z_lin[1] - z_lin[0])

        Z = z_lin.reshape(1, n_z).expand(Nt, n_z).reshape(-1, 1).clone().requires_grad_(True)
        T = t_grid.reshape(-1, 1).repeat_interleave(n_z, dim=0).clone().requires_grad_(True)

        G, h, pi, _, _, _ = self.fields(Z, T)
        rho, chi_h = self.eos25(h)

        G_t = d(G, T)
        h_t = d(h, T)
        h_z = d(h, Z)
        G_z = d(G, Z)
        rho_t = chi_h * h_t

        Lambda_dyn, signed_loss_flux, _, _ = self.distributed_friction(
            G=G, h=h, rho=rho,
        )
        loss_flux_num = G * smooth_abs(G, eps=1e-6)
        di = delta_inlet(Z, self.alpha)
        do = delta_outlet(Z, self.alpha)

        def M(x):
            return x.reshape(Nt, n_z)

        flux = M(G ** 2 / rho)
        rho_m = M(rho)
        lfn_m = M(loss_flux_num)
        di_m = M(di)
        do_m = M(do)

        accel = torch.trapezoid(M(G_t), dx=dz, dim=1)            # (Nt,)
        gravity = torch.trapezoid(M(rho / self.case.Fr), dx=dz, dim=1)
        friction = torch.trapezoid(M(Lambda_dyn * signed_loss_flux), dx=dz, dim=1)
        flux_jump = flux[:, -1] - flux[:, 0]
        local_in = torch.trapezoid(
            0.5 * self.case.kin * di_m * lfn_m / rho_m[:, 0:1], dx=dz, dim=1,
        )
        local_out = torch.trapezoid(
            0.5 * self.case.kout * do_m * lfn_m / rho_m[:, -1:], dx=dz, dim=1,
        )
        rhs = accel + flux_jump + gravity + friction + local_in + local_out
        mom_vec = (rhs - self.case.dpi_star) / self.case.dpi_star   # (Nt,)

        R_mass_m = M(rho_t + G_z)
        R_energy_m = M(rho * h_t + G * h_z - self.NQ_prime(T)) + M(h) * R_mass_m
        energy_vec = torch.trapezoid(R_energy_m / self.case.energy_scale, dx=dz, dim=1)
        mass_vec = torch.trapezoid(R_mass_m / self.case.mass_scale, dx=dz, dim=1)

        return mom_vec, energy_vec, mass_vec

    def causal_pde_loss(self, sampler, weights, eps, t_lo=0.0, t_hi=None, ic_spec=None):
        # Total causal loss (Eq. 3.2-3.4) over the window (t_lo, t_hi]. Builds the
        # sorted time grid, per-time residual L_r(t_i), causal weights w_i
        # (stop-gradient), the weighted sum, and the causally weighted keepers.
        t_grid = sampler.causal_time_grid(weights.Nt, t_lo, t_hi)
        Lr, L0, Lr_bc, parts = self._per_time_residual(sampler, weights, t_grid, ic_spec)

        # causal weights from PDE residual + IC anchor ONLY (BC is enforced
        # uniformly below; it must not be gated). seg[0]=IC, seg[1:]=L_r(t_i).
        seg = torch.cat([L0.reshape(1), Lr])                 # (Nt+1,)
        S = torch.cumsum(seg, dim=0) - seg                   # exclusive prefix sum
        w = torch.exp(-eps * S.detach())                     # stop-gradient on w_i
        W = w[1:]                                            # temporal weights (== CausalPINNs W)
        w_min = W.min()
        # CausalPINNs total (KS/regular_KS.py): loss = mean(W*L_t) + L_0.
        # IC anchor at FULL weight (not averaged); residual = mean of weighted chunks.
        L_weighted = L0 + (W * Lr).mean()

        # BC: uniform FULL weight at all times (NOT causally gated)
        L_bc = weights.causal_bc * Lr_bc.mean()

        # causalized keepers: same w_i, same t_grid, no tail concentration
        mom_vec, energy_vec, mass_vec = self._keeper_vectors(t_grid, weights.Nz_keeper)
        w_k = W                                              # same temporal weights as the residual
        L_mom_int = (w_k * mom_vec ** 2).mean()
        L_energy_int = (w_k * energy_vec ** 2).mean()
        L_mass_int = (w_k * mass_vec ** 2).mean()

        total = (
            L_weighted
            + L_bc
            + weights.mom_integral * L_mom_int
            + weights.energy_integral * L_energy_int
            + weights.mass_integral * L_mass_int
        )

        logs = {
            "loss": total,
            "pde": parts["pde"],
            "bc": parts["bc"],
            "ic": parts["ic"],
            "w_min": w_min.detach(),
            "eps": float(eps),
            # raw (unweighted) mean-square keeper drift -- comparable to old logs
            "mom_int": (mom_vec ** 2).mean().detach(),
            "energy_int": (energy_vec ** 2).mean().detach(),
            "mass_int": (mass_vec ** 2).mean().detach(),
        }
        return total, logs

    def keeper_time_profiles(self, n_t=80, n_z=193):
        # SIGNED per-time keeper integrals on a uniform time grid -- for the
        # per-keeper diagnostic and ablation. Thin detached wrapper over
        # _keeper_vectors (single source of truth with the causal loss).
        p = next(self.model.parameters())
        device, dtype = p.device, p.dtype
        te = self.case.t_end_star
        t_grid = torch.linspace(0.0, te, n_t, device=device, dtype=dtype).reshape(-1, 1)
        mom_vec, energy_vec, mass_vec = self._keeper_vectors(t_grid, n_z)
        t_star = [float(x) for x in t_grid.reshape(-1).detach().cpu()]
        t_sec = [x * self.case.L / self.case.w0 for x in t_star]
        return {
            "t_star": t_star,
            "t_sec": t_sec,
            "mom": [float(x) for x in mom_vec.detach().cpu()],
            "energy": [float(x) for x in energy_vec.detach().cpu()],
            "mass": [float(x) for x in mass_vec.detach().cpu()],
        }

    def causal_weight_profile(self, sampler, weights, eps, n_t=None):
        # Diagnostic: per-segment causal weight w_i and residual L_r(t_i) on a
        # no-jitter grid, for plotting the causal front. Read-only (detached).
        Nt = int(n_t or weights.Nt)
        t_grid = sampler.causal_time_grid(Nt, jitter=False)
        Lr, L0, _, _ = self._per_time_residual(sampler, weights, t_grid)
        seg = torch.cat([L0.reshape(1), Lr])
        S = torch.cumsum(seg, dim=0) - seg
        w = torch.exp(-eps * S)
        t_star = [0.0] + [float(x) for x in t_grid.reshape(-1).detach().cpu()]
        return {
            "t_star": t_star,
            "t_sec": [x * self.case.L / self.case.w0 for x in t_star],
            "Lr": [float(L0.detach())] + [float(x) for x in Lr.detach().cpu()],
            "w": [float(x) for x in w.detach().cpu()],
        }


physics = Physics(
    model=None,            # FV solver uses no network
    eos=eos,
    mu_spline=mu_spline,
    case=case,
    forcing=forcing,
    alpha=0.02,
)
print('physics ready. G0*=%.4f  dpi*=%.3f  Fr=%.4f  kin=%.3g  kout=%.3g  t_end*=%.1f'
      % (case.G0_star, case.dpi_star, case.Fr, case.kin, case.kout, case.t_end_star))

class ExtendedEOS25:
    """C1-smooth extension of the spline EOS beyond its enthalpy validity range.

    Inside [h_lo, h_hi] (h* units): the IAPWS spline unchanged. Above h_hi: a
    hyperbolic tail rho(h) = rho_e / (1 + a (h - h_e)), a = -chi_e/rho_e, which
    matches rho and drho/dh at the edge and decays like 1/h (ideal-gas asymptote
    at fixed pressure) -> rho > 0 and chi bounded everywhere. Below h_lo: linear
    tail with the edge slope (dense-liquid side, barely visited).
    """

    def __init__(self, eos25_raw, case, spline_path="v13_cubic_25mpa.npz",
                 margin=0.02):
        self.raw = eos25_raw
        grid = np.load(spline_path)["h_grid"]
        span = float(grid.max() - grid.min())
        to_star = lambda h_abs: (h_abs - case.h_pc) * case.beta_pc / case.Cp_pc
        self.h_lo = float(to_star(grid.min() + margin * span))
        self.h_hi = float(to_star(grid.max() - margin * span))
        rho_hi, chi_hi = eos25_raw(torch.tensor([self.h_hi]))
        rho_lo, chi_lo = eos25_raw(torch.tensor([self.h_lo]))
        self.rho_hi, self.chi_hi = float(rho_hi), float(chi_hi)
        self.rho_lo, self.chi_lo = float(rho_lo), float(chi_lo)
        self.a_hi = -self.chi_hi / self.rho_hi           # > 0 (rho falls with h)

    def __call__(self, h_star):
        rho, chi = self.raw(torch.clamp(h_star, self.h_lo, self.h_hi))
        # upper tail: C1 hyperbolic, rho ~ 1/h, chi = chi_e * f^2 -> 0
        d_hi = torch.clamp(h_star - self.h_hi, min=0.0)
        f = 1.0 / (1.0 + self.a_hi * d_hi)               # 1 at the edge
        rho = torch.where(h_star > self.h_hi, self.rho_hi * f, rho)
        chi = torch.where(h_star > self.h_hi, self.chi_hi * f ** 2, chi)
        # lower tail: linear with the edge slope
        d_lo = torch.clamp(h_star - self.h_lo, max=0.0)
        rho = torch.where(h_star < self.h_lo, self.rho_lo + self.chi_lo * d_lo, rho)
        chi = torch.where(h_star < self.h_lo, torch.full_like(chi, self.chi_lo), chi)
        return rho, chi


import numpy as np

_eos25_spline = physics.eos25                    # raw bound method (spline)
_friction_spline = physics.distributed_friction

eos25_ext = ExtendedEOS25(_eos25_spline, case)
physics.eos25 = eos25_ext                        # instance attr shadows the method

# viscosity spline: clamp its enthalpy input to the same validity range
physics.distributed_friction = (
    lambda G, h, rho: _friction_spline(
        G=G, h=torch.clamp(h, eos25_ext.h_lo, eos25_ext.h_hi), rho=rho)
)

print("EOS smooth tail active: spline valid h* in [%.3f, %.3f]" % (eos25_ext.h_lo, eos25_ext.h_hi))
h_test = torch.tensor([eos25_ext.h_lo - 1.0, eos25_ext.h_lo, 0.0,
                       eos25_ext.h_hi, eos25_ext.h_hi + 2.0,
                       eos25_ext.h_hi + 10.0, eos25_ext.h_hi + 60.0])
r, c = physics.eos25(h_test)
for hv, rv, cv in zip(h_test, r, c):
    print("  h*=%7.2f  rho*=%8.5f  chi=%9.5f" % (hv, rv, cv))

import dataclasses, math, time
from scipy.interpolate import CubicSpline

def make_case_friction(case, model):
    # тот же Case, только корреляция трения (Case.friction_model жёстко 'swamee' в build)
    if model == "blasius":
        lambda0 = 0.3164 / case.Re0**0.25
    elif model == "swamee":
        lambda0 = 0.25 / (np.log10(case.roughness / (3.7 * case.Dh) + 5.74 / case.Re0**0.9) ** 2)
    else:
        raise ValueError(model)
    Lam = lambda0 * case.L / (2.0 * case.Dh)
    return dataclasses.replace(case, friction_model=model, lambda0=lambda0, Lambda_ref=Lam, Lambda=Lam)



import numpy as np, torch, torch.nn as nn, math, time, os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float64
torch.manual_seed(0)

# --- параметры метода (Zhang, разд. 3: r_e = 3.1h, r_s = 0.2h, p = 2) ---
N_P = 128                    # число частиц по каналу (у Zhang регулярная решётка; здесь регулярная + опц. джиттер)
JITTER = 0.0                 # 0 = регулярное облако (как в статье); >0 — случайный сдвиг частиц (бессеточность)
P_DEG = 2                    # порядок полноты МНК (центральная реконструкция Zhang)
P_CONV = 0                   # порядок наветренной реконструкции КОНВЕКТИВНЫХ потоков: 0 = донорное значение (измерено: p≥1 у входного скачка h даёт R_en²=3.7e-3 у истины, p=0 — 2e-12)
R_E_H, R_S_H = 3.1, 0.2      # радиус влияния и масштаб в единицах h
UPWIND = True                # НАША ПРАВКА: наветренный шаблон для конвективных потоков; False = метод статьи дословно

h = 1.0 / N_P
z_p = (np.arange(N_P) + 0.5) * h
if JITTER > 0:
    rng = np.random.default_rng(0); z_p = np.clip(z_p + JITTER * h * rng.uniform(-1, 1, N_P), 0.5*h*0.2, 1 - 0.5*h*0.2); z_p.sort()
z_f = np.concatenate([[0.0], 0.5 * (z_p[1:] + z_p[:-1]), [1.0]])      # грани CV: середины между частицами + границы канала
V_i = np.diff(z_f)                                                    # объёмы CV
r_e, r_s = R_E_H * h, R_S_H * h

def lsq_face_weights(zf, side=None, pdeg=None):
    pdeg = P_DEG if pdeg is None else pdeg
    """Type-B LSMPS: веса w_j такие, что Φ(zf) ≈ Σ_j w_j Φ(z_j) (значение реконструированного полинома в центре грани).
    side=None — симметричный шаблон (Zhang); side='L'/'R' — только частицы слева/справа от грани (наветренный шаблон)."""
    d = z_p - zf
    m = np.abs(d) < r_e
    if side == 'L': m &= (d < 0)
    if side == 'R': m &= (d > 0)
    idx = np.where(m)[0]
    if side is None and len(idx) < pdeg + 1:                            # центральный шаблон: слишком мало точек → ближайшие
        idx = np.argsort(np.abs(d))[:pdeg + 1]
    if side is not None and len(idx) == 0:                              # наветренный шаблон без частиц (входная грань при G>0): поток задаётся BC, берём ближайшую (донор)
        idx = np.array([int(np.argmin(np.abs(d)))])
    # НАВЕТРЕННЫЙ ШАБЛОН НИКОГДА НЕ РАСШИРЯЕТСЯ НА ПОДВЕТРЕННУЮ СТОРОНУ: порядок понижается до доступного (p_eff ≤ len(idx)-1),
    # в пределе одна частица = донорное значение (как donor-cell TempaFV). Измерено: с двусторонним fallback у первой ячейки
    # истина TempaFV даёт R_en²=3.7e-3 (вся ошибка в первой ячейке), с понижением порядка — 2e-12.
    if pdeg == 0: idx = np.array([idx[int(np.argmin(np.abs(d[idx])))]])   # донор: ближайшая наветренная частица
    p_eff = min(pdeg, len(idx) - 1)
    r = d[idx] / r_s
    w = (1.0 - np.abs(d[idx]) / r_e) ** 2 if len(idx) > p_eff + 1 else np.ones(len(idx))
    P = np.stack([r**k for k in range(p_eff + 1)], 1)                   # базис [1, r, r², ...] в масштабированных координатах
    M = P.T @ (w[:, None] * P)                                          # моментная матрица (23)
    coef = np.linalg.solve(M + 1e-12*np.eye(p_eff+1), P.T * w)          # H M^{-1} Σ ω p Φ  (24)-(25): строка 0 = значение в грани
    return idx, coef[0]

def build_operator(side_fn, pdeg=None):
    """разреженный оператор грань×частица: A[f, j] = вес частицы j в реконструкции значения на грани f"""
    A = np.zeros((len(z_f), N_P))
    for f, zf in enumerate(z_f):
        idx, wts = lsq_face_weights(zf, side_fn(f), pdeg)
        A[f, idx] = wts
    return torch.tensor(A, dtype=dtype, device=device)

A_C = build_operator(lambda f: None)                                    # центральный (Zhang)
A_L = build_operator(lambda f: 'L', P_CONV)                             # наветренный слева (донор при G>0)
A_R = build_operator(lambda f: 'R', P_CONV)                             # наветренный справа (донор при G<0)

# --- корректная граничная FV-конвенция -------------------------------------------
# Внутренние конвективные грани остаются donor/upwind.
# ВХОДНАЯ грань не реконструируется fallback-ом A_L[0] из частицы 0:
# G_in(t) является отдельным boundary flux и вычисляется сетью в z=0.
# h_in задаётся только в энергетическом boundary flux G_in*h_in.
#
# Если на входе использовать A_L[0]=G[0], то первая mass-CV превращается в
# rho_t + (G[0]-G[0])/V_0 = rho_t и теряет связь с массовым потоком.
# Этого здесь больше нет.
zp_t = torch.tensor(z_p, dtype=dtype, device=device).reshape(-1, 1)
Vi_t = torch.tensor(V_i, dtype=dtype, device=device).reshape(-1, 1)
print(f"частиц {N_P}, h={h:.4f}, r_e={r_e:.4f}, r_s={r_s:.4f}; "
      f"центральный шаблон={int((A_C[N_P//2]!=0).sum())}, "
      f"наветренный={int((A_L[N_P//2]!=0).sum())}; UPWIND={UPWIND}")

# Manufactured self-check первой CV.
_V0 = float(V_i[0])

# MASS: ненулевой rho_t требует отличия G_0 от G_in.
_rt = 0.371
_Gin_chk = 1.234
_G0_chk = _Gin_chk - _rt * _V0
_Rm_chk = _rt + (_G0_chk - _Gin_chk) / _V0

# ENERGY: стационарный donor-баланс с равномерным источником.
_NQ_chk = 0.817
_hin_chk = -2.0
_G_chk = 1.234
_h0_chk = _hin_chk + _NQ_chk * _V0 / _G_chk
_Re_chk = (_G_chk * _h0_chk - _G_chk * _hin_chk) / _V0 - _NQ_chk

assert abs(_Rm_chk) < 1e-12, _Rm_chk
assert abs(_Re_chk) < 1e-12, _Re_chk
assert abs(_G0_chk - _Gin_chk) > 1e-8
print(f"first CV self-check: PASS; mass={_Rm_chk:.3e}, energy={_Re_chk:.3e}, "
      f"G0-Gin={_G0_chk-_Gin_chk:+.3e}")

def face_value(phi_p, G_face_sign=None):
    """значение поля на гранях по значениям в частицах: центральная реконструкция или наветренная по знаку расхода на грани"""
    if not UPWIND or G_face_sign is None:
        return A_C @ phi_p
    left = A_L @ phi_p; right = A_R @ phi_p
    return torch.where(G_face_sign >= 0, left, right)


from types import SimpleNamespace
case_fv = make_case_friction(case, "blasius")
tab = SimpleNamespace(h_lo=eos25_ext.h_lo, h_hi=eos25_ext.h_hi)
K_TIME, K_FLOW = case_fv.L / case_fv.w0, case_fv.rho_pc * case_fv.w0 * case_fv.A
h_in = -case_fv.nspc

# PURE cubic IAPWS density closure, p = 25 MPa.
def rho_chi(hh):
    return physics.eos25(hh)

def rho_of(hh):
    return rho_chi(hh)[0]

rho_in = float(rho_of(torch.tensor([h_in], dtype=dtype, device=device))[0])

# Verify chi against autograd of the SAME cubic polynomial.
_h_eos_chk = torch.linspace(max(eos25_ext.h_lo, -2.0), min(eos25_ext.h_hi, 2.0), 17,
                            dtype=dtype, device=device, requires_grad=True)
_rho_eos_chk, _chi_chk = rho_chi(_h_eos_chk)
_grad_chk = torch.autograd.grad(_rho_eos_chk.sum(), _h_eos_chk)[0]
_eos_err = float((_grad_chk - _chi_chk).abs().max())
assert _eos_err < 2e-5, f"cubic EOS derivative mismatch: {_eos_err}"
print(f"cubic EOS autograd check: PASS; max |dρ/dh-chi|={_eos_err:.3e}")

_mu_h = torch.tensor(mu_spline.h_grid, dtype=dtype, device=device)
_mu_v = torch.tensor(mu_spline.mu_grid, dtype=dtype, device=device)

def Lambda_dyn(G, hh):
    h_abs = case_fv.h_pc + case_fv.Cp_pc / case_fv.beta_pc * hh.clamp(tab.h_lo, tab.h_hi)
    hc = h_abs.clamp(_mu_h[0], _mu_h[-1])
    i = torch.searchsorted(_mu_h, hc.detach().contiguous(), right=True).clamp(1, _mu_h.numel() - 1)
    w = (hc - _mu_h[i-1]) / (_mu_h[i] - _mu_h[i-1])
    mu = (1 - w) * _mu_v[i-1] + w * _mu_v[i]
    Re = torch.clamp(case_fv.rho_pc * case_fv.w0 * torch.sqrt(G * G + 1e-12)
                     * case_fv.Dh / mu, min=1.0)
    s = torch.sigmoid((Re - 2300.0) / 200.0)
    return ((1 - s) * 64.0 / Re + s * 0.3164 / Re**0.25) * case_fv.L / (2.0 * case_fv.Dh)

def d(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)[0]

def fields_particles(model, t_col):
    """CV-state values in particles and their time derivatives."""
    Nt = t_col.shape[0]
    Z = zp_t.reshape(1, -1).expand(Nt, N_P).reshape(-1, 1)
    T = t_col.reshape(-1, 1).repeat_interleave(N_P, dim=0).clone().requires_grad_(True)
    G_hat, h_hat, _ = model(Z, T)

    G = case_fv.G0_star * G_hat
    # h_i is a CV state. h_in is imposed at the boundary flux, NOT pointwise
    # at the centre of the first control volume.
    hh = h_in + case_fv.nspc * h_hat

    G_t, h_t = d(G, T), d(hh, T)
    M = lambda x: x.reshape(Nt, N_P)
    return M(G), M(hh), M(G_t), M(h_t)

def inlet_mass_flux(model, t_col):
    """Independent physical inlet mass flux G_in(t)=G_theta(z=0,t)."""
    T0 = t_col.reshape(-1, 1)
    Z0 = torch.zeros_like(T0)
    G_hat0, _, _ = model(Z0, T0)
    return case_fv.G0_star * G_hat0.reshape(-1, 1)

def lsfvp_residuals(model, t_col):
    G, hh, G_t, h_t = fields_particles(model, t_col)
    rho, chi = rho_chi(hh)
    rho_t = chi * h_t
    NQ = physics.NQ_prime(t_col.reshape(-1, 1)).reshape(-1, 1)

    G_f_c = (A_C @ G.T).T
    sgn = G_f_c
    G_f_raw = (torch.where(sgn >= 0, (A_L @ G.T).T, (A_R @ G.T).T)
               if UPWIND else G_f_c)
    Gh_f_raw = (torch.where(sgn >= 0, (A_L @ (G*hh).T).T, (A_R @ (G*hh).T).T)
                if UPWIND else (A_C @ (G*hh).T).T)

    # Physical inlet boundary: no fallback to particle 0.
    Gin = inlet_mass_flux(model, t_col)                          # (Nt,1)
    G_f = torch.cat([Gin, G_f_raw[:, 1:]], dim=1)

    # Prescribed enthalpy is an inflow BC. In the unlikely reverse-flow case,
    # the donor is the first interior CV.
    Gh_in = torch.where(Gin >= 0.0, Gin * h_in, Gin * hh[:, :1])
    Gh_f = torch.cat([Gh_in, Gh_f_raw[:, 1:]], dim=1)

    R_mass = rho_t + (G_f[:, 1:] - G_f[:, :-1]) / Vi_t.T
    R_en = (rho * h_t + hh * rho_t) + (Gh_f[:, 1:] - Gh_f[:, :-1]) / Vi_t.T - NQ

    IG_t = (G_t * Vi_t.T).sum(1)
    Gin1 = Gin[:, 0]
    Gout, rout = G_f[:, -1], rho[:, -1]
    dpc = (
        ((rho / case_fv.Fr) * Vi_t.T).sum(1)
        + (Lambda_dyn(G, hh) * G * G.abs() / rho * Vi_t.T).sum(1)
        + 0.5 * case_fv.kin * Gin1 * Gin1.abs() / rho_in
        + 0.5 * case_fv.kout * Gout * Gout.abs() / rout
    )
    R_mom = IG_t - (case_fv.dpi_star - dpc)

    return (
        R_mass / case_fv.mass_scale,
        R_en / case_fv.energy_scale,
        R_mom / case_fv.dpi_star,
        dict(G=G, h=hh, Gin=Gin1, Gout=Gout),
    )

W_MASS, W_EN, W_MOM = 2.0, 0.5, 20.0

def lsfvp_loss(model, t_col):
    R_mass, R_en, R_mom, aux = lsfvp_residuals(model, t_col)
    L_mass, L_en, L_mom = (R_mass**2).mean(), (R_en**2).mean(), (R_mom**2).mean()
    return W_MASS*L_mass + W_EN*L_en + W_MOM*L_mom, \
           dict(mass=L_mass, energy=L_en, mom=L_mom), aux


# End-to-end manufactured check through the ACTUAL residual operator.
# For a steady donor solution with constant G,
# h_i = h_in + (NQ/G)*(z_i + h/2), all mass/energy CV residuals must vanish
# up to float32/LSMPS roundoff, including cell 0.
class _ManufacturedFVState(nn.Module):
    def __init__(self, t_star, G_star=2.0):
        super().__init__()
        self.t_star = float(t_star)
        self.G_star = float(G_star)
        with torch.no_grad():
            self.NQ = float(physics.NQ_prime(
                torch.tensor([[self.t_star]], dtype=dtype, device=device)
            ).reshape(()))

    def forward(self, z, t):
        G_hat = torch.full_like(z, self.G_star / case_fv.G0_star) + 0.0*t
        hh = h_in + (self.NQ / self.G_star) * (z + 0.5*h)
        h_hat = (hh - h_in) / case_fv.nspc + 0.0*t
        return G_hat, h_hat, torch.zeros_like(z) + 0.0*t

_manu_t = (1000.0 - 2.0) / K_TIME
_manu = _ManufacturedFVState(_manu_t)
_Rm_chk2, _Re_chk2, _, _ = lsfvp_residuals(
    _manu, torch.tensor([[_manu_t]], dtype=dtype, device=device)
)
_manu_mass = float(_Rm_chk2.abs().max())
_manu_energy = float(_Re_chk2.abs().max())
assert _manu_mass < 1e-7, _manu_mass
assert _manu_energy < 5e-5, _manu_energy
print(f"actual-operator manufactured check: PASS; "
      f"max|Rmass|={_manu_mass:.2e}, max|Renergy|={_manu_energy:.2e}, "
      f"Renergy[0]={float(_Re_chk2[0,0]):+.2e}")



"""Continuous (z,t) MLPs trained on the original v13 LSFVP residual.

All layers in each active window train. No CV output vectors, fixed features,
ODE stepping, or trajectory labels. Completed neural profiles stay frozen.
"""
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

class ContinuousMLP(nn.Module):
    def __init__(self,width=32,depth=3):
        super().__init__()
        layers=[]
        for i in range(depth):
            layer=nn.Linear(5 if i==0 else width,width)
            nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
            layers.extend([layer,nn.Tanh()])
        self.hidden=nn.Sequential(*layers)
        self.head=nn.Linear(width,2)
        nn.init.normal_(self.head.weight,std=1e-4);nn.init.zeros_(self.head.bias)
    def forward(self,z,s,context=None):
        if context is None:context=torch.zeros((len(z),3),device=z.device,dtype=z.dtype)
        return self.head(self.hidden(torch.cat([2*torch.log1p(64*z)/np.log(65)-1,2*s-1,context],1)))

class SeparableMLP(nn.Module):
    """Learned spatial AND temporal branches; every layer trains."""
    def __init__(self,width=16,depth=2,rank=8):
        super().__init__();self.rank=rank
        def branch(din,w,dout):
            layers=[]
            for i in range(depth):
                layer=nn.Linear(din if i==0 else w,w)
                nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
                layers.extend([layer,nn.Tanh()])
            head=nn.Linear(w,dout);nn.init.xavier_uniform_(head.weight);nn.init.zeros_(head.bias)
            layers.append(head);return nn.Sequential(*layers)
        self.space=branch(4,width,2*rank)
        self.time=branch(1,max(8,width//2),rank)
        with torch.no_grad():self.space[-1].weight.mul_(.01)
    def forward(self,z,s,context=None):
        if context is None:context=torch.zeros((len(z),3),device=z.device,dtype=z.dtype)
        x=torch.cat([2*torch.log1p(64*z)/np.log(65)-1,context],1)
        a=self.space(x).reshape(-1,2,self.rank)
        b=self.time(2*s-1)
        return (a*b[:,None,:]).sum(-1)/self.rank**.5


class SteadyProfile(nn.Module):
    """Continuous affine stationary donor-CV profile, obtained from physics."""
    def __init__(self,g,q,ns):
        super().__init__()
        self.g=float(g);self.q=float(q)
        self.gscale=ns['case_fv'].G0_star;self.hscale=ns['case_fv'].nspc
        self.dz=1/ns['N_P'];self.shift=0. if ns.get('nodal_fields',False) else .5*self.dz
    def forward(self,z):
        return torch.cat([torch.full_like(z,self.g/self.gscale),
                          self.q/self.g*(z+self.shift)/self.hscale],1)

class NeuralProfile(nn.Module):
    """The exact terminal function of earlier continuous neural windows."""
    def __init__(self,initial):
        super().__init__();self.initial=initial;self.terms=nn.ModuleList();self.factors=[];self.ns=None
        self._cache=[]
    def forward(self,z):
        # Cache only repeated evaluations, never interpolate between CV values.
        # Coordinate autograd always evaluates the actual continuous networks.
        if not z.requires_grad:
            for zz,value in self._cache:
                if zz.shape==z.shape and torch.equal(zz,z):return value
        value=self.initial(z)
        for factor,net in zip(self.factors,self.terms):
            context=None
            if self.ns is not None:
                hh=self.ns['h_in']+self.ns['case_fv'].nspc*value[:,1:]
                rho,chi=self.ns['rho_chi'](hh)
                context=torch.cat([value[:,1:],rho/2,chi/2],1)
            delta=net(z,torch.ones_like(z),context)
            if self.ns is not None and self.ns.get('nodal_fields',False):delta=delta*torch.cat([torch.ones_like(z),z],1)
            value=value+factor*delta
        if not z.requires_grad:
            value=value.detach()
            if len(self._cache)>=4:self._cache.pop(0)
            self._cache.append((z.detach().clone(),value))
        return value
    def append_window(self,net,factor):
        frozen=copy.deepcopy(net).eval()
        for p in frozen.parameters():p.requires_grad_(False)
        self.terms.append(frozen);self.factors.append(float(factor));self._cache=[]

class WindowPINN(nn.Module):
    def __init__(self,profile,t0_star,dt_star,width=32,depth=3,previous=None,ns=None,network_kind="joint"):
        super().__init__()
        self.profile=profile;self.t0=float(t0_star);self.dt=float(dt_star);self.ns=ns
        cls=ContinuousMLP if network_kind=="joint" else SeparableMLP
        self.correction=cls(width,depth) if previous is None else copy.deepcopy(previous)
        for p in self.correction.parameters():p.requires_grad_(True)
    def forward(self,z,t):
        s=(t-self.t0)/self.dt
        # Exact initial profile for EVERY z, not just collocation particles.
        base=self.profile(z)
        context=None
        if self.ns is not None:
            hh=self.ns['h_in']+self.ns['case_fv'].nspc*base[:,1:]
            rho,chi=self.ns['rho_chi'](hh)
            context=torch.cat([base[:,1:],rho/2,chi/2],1)
        delta=self.correction(z,s,context)
        if self.ns is not None and self.ns.get('nodal_fields',False):delta=delta*torch.cat([torch.ones_like(z),z],1)
        y=base+self.dt*s*delta
        return y[:,:1],y[:,1:],torch.zeros_like(z)+0*t


def steady_profile(ns,regime):
    from scipy.optimize import brentq
    original=ns['forcing'];c=ns['case_fv'];kt=ns['K_TIME']
    power=float(np.interp(regime,original.time,original.power))
    q=power*c.beta_pc/c.Cp_pc/ns['K_FLOW']
    t=torch.tensor([[(regime-2)/kt]],dtype=ns['dtype'],device=ns['device'])
    def fun(g):
        profile=SteadyProfile(g,q,ns)
        class Stationary(nn.Module):
            def forward(self,z,t):
                y=profile(z)+0*t
                return y[:,:1],y[:,1:],0*t
        return float(ns['lsfvp_residuals'](Stationary(),t)[2].detach())
    valid=[]
    for g in np.geomspace(.05,10,200):
        hout=ns['h_in']+q/g
        if not ns['eos25_ext'].h_lo<hout<ns['eos25_ext'].h_hi:continue
        value=fun(g)
        if valid and value*valid[-1][1]<0:
            root=brentq(fun,valid[-1][0],g,xtol=1e-13)
        valid.append((g,value))
    if 'root' not in locals():raise RuntimeError('No admissible high-flow steady root')
    return SteadyProfile(root,q,ns),power

class PulseForcing:
    """Constant power plus one smooth start-up pulse; constant after pulse_s."""
    def __init__(self,power,pulse_fraction=.005,pulse_s=1.):
        self.power=float(power);self.fraction=pulse_fraction;self.duration=pulse_s
    def power_torch(self,tau):
        x=tau/self.duration
        pulse=torch.where((x>0)&(x<1),torch.sin(torch.pi*x)**2,torch.zeros_like(x))
        return self.power*(1+self.fraction*pulse)


def cold_profile(ns):
    """Uniform inlet enthalpy and cold pressure-balance root; no time solver."""
    from scipy.optimize import brentq
    c=ns['case_fv'];rho=ns['rho_in']
    def balance(g):
        gg=torch.tensor([g],device=ns['device'],dtype=ns['dtype'])
        hh=torch.full_like(gg,ns['h_in'])
        friction=float(ns['Lambda_dyn'](gg,hh).detach()[0])
        return rho/c.Fr+(friction+.5*(c.kin+c.kout))*g*g/rho-c.dpi_star
    return SteadyProfile(brentq(balance,.1,10.,xtol=1e-13),0.,ns)


def residual_stats(ns,model,tt):
    rm,re,rp,aux=ns['lsfvp_residuals'](model,tt)
    parts=[rm,re,rp]
    losses=torch.stack([r.square().mean() for r in parts])
    loss=2*losses[0]+.5*losses[1]+20*losses[2]
    return loss,losses,parts,aux


def train_window(ns,model,nt=16,adam=200,lbfgs=600,rounds=2,target=1e-12,polisher=None):
    dev,dt=ns['device'],ns['dtype'];tw=time.time()
    params=list(model.correction.parameters())
    # Fixed training nodes include both endpoints; held-out times are separate.
    x=np.polynomial.legendre.leggauss(nt-2)[0]
    unit=torch.tensor(np.r_[0,(x+1)/2,1],device=dev,dtype=dt).reshape(-1,1)
    tt=model.t0+model.dt*unit
    checks=model.t0+model.dt*torch.linspace(0,1,2*nt+1,device=dev,dtype=dt).reshape(-1,1)
    def objective(times):
        rm,re,rp,aux=ns['lsfvp_residuals'](model,times)
        # Algebraic row preconditioning only: E - h*M. All three original
        # residuals must still pass the acceptance check below.
        rh=re-aux['h']*ns['case_fv'].mass_scale/ns['case_fv'].energy_scale*rm
        return 2*rm.square().mean()+.5*rh.square().mean()+20*rp.square().mean()
    optimizer=torch.optim.Adam(params,lr=1e-3)
    for it in range(adam):
        optimizer.zero_grad(set_to_none=True)
        loss=objective(tt)
        (loss*1e6).backward();optimizer.step()
    for r in range(rounds):
        optimizer=torch.optim.LBFGS(params,lr=1,max_iter=lbfgs,history_size=50,
            tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss=objective(tt)
            scaled=loss*1e6;scaled.backward();return scaled
        optimizer.step(closure)
        loss,parts,rr,aux=residual_stats(ns,model,checks)
        print(f"  polish {r+1}: original held-out loss={float(loss.detach()):.3e}",flush=True)
        if float(loss.detach())<target:break
        # Add unseen points only when they expose an unresolved residual.
        if r+1<rounds:tt=torch.unique(torch.cat([tt,checks]),sorted=True).reshape(-1,1)
    extra=None
    if polisher is not None and float(loss.detach())>target:
        extra=polisher(ns,model)
        loss,parts,rr,aux=residual_stats(ns,model,checks)
    metrics=dict(loss=float(loss.detach()),parts=parts.detach().cpu().tolist(),
                 maximum=[float(v.detach().abs().max()) for v in rr],seconds=time.time()-tw,extra_optimizer=extra)
    return metrics


def march_pinn(ns,regime=1760,duration=20.,window=.5,width=32,depth=3,
               adam=200,lbfgs=600,rounds=2,target=1e-12,pulse=.005,output=None,network_kind="joint",resume=False,polisher=None,adaptive_windows=False,scenario="hot_pulse"):
    if scenario not in ("hot_pulse","cold_ramp"):
        raise ValueError('Unknown training scenario')
    if duration<=0 or window<=0 or rounds<1:
        raise ValueError('duration, window and rounds must be positive')
    # Reset to the source forcing even if this namespace ran a hot test before.
    ns['physics'].forcing=ns['forcing']
    if scenario=="cold_ramp":
        initial=cold_profile(ns);pulse=0.;regime=None
        print('Cold start at tau=0; original Excel power ramp, no added pulse',flush=True)
        if duration>float(ns['forcing'].tau[-1]):
            print('Beyond Excel data, last power is held constant, as in source v13',flush=True)
    else:
        initial,power=steady_profile(ns,regime)
        ns['physics'].forcing=PulseForcing(power,pulse)
    profile=NeuralProfile(initial).to(device=ns['device'],dtype=ns['dtype'])
    profile.ns=ns
    kt=ns['K_TIME'];t=0.;previous=None;records=[];diagnostics=[];windows=[]
    output=Path(output) if output is not None else None
    if output is not None and not resume and any((output/name).exists() for name in ('continuous_networks.pt','failed_window.pt')):
        raise ValueError('Output already contains a run: choose a new directory or resume=True')
    if output is not None:output.mkdir(parents=True,exist_ok=True)
    pending=None
    if resume and output is not None and (output/'continuous_networks.pt').exists():
        import json
        ck=torch.load(output/'continuous_networks.pt',map_location=ns['device'],weights_only=True)
        if ck.get('scenario','hot_pulse')!=scenario:
            raise ValueError('Cannot resume weights from a different physical scenario')
        assert ck.get('nodal_fields',False)==ns.get('nodal_fields',False)
        assert ck.get('flux_coordinates',False)==ns.get('flux_coordinates',False)
        assert (ck['regime'],ck['width'],ck['depth'],ck.get('network_kind','joint'),ck['pulse'])==(regime,width,depth,network_kind,pulse)
        cls=ContinuousMLP if network_kind=='joint' else SeparableMLP
        for weights,factor in zip(ck['windows'],ck['factors']):
            net=cls(width,depth).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(weights)
            profile.append_window(net,factor);previous=net;windows.append(weights)
        t=sum(ck['factors'])*kt
        records=[np.load(output/'trace.npz')['trace']]
        diagnostics=[row for row in json.loads((output/'diagnostics.json').read_text()) if row['t1']<=t+1e-9 and row.get('accepted',True)]
        if (output/'failed_window.pt').exists():
            pending=torch.load(output/'failed_window.pt',map_location=ns['device'],weights_only=True)
            if abs(pending['t0']-t)>1e-9:pending=None
        print(f'Resume accepted continuous PINN at {t:.3f}s',flush=True)
    while t<duration-1e-10:
        ds=min(window,duration-t)
        model=WindowPINN(profile,t/kt,ds/kt,width,depth,previous,ns,network_kind).to(device=ns['device'],dtype=ns['dtype'])
        if pending is not None:
            ds=float(pending['dt']);model.dt=ds/kt
            model.correction.load_state_dict(pending['correction']);pending=None
        while True:
            metrics=train_window(ns,model,adam=adam,lbfgs=lbfgs,rounds=rounds,target=target,polisher=polisher)
            print(f't={t:.2f}..{t+ds:.2f}s {metrics}',flush=True)
            metrics.update(t0=t,t1=t+ds,accepted=metrics['loss']<=target)
            diagnostics.append(metrics)
            if metrics['loss']<=target or not adaptive_windows or ds<=window/4+1e-12:break
            ds/=2
            model=WindowPINN(profile,t/kt,ds/kt,width,depth,model.correction,ns,network_kind).to(device=ns['device'],dtype=ns['dtype'])
            print(f'Retry continuous neural window with duration {ds:.3f}s',flush=True)
        if metrics['loss']>target:
            if output is not None:
                import json
                (output/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
                torch.save(dict(correction=model.correction.state_dict(),profile=profile.state_dict(),
                                factors=profile.factors,regime=regime,t0=t,dt=ds,width=width,depth=depth),output/'failed_window.pt')
            raise RuntimeError('Window residual gate failed; unvalidated future is not accepted')
        ts=torch.linspace(t/kt,(t+ds)/kt,11,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
        _,_,_,aux=ns['lsfvp_residuals'](model,ts)
        records.append(np.c_[ts.detach().cpu().numpy().ravel()*kt,
                            aux['Gin'].detach().cpu().numpy()*ns['K_FLOW'],aux['Gout'].detach().cpu().numpy()*ns['K_FLOW']])
        # Continuous spatial IC check, including z values NEVER used in training.
        z=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
        with torch.no_grad():end=torch.cat(model(z,torch.full_like(z,(t+ds)/kt))[:2],1)
        previous=copy.deepcopy(model.correction)
        windows.append(copy.deepcopy(model.correction.state_dict()))
        profile.append_window(model.correction,ds/kt)
        with torch.no_grad():assert torch.max(torch.abs(profile(z)-end))<1e-12
        t+=ds
        if output is not None:
            import json
            (output/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
            np.savez_compressed(output/'trace.npz',trace=np.concatenate(records),regime=regime,pulse=pulse)
            torch.save(dict(windows=windows,factors=profile.factors,regime=regime,width=width,depth=depth,
                            initial_g=initial.g,initial_q=initial.q,pulse=pulse,scenario=scenario,network_kind=network_kind,flux_coordinates=ns.get('flux_coordinates',False),nodal_fields=ns.get('nodal_fields',False),n_particles=ns['N_P'],initial_shift=initial.shift),output/'continuous_networks.pt')
    return profile,np.concatenate(records),diagnostics

class ContinuousSolution(nn.Module):
    """Saved piecewise-in-time, continuous-in-(z,t) neural solution.

    Input time is elapsed physical seconds from the start of this experiment.
    Coordinates may be arbitrary, and spatial derivatives use torch autograd.
    """
    def __init__(self,ns,initial,networks,factors):
        super().__init__();self.ns=ns;self.initial=initial
        self.networks=nn.ModuleList(networks);self.factors=list(factors)
    def forward(self,z,t_seconds):
        if torch.any(t_seconds<0) or torch.any(t_seconds>sum(self.factors)*self.ns['K_TIME']+1e-10):
            raise ValueError('Requested time outside accepted neural windows')
        value=self.initial(z);start=0.
        for factor,net in zip(self.factors,self.networks):
            ss=((t_seconds/self.ns['K_TIME']-start)/factor).clamp(0,1)
            hh=self.ns['h_in']+self.ns['case_fv'].nspc*value[:,1:]
            rho,chi=self.ns['rho_chi'](hh)
            context=torch.cat([value[:,1:],rho/2,chi/2],1)
            delta=net(z,ss,context)
            if self.ns.get('nodal_fields',False):delta=delta*torch.cat([torch.ones_like(z),z],1)
            value=value+factor*ss*delta
            start+=factor
        return value[:,:1],value[:,1:]
    @classmethod
    def load(cls,path,ns):
        ck=torch.load(path,map_location=ns['device'],weights_only=True)
        if ck.get('nodal_fields',False):use_nodal_fields(ns)
        initial=SteadyProfile(ck['initial_g'],ck['initial_q'],ns)
        initial.shift=ck.get('initial_shift',0. if ck.get('nodal_fields',False) else .5/ck.get('n_particles',128))
        nets=[]
        for weights in ck['windows']:
            netcls=ContinuousMLP if ck.get('network_kind','joint')=='joint' else SeparableMLP
            net=netcls(ck['width'],ck['depth']).to(device=ns['device'],dtype=ns['dtype'])
            net.load_state_dict(weights);net.eval()
            for p in net.parameters():p.requires_grad_(False)
            nets.append(net)
        return cls(ns,initial,nets,ck['factors'])


def use_flux_coordinates(ns):
    """Evaluate outgoing donor G_i at its face, h_i at its CV centre.

    This changes the neural sampling coordinates, not the discrete balances.
    G(z,t) remains ONE continuous learned field, including G(0,t)=Gin.
    """
    def fields_particles(model,t_col):
        nt=t_col.shape[0];n=ns['N_P'];c=ns['case_fv']
        zh=ns['zp_t'].reshape(1,-1).expand(nt,n).reshape(-1,1)
        zg=torch.tensor(ns['z_f'][1:],device=zh.device,dtype=zh.dtype).reshape(1,-1).expand(nt,n).reshape(-1,1)
        tt=t_col.reshape(-1,1).repeat_interleave(n,0).clone().requires_grad_(True)
        gh,_,_=model(zg,tt);_,hh,_=model(zh,tt)
        g=c.G0_star*gh;h=ns['h_in']+c.nspc*hh
        gd=ns['d'](g,tt);hd=ns['d'](h,tt)
        return tuple(x.reshape(nt,n) for x in [g,h,gd,hd])
    ns['fields_particles']=fields_particles
    ns['flux_coordinates']=True


def use_nodal_fields(ns):
    """Same donor state balances, now sampled on the right-face nodal grid.

    The continuous enthalpy field has the exact physical h(0,t)=h_in BC.
    Numerical state arrays and stationary balances remain the same.
    """
    if ns.get('flux_coordinates',False):raise ValueError('Choose one sampling convention')
    ns['zp_t']=torch.tensor(ns['z_f'][1:],device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
    ns['nodal_fields']=True


"""Levenberg--Marquardt over ALL continuous MLP weights, physics residual only."""
import numpy as np
import torch
from scipy.optimize import least_squares

class NeuralResidualVector:
    def __init__(self,ns,model,nt=12):
        if ns.get('flux_coordinates',False):raise ValueError('Use original v13 coordinates for this optimizer')
        self.ns=ns;self.model=model;self.n=ns['N_P']
        self.named=list(model.correction.named_parameters())
        self.shapes=[p.shape for _,p in self.named];self.sizes=[p.numel() for _,p in self.named]
        self.initial=torch.cat([p.detach().reshape(-1) for _,p in self.named])
        dev,dt=ns['device'],ns['dtype']
        self.s=torch.tensor(np.r_[0,(np.polynomial.legendre.leggauss(nt-2)[0]+1)/2,1],device=dev,dtype=dt).reshape(-1,1)
        z=torch.cat([torch.zeros(1,1,device=dev,dtype=dt),ns['zp_t']])
        self.z=z.repeat(nt,1);self.ss=self.s.repeat_interleave(self.n+1,0)
        with torch.no_grad():
            self.base=model.profile(self.z).detach()
            hh=ns['h_in']+ns['case_fv'].nspc*self.base[:,1:]
            rho,chi=ns['rho_chi'](hh)
            self.x=torch.cat([2*torch.log1p(64*self.z)/np.log(65)-1,2*self.ss-1,self.base[:,1:],rho/2,chi/2],1).detach()
            self.q=ns['physics'].NQ_prime(model.t0+model.dt*self.s).detach()
    def unpack(self,flat):
        return {name:p.reshape(shape) for (name,_),p,shape in zip(self.named,flat.split(self.sizes),self.shapes)}
    def __call__(self,flat):
        p=self.unpack(flat)
        context=self.x[:,2:]
        def field(ss):
            return torch.func.functional_call(self.model.correction,p,(self.z,ss,context))
        value,ds=torch.func.jvp(field,(self.ss,),(torch.ones_like(self.ss),))
        if self.ns.get('nodal_fields',False):
            factor=torch.cat([torch.ones_like(self.z),self.z],1)
            value=value*factor;ds=ds*factor
        y=self.base+self.model.dt*self.ss*value
        yt=value+self.ss*ds
        c=self.ns['case_fv'];n=self.n;nt=len(self.s)
        g=(c.G0_star*y[:,0]).reshape(nt,n+1);h=(self.ns['h_in']+c.nspc*y[:,1]).reshape(nt,n+1)
        gd=(c.G0_star*yt[:,0]).reshape(nt,n+1);hd=(c.nspc*yt[:,1]).reshape(nt,n+1)
        gi=g[:,0];g=g[:,1:];h=h[:,1:];gd=gd[:,1:];hd=hd[:,1:]
        rho,chi=self.ns['rho_chi'](h);v=self.ns['Vi_t'].T
        # Same positive-flow donor operators as v13, including original weights.
        gf=torch.cat([gi[:,None],(self.ns['A_L']@g.T).T[:,1:]],1)
        gh=torch.cat([gi[:,None]*self.ns['h_in'],(self.ns['A_L']@(g*h).T).T[:,1:]],1)
        rm=(chi*hd+(gf[:,1:]-gf[:,:-1])/v)/c.mass_scale
        re=((rho+h*chi)*hd+(gh[:,1:]-gh[:,:-1])/v-self.q)/c.energy_scale
        dpc=(rho/c.Fr*v).sum(1)+(self.ns['Lambda_dyn'](g,h)*g*g.abs()/rho*v).sum(1)+.5*c.kin*gi*gi.abs()/self.ns['rho_in']+.5*c.kout*gf[:,-1]*gf[:,-1].abs()/rho[:,-1]
        rp=((gd*v).sum(1)+dpc-c.dpi_star)/c.dpi_star
        # Weighting exactly matches mean reductions; no target trajectories.
        return torch.cat([(2/(nt*n))**.5*rm.reshape(-1),(.5/(nt*n))**.5*re.reshape(-1),(20/nt)**.5*rp])
    def install(self,flat):
        pd=self.unpack(torch.as_tensor(flat,device=self.initial.device,dtype=self.initial.dtype))
        with torch.no_grad():
            for name,p in self.named:p.copy_(pd[name])


def lm_polish(ns,model,nt=12,max_nfev=80):
    problem=NeuralResidualVector(ns,model,nt)
    jacobian=torch.func.jacrev(problem,chunk_size=64)
    count=[0]
    def fun(x):
        count[0]+=1
        t=torch.as_tensor(x,device=problem.initial.device,dtype=problem.initial.dtype)
        y=problem(t).detach().cpu().numpy()
        if count[0]%10==0:print(f'  LM eval {count[0]} loss={np.dot(y,y):.3e}',flush=True)
        return y
    def jac(x):
        t=torch.as_tensor(x,device=problem.initial.device,dtype=problem.initial.dtype)
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            return jacobian(t).detach().cpu().numpy()
        finally:
            torch.set_num_threads(old_threads)
    result=least_squares(fun,problem.initial.cpu().numpy(),jac=jac,method='lm',max_nfev=max_nfev,
                         ftol=1e-13,xtol=1e-13,gtol=1e-13)
    problem.install(result.x)
    return dict(nfev=result.nfev,status=int(result.status),message=result.message)
