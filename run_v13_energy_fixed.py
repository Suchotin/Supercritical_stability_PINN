import matplotlib; matplotlib.use("Agg")

# ===== CELL 2 =====
# v13-P preflight: exact v13 physics, no fallback EOS
from pathlib import Path

print("v13-P preflight")
print("  Excel:", Path("/mnt/data/Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx").exists())
print("  eos_iapws_spline.py:", Path("/mnt/data/eos_iapws_spline.py").exists())
print("  density npz (optional if helper can build it):", Path("/mnt/data/iapws_density_spline_25mpa.npz").exists())
try:
    import iapws as _iapws_check
    print("  iapws package: OK")
except Exception as e:
    print("  iapws package: MISSING ->", repr(e))

if not Path("/mnt/data/Churkin-Kout20-Nspc2.0-Transient-Water-Vertical.xlsx").exists():
    raise FileNotFoundError("Missing Churkin transient Excel")
if not Path("/mnt/data/eos_iapws_spline.py").exists():
    raise FileNotFoundError("Missing eos_iapws_spline.py. Do not substitute density: upload the exact helper used by v13.")


# ===== CELL 3 =====
import sys
import math
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
import torch
import torch.nn as nn

sys.path.append("/mnt/data")
from eos_iapws_spline import (EOSGridSpec, IAPWSDensitySpline,
    TransportGridSpec, IAPWSViscositySpline)

# ===== CELL 4 =====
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

# ===== CELL 5 =====
eos_path = Path("iapws_density_spline_25mpa.npz")

if eos_path.exists():
    eos = IAPWSDensitySpline.load(eos_path)
else:
    # IAPWS is used only here to tabulate rho(h)|p. Training itself uses the
    # differentiable torch cubic spline and has no thermodynamic-library calls.
    spec = EOSGridSpec(
        p_min=25.0e6, p_max=25.0e6,
        h_min=0.75e6, h_max=4.20e6,
        n_h=2048, h_pc=2_152_539.0, pc_half_width=0.45e6, n_h_pc=2048,
    )
    eos = IAPWSDensitySpline.build(spec)
    eos.save(eos_path)

print("rho spline:", len(eos.h_grid), "knots;", eos.check_autograd(dtype=torch.float64))


# ===== CELL 6 =====
mu_path = Path("iapws_viscosity_spline_25mpa.npz")
if mu_path.exists():
    mu_spline = IAPWSViscositySpline.load(mu_path)
else:
    mu_spline = IAPWSViscositySpline.build(TransportGridSpec(
        p_ref=25.0e6, h_min=0.75e6, h_max=4.20e6,
        n_h=2048, h_pc=2_152_539.0, pc_half_width=0.45e6, n_h_pc=2048,
    ))
    mu_spline.save(mu_path)

def smooth_abs(x, eps=1e-6):
    return torch.sqrt(x * x + eps * eps)

def darcy_lambda_torch(
    Re, roughness, Dh, model="swamee", Re_transition=2300.0, blend_width=200.0,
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


# ===== CELL 7 =====
# mu_spline is built/loaded in the previous cell.


# ===== CELL 8 =====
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

        mu0 = float(np.asarray(mu_spline.eval(np.array([h0_abs]))["mu"])[0])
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

# ===== CELL 9 =====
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

# ===== CELL 10 =====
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

# ===== CELL 11 =====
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

        rho_star = rho_value + chi_h * (h_star - h_star.detach())

        return rho_star, chi_h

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


# ===== CELL 13 =====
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

# ===== CELL 15 =====
class ExtendedEOS25:
    """C1-smooth extension of the spline EOS beyond its enthalpy validity range.

    Inside [h_lo, h_hi] (h* units): the IAPWS spline unchanged. Above h_hi: a
    hyperbolic tail rho(h) = rho_e / (1 + a (h - h_e)), a = -chi_e/rho_e, which
    matches rho and drho/dh at the edge and decays like 1/h (ideal-gas asymptote
    at fixed pressure) -> rho > 0 and chi bounded everywhere. Below h_lo: linear
    tail with the edge slope (dense-liquid side, barely visited).
    """

    def __init__(self, eos25_raw, case, spline_path="iapws_density_spline_25mpa.npz",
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

# ===== CELL 16 =====
import numpy as np, pandas as pd
df_b = pd.read_excel(path)
_cols = ["Time [s]", "Flow-in [kg/s]", "Flow-out [kg/s]", "Power [W]", "NTPC"]
df_b = df_b[_cols].apply(pd.to_numeric, errors="coerce").dropna().sort_values("Time [s]")
tb  = df_b["Time [s]"].to_numpy(); fib = df_b["Flow-in [kg/s]"].to_numpy()
fob = df_b["Flow-out [kg/s]"].to_numpy(); Pb = df_b["Power [W]"].to_numpy(); Nb = df_b["NTPC"].to_numpy()

# --- шаг по времени TEMPA-SC из перелёта меток ------------------------------------
ov = tb - np.round(tb, 1)
m = tb > 100
print("перелёт меток за круглые 0.1 с (t>100 с): min=%.1e  median=%.1e  max=%.1e  ->  dt_TEMPA ≈ max-min = %.1e с"
      % (ov[m].min(), np.median(ov[m]), ov[m].max(), ov[m].max() - ov[m].min()))
print("  (акустический CFL: dz=%.3f м, c≈1400 м/с -> %.1e с)" % (case.L / 60, case.L / 60 / 1400))

# --- onset DWO ------------------------------------------------------------------
def onset_time(t, gi, thr=1e-3, win=20.0, t_start=30.0):
    # шаг записи в файлах меняется (0.2 → 1.0 → 0.1 с) — детренд на равномерной сетке 0.1 с
    tu = np.arange(t[0], t[-1], 0.1); gu = np.interp(tu, t, gi)
    x = gu - pd.Series(gu).rolling(300, center=True, min_periods=1).mean().to_numpy()
    for T0 in np.arange(t_start, tu[-1] - win, 5.0):
        mm = (tu >= T0) & (tu < T0 + win)
        if x[mm].max() - x[mm].min() > thr:
            return float(T0)
    return None

def period_at(t, gi, T0, T1):
    mm = (t >= T0) & (t < T1)
    x = gi[mm] - pd.Series(gi[mm]).rolling(60, center=True, min_periods=1).mean().to_numpy()
    zc = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    return float(np.diff(t[mm][zc]).mean()) if len(zc) > 2 else np.nan

t_on_b = onset_time(tb, fib)
i_on = np.searchsorted(tb, t_on_b)
print("бейзлайн: onset(видимый) t=%.0f с  NTPC=%.3f  (Churkin, Table 2: 3.35);  период при 1780–1800 с: %.2f с;"
      % (t_on_b, Nb[i_on], period_at(tb, fib, 1780, 1800)))
print("          холодный расход (Q=0): %.6f кг/с;  расход при t=20 с: %.5f;  1000 с: %.5f;  1700 с: %.5f"
      % (fib[(tb > 1) & (tb < 1.9)].mean(), fib[np.searchsorted(tb, 20)], fib[np.searchsorted(tb, 1000)], fib[np.searchsorted(tb, 1700)]))


# ===== CELL 17 =====
from scipy.optimize import brentq

def _f_swamee(Re):   return 0.25 / np.log10(case.roughness / (3.7 * case.Dh) + 5.74 / Re**0.9) ** 2
def _f_blasius(Re):  return 0.3164 / Re**0.25
def _f_filonenko(Re): return (1.82 * np.log10(Re) - 1.64) ** -2
def _f_altshul(Re):  return 0.11 * (case.roughness / case.Dh + 68.0 / Re) ** 0.25

_h0 = case.h_pc + case.Cp_pc / case.beta_pc * case.h0_star
_mu0 = float(mu_spline.eval(np.array([_h0]))["mu"][0])
def cold_flow(fmodel, kin=case.kin, kout=case.kout):
    def res(mdot):
        G = mdot / case.A; Re = G * case.Dh / _mu0; f = fmodel(Re)
        return (kin + kout) / 2 * G**2 / case.rho0 + f * case.L / case.Dh * G**2 / (2 * case.rho0) + case.rho0 * case.g * case.L - case.dp_ch
    return brentq(res, 0.01, 0.3)

m_target = fib[(tb > 1) & (tb < 1.9)].mean()
print("холодный расход, цель (бейзлайн) = %.6f кг/с" % m_target)
for name, fm in [("swamee (Case)", _f_swamee), ("altshul", _f_altshul), ("filonenko", _f_filonenko), ("blasius", _f_blasius)]:
    mm = cold_flow(fm); Re = mm / case.A * case.Dh / _mu0
    print("  %-14s mdot=%.6f  ошибка=%+.2f %%   Re=%.0f  f=%.5f" % (name, mm, 100 * (mm / m_target - 1), Re, fm(Re)))
G_t = m_target / case.A
f_req = (case.dp_ch - case.rho0 * case.g * case.L - 20 * G_t**2 / case.rho0) / (case.L / case.Dh * G_t**2 / (2 * case.rho0))
print("требуемый f = %.5f  при Re=%.0f  (Blasius: %.5f)" % (f_req, G_t * case.Dh / _mu0, _f_blasius(G_t * case.Dh / _mu0)))


# ===== CELL 18 =====
_rho_h = lambda h_abs: np.asarray(eos.eval(np.full_like(h_abs, case.p_ref), np.clip(h_abs, 0.76e6, 4.19e6))["rho"])
def _fric_local(G, h_abs, fmodel=_f_blasius):
    mu = mu_spline.eval(h_abs)["mu"]; Re = np.maximum(np.abs(G) * case.Dh / mu, 1.0); return fmodel(Re)

def qs_budget(t, N=600, fmodel=_f_blasius):
    j = np.searchsorted(tb, t); mdot = fib[j]; P = Pb[j]; G = mdot / case.A
    z = (np.arange(N) + 0.5) / N * case.L; hz = _h0 + P / mdot * z / case.L; hface = _h0 + P / mdot
    rho = _rho_h(hz); rout = _rho_h(np.array([hface]))[0]; dz = case.L / N
    f = _fric_local(G, hz, fmodel)
    fr = np.sum(f / case.Dh * G**2 / (2 * rho)) * dz; gr = rho.sum() * case.g * dz
    ki = 0.5 * case.kin * G**2 / case.rho0; ko = 0.5 * case.kout * G**2 / rout
    acc = G**2 / rout - G**2 / case.rho0
    return dict(t=t, NTPC=Nb[j], hs=(hface - case.h_pc) * case.beta_pc / case.Cp_pc, rout=rout,
                fric=fr, grav=gr, kin=ki, kout=ko, acc=acc, G2rout=G**2 / rout, G2rin=G**2 / case.rho0,
                miss=case.dp_ch - (fr + gr + ki + ko + acc))

print(" t     NTPC  h*out  rho_out |  fric   grav   kin    kout   acc  | сумма  недост.  [кПа]")
for t in [100, 500, 1000, 1200, 1400, 1600, 1700]:
    b = qs_budget(t)
    print("%5d  %4.2f  %+.2f  %6.1f | %5.1f  %5.1f  %5.1f  %5.1f  %4.1f | %6.1f  %+5.1f"
          % (t, b["NTPC"], b["hs"], b["rout"], b["fric"]/1e3, b["grav"]/1e3, b["kin"]/1e3, b["kout"]/1e3, b["acc"]/1e3,
             (b["fric"]+b["grav"]+b["kin"]+b["kout"]+b["acc"])/1e3, b["miss"]/1e3))

B = [qs_budget(t) for t in np.arange(20, 1745, 10)]
miss = np.array([b["miss"] for b in B])
print("\nрегрессия недостающей Δp (t=20..1740, Blasius) на один член:")
for key in ["fric", "grav", "kin", "kout", "acc", "G2rout", "G2rin"]:
    x = np.array([b[key] for b in B]); c = x @ miss / (x @ x)
    r2 = 1 - np.sum((miss - c * x)**2) / np.sum((miss - miss.mean())**2)
    print("   miss ≈ %+.3f * %-7s   R²=%.3f   rms=%.2f кПа" % (c, key, r2, np.sqrt(np.mean((miss - c * x)**2)) / 1e3))
X = np.c_[[b["G2rout"] for b in B], [b["G2rin"] for b in B]]
c2 = np.linalg.lstsq(X, miss, rcond=None)[0]
print("   двучлен: miss ≈ %+.3f*G²/ρ_out %+.3f*G²/ρ_in   (телескопирование ⇒ (−1, +1))" % tuple(c2))


# ===== CELL 19 =====
hs_l, r_l = [], []
for b in B:
    if b["hs"] > -0.8:
        r_need = 0.5 * case.kout * (b["G2rout"] * b["rout"]) / (case.dp_ch - b["fric"] - b["grav"] - b["kin"]) / b["rout"]
        hs_l.append(b["hs"]); r_l.append(r_need)
hs_l = np.array(hs_l); r_l = np.array(r_l)
_pc = np.polyfit(hs_l, r_l, 5)
r_eos = lambda hstar: np.polyval(_pc, np.clip(hstar, hs_l.min(), hs_l.max()))   # мультипликативная поправка к ρ*(h*), плоская вне диапазона
print("подразумеваемая ρ_TEMPA/ρ_IAPWS вдоль траектории (h*_out -> ratio):")
for k in range(0, len(hs_l), 12):
    print("   h*=%+.2f  ratio=%.3f" % (hs_l[k], r_l[k]))
print("полином 5-й степени: rms=%.4f" % np.sqrt(np.mean((np.polyval(_pc, hs_l) - r_l)**2)))

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(hs_l, r_l, 'k.', ms=4, label='implied (QS budget)'); ax[0].plot(hs_l, np.polyval(_pc, hs_l), color='tab:orange', lw=1.5, label='poly-5 fit')
ax[0].axhline(1, color='gray', lw=0.8); ax[0].set_xlabel('h*_out'); ax[0].set_ylabel('ρ_TEMPA / ρ_IAPWS'); ax[0].set_title('подразумеваемая поправка EOS'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
hs_g = np.linspace(-2.2, 1.6, 400)
rho_g, _ = physics.eos25(torch.tensor(hs_g)); rho_g = rho_g.numpy()
ax[1].plot(hs_g, rho_g, 'k', lw=1.1, label='IAPWS-IF97 (spline)'); ax[1].plot(hs_g, rho_g * r_eos(hs_g), '--', color='tab:orange', lw=1.3, label='implied TEMPA-SC')
ax[1].set_xlabel('h*'); ax[1].set_ylabel('ρ*'); ax[1].set_title('ρ*(h*) при 25 МПа'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()


# ===== CELL 20 =====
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

class TabulatedClosures:
    # ρ*(h*), χ=dρ*/dh* из physics.eos25 (ExtendedEOS25), μ(h) из mu_spline, λ(Re) как darcy_lambda_torch
    def __init__(self, physics, case, n=6000):
        self.case = case
        hs = np.linspace(-6.0, 70.0, n)
        with torch.no_grad():
            rho, chi = physics.eos25(torch.tensor(hs))
        self.hs = hs; self.rho_sp = CubicSpline(hs, rho.numpy())
        self.h_lo, self.h_hi = physics.eos25.h_lo, physics.eos25.h_hi
        self.mu_sp = mu_spline.spline
    def rho(self, hs, corr=None):
        hc = np.clip(hs, self.hs[0], self.hs[-1]); r = self.rho_sp(hc)
        return r if corr is None else r * corr(hc)
    def Lambda_dyn(self, G, hs, model):
        c = self.case
        h_abs = c.h_pc + c.Cp_pc / c.beta_pc * np.clip(hs, self.h_lo, self.h_hi)
        mu = self.mu_sp(np.clip(h_abs, mu_spline.h_grid[0], mu_spline.h_grid[-1]))
        Re = np.maximum(c.rho_pc * c.w0 * np.sqrt(G * G + 1e-12) * c.Dh / mu, 1.0)
        lam_l = 64.0 / Re
        if model == "blasius":
            lam_t = 0.3164 / Re**0.25
        else:
            lam_t = 0.25 / np.log10(c.roughness / c.Dh / 3.7 + 5.74 / Re**0.9) ** 2
        s = 1.0 / (1.0 + np.exp(-(Re - 2300.0) / 200.0))
        return ((1 - s) * lam_l + s * lam_t) * c.L / (2.0 * c.Dh)



# ===== CELL 21 =====
class TempaFV:
    def __init__(self, physics, case, N=60, friction="blasius", acc=0.0, cons=True, eos_corr=None):
        self.ph, self.N, self.acc, self.cons, self.fmodel = physics, N, acc, cons, friction
        self.case = make_case_friction(case, friction)
        self.tab = TabulatedClosures(physics, self.case)
        self.corr = eos_corr
        self.dz = 1.0 / N
        self.h_in = -case.nspc
        self.rho_in = float(self.tab.rho(np.array([self.h_in]), self.corr)[0])

    def _dpc(self, Gin, G, rho, h):
        c, dz = self.case, self.dz
        Gout, rout = G[-1], rho[-1]                                   # донорная плотность последней ячейки
        Ld = self.tab.Lambda_dyn(G, h, self.fmodel)
        return (self.acc * (Gout**2 / rout - Gin**2 / self.rho_in)     # поток импульса (0 = телескопирован)
                + rho.sum() * dz / c.Fr                                # гравитация
                + np.sum(Ld * G * np.abs(G) / rho) * dz               # распределённое трение
                + 0.5 * c.kin * Gin * abs(Gin) / self.rho_in           # местные потери
                + 0.5 * c.kout * Gout * abs(Gout) / rout)

    def cold_steady_Gin(self):
        c = self.case
        f = lambda g: self._dpc(g, np.full(self.N, g), np.full(self.N, self.rho_in), np.full(self.N, self.h_in)) - c.dpi_star
        return brentq(f, 0.1, 10.0)

    def run(self, T=None, dt_sec=0.004, cfl=0.8, rec_dt_sec=0.1, n_snap=40, T_extend=None):
        c, N, dz = self.case, self.N, self.dz
        T = c.t_end_star if T is None else T
        dt = dt_sec * c.w0 / c.L
        nstep = int(round(T / dt)); nrec = max(1, int(round(rec_dt_sec / dt_sec)))
        h = np.full(N, self.h_in); Gin = self.cold_steady_Gin(); G = np.full(N, Gin); IG = Gin
        rho = self.tab.rho(h, self.corr)
        rec = {k: [] for k in ("t", "Gin", "Gout", "hout")}; snaps, snap_t = [], []
        for n in range(nstep):
            t = n * dt
            NQ = float(self.ph.NQ_prime(torch.tensor([t])).reshape(()))
            # --- энергия: явный donor-cell (дробление шага по материальному CFL) ---------------------
            Gp = np.maximum(G, 0.0)
            nsub = int(min(64, max(1, math.ceil((Gp / rho).max() * dt / dz / cfl))))   # ≤64: разнос после глубокого DWO не должен вешать расчёт
            dts = dt / nsub; hn = h; rho_s = rho
            for _ in range(nsub):
                hup = np.concatenate(([self.h_in], hn[:-1]))
                if self.cons:
                    Gf = np.concatenate(([Gin], Gp[:-1]))
                    E = rho_s * hn + dts * (NQ - (Gp * hn - Gf * hup) / dz)
                    rho_m = np.maximum(rho_s - dts * (Gp - Gf) / dz, 1e-3)
                    hn = E / rho_m
                else:
                    hn = hn + dts * (NQ - Gp * (hn - hup) / dz) / rho_s
                hn = np.clip(hn, self.tab.hs[0], self.tab.hs[-1])
                rho_s = self.tab.rho(hn, self.corr)
            rho_n = rho_s
            # --- неразрывность: G(z) = Gin − dz·cumsum(∂ρ/∂t) -------------------------------------
            GS = dz * np.cumsum((rho_n - rho) / dt); IS = GS.sum() * dz
            # --- интегральный импульс, явный Эйлер: (∫G dz)^{n+1} = (∫G dz)^n + dt(Δπ* − Δp) --------
            IG = IG + dt * (c.dpi_star - self._dpc(Gin, G, rho, h))
            Gin = float(np.clip(IG + IS, -20.0, 20.0))
            G = np.clip(Gin - GS, -20.0, 20.0); h = hn; rho = rho_n
            if not np.isfinite(Gin) or not np.all(np.isfinite(h)):
                print("   TempaFV: не-конечные значения при t=%.0f с — расчёт остановлен (глубокий DWO/разнос)" % (t * c.L / c.w0 + 2)); break
            if n % nrec == 0:
                rec["t"].append(t); rec["Gin"].append(Gin); rec["Gout"].append(G[-1]); rec["hout"].append(h[-1])
            if n % max(1, nstep // n_snap) == 0:
                snaps.append(h.copy()); snap_t.append(t)
        out = {k: np.asarray(v) for k, v in rec.items()}
        out["hsnap"] = np.asarray(snaps); out["tsnap"] = np.asarray(snap_t)
        out["Gin_kgs"] = out["Gin"] * c.rho_pc * c.w0 * c.A; out["Gout_kgs"] = out["Gout"] * c.rho_pc * c.w0 * c.A
        out["t_sec"] = out["t"] * c.L / c.w0 + 2.0     # абсолютное время бейзлайна (tau=0 при t=2 с)
        return out

def compare_to_baseline(out, label, ts=(20, 100, 500, 1000, 1400, 1600, 1700)):
    t, gi = out["t_sec"], out["Gin_kgs"]
    errs = [100 * (gi[np.searchsorted(t, T0)] / fib[np.searchsorted(tb, T0)] - 1) for T0 in ts]
    on = onset_time(t, gi)
    ntpc = None if on is None else float(np.interp(on, tb, Pb) / gi[np.searchsorted(t, on)] * case.beta_pc / case.Cp_pc)
    print("%-42s " % label + " ".join("%5d:%+6.2f%%" % (T0, e) for T0, e in zip(ts, errs))
          + "   onset=%s  NTPC=%s" % ("—" if on is None else "%.0f с" % on, "—" if ntpc is None else "%.3f" % ntpc))
    return errs, on, ntpc


# ===== CELL 22 =====
# линейное продление рампы мощности за пределы файла (для onset после 1800 с)
_slope = float(np.polyfit(tb[tb > 20], Pb[tb > 20], 1)[0])
_tau_ext = np.append(forcing.tau, [2400.0 - 2.0]); _P_ext = np.append(forcing.power, [forcing.power[-1] + _slope * (2400.0 - forcing.time[-1])])
physics.forcing = dataclasses.replace(forcing, tau=_tau_ext, power=_P_ext,
                                      time=np.append(forcing.time, [2400.0]), flow_in=np.append(forcing.flow_in, [np.nan]),
                                      flow_out=np.append(forcing.flow_out, [np.nan]), ntpc=np.append(forcing.ntpc, [np.nan]))
T_star_2100 = (2100.0 - 2.0) * case.w0 / case.L



# ===== CELL 23 =====
class SmoothPINN(nn.Module):
    """Original v13 architecture, kept as the control."""
    def __init__(self, t_end_star, width=128, depth=6, activation="tanh"):
        super().__init__()
        self.t_end_star = float(t_end_star)
        act = nn.Tanh if activation == "tanh" else nn.SiLU
        layers = []
        for i in range(depth):
            layers += [nn.Linear(2 if i == 0 else width, width), act()]
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(width, 3)
        self.reset_parameters()
    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, z, t):
        x = torch.cat([2*z-1, 2*t/self.t_end_star-1], 1)
        y = self.head(self.net(x))
        return y[:,0:1], y[:,1:2], y[:,2:3]

class LearnableFourierTime(nn.Module):
    """Broad, learnable time-frequency bank. No DWO period is hard-coded.
    Initial periods span 2...200 s logarithmically; PDE training decides which components survive.
    """
    def __init__(self, n_freq=24, pmin_s=2.0, pmax_s=200.0):
        super().__init__()
        periods = torch.logspace(math.log10(pmin_s), math.log10(pmax_s), n_freq, dtype=torch.float64)
        omega = 2*math.pi/periods
        self.log_omega = nn.Parameter(torch.log(omega))
    def forward(self, t_star):
        t_sec = t_star * K_TIME
        phase = t_sec * torch.exp(self.log_omega).reshape(1,-1)
        return torch.cat([torch.sin(phase), torch.cos(phase)], 1)

class FourierPINN(nn.Module):
    """Same outputs (G_hat,h_hat,Pi_hat), but much less spectral bias in time."""
    def __init__(self, t_end_star, width=160, depth=6, n_freq=24, activation="silu"):
        super().__init__(); self.t_end_star=float(t_end_star)
        self.ft = LearnableFourierTime(n_freq=n_freq)
        act = nn.SiLU if activation == "silu" else nn.Tanh
        din = 2 + 2*n_freq
        layers=[]
        for i in range(depth):
            layers += [nn.Linear(din if i==0 else width, width), act()]
        self.net=nn.Sequential(*layers); self.head=nn.Linear(width,3)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        # start close to a smooth solution rather than with large random oscillations
        nn.init.normal_(self.head.weight, std=1e-3); nn.init.zeros_(self.head.bias)
    def forward(self,z,t):
        x=torch.cat([2*z-1, 2*t/self.t_end_star-1, self.ft(t)],1)
        y=self.head(self.net(x))
        return y[:,0:1], y[:,1:2], y[:,2:3]

class SineLayer(nn.Module):
    def __init__(self, in_dim, out_dim, omega0=20.0, first=False):
        super().__init__(); self.lin=nn.Linear(in_dim,out_dim); self.omega0=omega0
        with torch.no_grad():
            b=1/in_dim if first else math.sqrt(6/in_dim)/omega0
            self.lin.weight.uniform_(-b,b); self.lin.bias.zero_()
    def forward(self,x): return torch.sin(self.omega0*self.lin(x))

class SirenPINN(nn.Module):
    """SIREN alternative; outputs are identical to v13."""
    def __init__(self,t_end_star,width=128,depth=6,omega0=20.0,time_scale_s=10.0):
        super().__init__(); self.t_end_star=float(t_end_star); self.time_scale_s=float(time_scale_s)
        ls=[SineLayer(2,width,omega0,first=True)]
        for _ in range(depth-1): ls.append(SineLayer(width,width,omega0,first=False))
        self.net=nn.Sequential(*ls); self.head=nn.Linear(width,3)
        with torch.no_grad():
            b=math.sqrt(6/width)/omega0; self.head.weight.uniform_(-b,b); self.head.bias.zero_()
    def forward(self,z,t):
        # seconds/10 keeps a 2--20 s oscillation numerically resolvable without encoding its frequency
        x=torch.cat([2*z-1, t*K_TIME/self.time_scale_s],1)
        y=self.head(self.net(x))
        return y[:,0:1], y[:,1:2], y[:,2:3]


# ===== CELL 25 =====
import numpy as np, torch, torch.nn as nn, math, time, os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
torch.manual_seed(0)

# --- параметры метода (Zhang, разд. 3: r_e = 3.1h, r_s = 0.2h, p = 2) ---
N_P = 64                    # число частиц по каналу (у Zhang регулярная решётка; здесь регулярная + опц. джиттер)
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
zp_t = torch.tensor(z_p, dtype=dtype, device=device).reshape(-1, 1)
Vi_t = torch.tensor(V_i, dtype=dtype, device=device).reshape(-1, 1)
print(f"частиц {N_P}, h={h:.4f}, r_e={r_e:.4f}, r_s={r_s:.4f}; шаблон грани: центральный {int((A_C[N_P//2]!=0).sum())} частиц, наветренный {int((A_L[N_P//2]!=0).sum())}; UPWIND={UPWIND}")

def face_value(phi_p, G_face_sign=None):
    """значение поля на гранях по значениям в частицах: центральная реконструкция или наветренная по знаку расхода на грани"""
    if not UPWIND or G_face_sign is None:
        return A_C @ phi_p
    left = A_L @ phi_p; right = A_R @ phi_p
    return torch.where(G_face_sign >= 0, left, right)


# ===== CELL 27 =====
fv = TempaFV(physics, case, N=60, friction="blasius", acc=0.0, cons=True, eos_corr=r_eos)
case_fv, tab = fv.case, fv.tab
K_TIME, K_FLOW = case_fv.L / case_fv.w0, case_fv.rho_pc * case_fv.w0 * case_fv.A
h_in = -case_fv.nspc

_hs = torch.tensor(tab.hs, dtype=dtype, device=device); _rho = torch.tensor(tab.rho_sp(tab.hs) * r_eos(tab.hs), dtype=dtype, device=device)
EOS_MODE = os.environ.get("V13_EOS_MODE", "linear_corr").lower()
_pc_t = torch.tensor(_pc, dtype=dtype, device=device)
_hcorr_lo = float(hs_l.min()); _hcorr_hi = float(hs_l.max())
def _corr_torch(hh):
    x = hh.clamp(_hcorr_lo, _hcorr_hi)
    y = torch.zeros_like(x)
    for c in _pc_t:
        y = y*x + c
    return y
def rho_of(hh):
    if EOS_MODE == "linear_corr":
        hc = hh.clamp(_hs[0], _hs[-1]); i = torch.searchsorted(_hs, hc.detach().contiguous(), right=True).clamp(1, _hs.numel() - 1)
        w = (hc - _hs[i-1]) / (_hs[i] - _hs[i-1]); return (1 - w) * _rho[i-1] + w * _rho[i]
    h_abs = case_fv.h_pc + case_fv.Cp_pc / case_fv.beta_pc * hh
    h_abs = h_abs.clamp(float(eos.h_grid[0]), float(eos.h_grid[-1]))
    p_abs = torch.full_like(h_abs, case_fv.p_ref)
    rho_star = eos.eval_torch(p_abs, h_abs)["rho"] / case_fv.rho_pc
    if EOS_MODE == "cubic_corr":
        rho_star = rho_star * _corr_torch(hh)
    elif EOS_MODE != "cubic_raw":
        raise ValueError(f"unknown V13_EOS_MODE={EOS_MODE}")
    return rho_star
print("LSFVP EOS_MODE=", EOS_MODE)
rho_in = float(rho_of(torch.tensor([h_in], dtype=dtype, device=device))[0])
_mu_h = torch.tensor(mu_spline.h_grid, dtype=dtype, device=device); _mu_v = torch.tensor(mu_spline.mu_grid, dtype=dtype, device=device)
def Lambda_dyn(G, hh):
    h_abs = case_fv.h_pc + case_fv.Cp_pc / case_fv.beta_pc * hh.clamp(tab.h_lo, tab.h_hi)
    hc = h_abs.clamp(_mu_h[0], _mu_h[-1]); i = torch.searchsorted(_mu_h, hc.detach().contiguous(), right=True).clamp(1, _mu_h.numel() - 1)
    w = (hc - _mu_h[i-1]) / (_mu_h[i] - _mu_h[i-1]); mu = (1 - w) * _mu_v[i-1] + w * _mu_v[i]
    Re = torch.clamp(case_fv.rho_pc * case_fv.w0 * torch.sqrt(G * G + 1e-12) * case_fv.Dh / mu, min=1.0)
    s = torch.sigmoid((Re - 2300.0) / 200.0)
    return ((1 - s) * 64.0 / Re + s * 0.3164 / Re**0.25) * case_fv.L / (2.0 * case_fv.Dh)

def d(y, x): return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)[0]

# Excitation only; state variables and governing equations are unchanged.
PERT_MODE = os.environ.get("V13_PERT", "ic")   # none | ic | ic_pulse
H_PARAM = os.environ.get("V13_H_PARAM", "point_bc").lower()  # point_bc | cellavg
print("LSFVP H_PARAM=", H_PARAM)
EPS_INIT_H = float(os.environ.get("V13_EPS_INIT_H", "1e-3"))
EPS_BC_H = float(os.environ.get("V13_EPS_BC_H", "2e-4"))
PULSE_T_SEC = float(os.environ.get("V13_PULSE_T_SEC", "1500"))
PULSE_SIGMA_SEC = float(os.environ.get("V13_PULSE_SIGMA_SEC", "3.0"))

def inlet_h_star(t_col):
    if PERT_MODE != "ic_pulse":
        return torch.full_like(t_col, h_in)
    t_sec = t_col*K_TIME + 2.0
    pulse = EPS_BC_H*torch.exp(-0.5*((t_sec-PULSE_T_SEC)/PULSE_SIGMA_SEC)**2)
    return h_in + pulse

def fields_particles(model, t_col):
    """поля сети в частицах для набора моментов t_col (Nt,1): возвращает G,h (Nt,N_P) и их ∂/∂t автоградом"""
    Nt = t_col.shape[0]
    Z = zp_t.reshape(1, -1).expand(Nt, N_P).reshape(-1, 1)
    T = t_col.reshape(-1, 1).repeat_interleave(N_P, dim=0).clone().requires_grad_(True)
    G_hat, h_hat, _ = model(Z, T)
    hin = inlet_h_star(t_col).repeat_interleave(N_P, dim=0); G = case_fv.G0_star * G_hat
    if H_PARAM == "cellavg":
        # Particle values are FV cell averages. The inlet Dirichlet value enters only
        # through the boundary flux; do not force the first cell average to approach
        # h_in as z->0.
        hh = hin + case_fv.nspc * h_hat
    else:
        hh = hin + case_fv.nspc * Z * h_hat
    G_t, h_t = d(G, T), d(hh, T)
    M = lambda x: x.reshape(Nt, N_P)
    return M(G), M(hh), M(G_t), M(h_t)

def lsfvp_residuals(model, t_col):
    """лосс (29) для трёх балансов на CV вокруг частиц; потоки на гранях — Type-B МНК (центральная или наветренная)"""
    G, hh, G_t, h_t = fields_particles(model, t_col)
    rho = rho_of(hh)
    if EOS_MODE == "linear_corr":
        # Original v13 path, retained as ablation control.
        eps = 1e-3; chi = (rho_of(hh + eps) - rho_of(hh - eps)) / (2 * eps)
    else:
        # Exact derivative of the same cubic torch spline used for rho.
        chi = torch.autograd.grad(rho.sum(), hh, create_graph=True, retain_graph=True)[0]
    rho_t = chi * h_t
    NQ = physics.NQ_prime(t_col.reshape(-1, 1)).reshape(-1, 1)                      # (Nt,1) -> бродкаст по частицам
    # --- грани: знак расхода (центральная реконструкция G для выбора донора), потоки ---
    G_f_c = (A_C @ G.T).T                                                            # (Nt, N_P+1)
    sgn = G_f_c
    G_f = (torch.where(sgn >= 0, (A_L @ G.T).T, (A_R @ G.T).T) if UPWIND else G_f_c)
    Gh_f = (torch.where(sgn >= 0, (A_L @ (G*hh).T).T, (A_R @ (G*hh).T).T) if UPWIND else (A_C @ (G*hh).T).T)
    # входная грань z=0: приток задан жёстко (h_in, G на входе = реконструкция), выходная — как есть
    hin_face = inlet_h_star(t_col); Gh_f = torch.cat([G_f[:, :1] * hin_face, Gh_f[:, 1:]], 1)
    # --- интегральные балансы по CV (масса, энергия) — деление на |V_i| как в (29) ---
    R_mass = rho_t + (G_f[:, 1:] - G_f[:, :-1]) / Vi_t.T
    R_en = (rho * h_t + hh * rho_t) + (Gh_f[:, 1:] - Gh_f[:, :-1]) / Vi_t.T - NQ
    # --- импульс: интегральный по каналу (TempaFV): d/dt ∫G dz = Δπ* − dpc ---
    IG_t = (G_t * Vi_t.T).sum(1)
    Gin, Gout, rout = G_f[:, 0], G_f[:, -1], rho[:, -1]
    dpc = ((rho / case_fv.Fr) * Vi_t.T).sum(1) + (Lambda_dyn(G, hh) * G * G.abs() / rho * Vi_t.T).sum(1)           + 0.5 * case_fv.kin * Gin * Gin.abs() / rho_of(hin_face).reshape(-1) + 0.5 * case_fv.kout * Gout * Gout.abs() / rout
    R_mom = IG_t - (case_fv.dpi_star - dpc)
    return R_mass / case_fv.mass_scale, R_en / case_fv.energy_scale, R_mom / case_fv.dpi_star, dict(G=G, h=hh, Gin=Gin, Gout=Gout)

W_MASS, W_EN, W_MOM = 2.0, 0.5, 20.0
def lsfvp_loss(model, t_col):
    R_mass, R_en, R_mom, aux = lsfvp_residuals(model, t_col)
    L_mass, L_en, L_mom = (R_mass**2).mean(), (R_en**2).mean(), (R_mom**2).mean()
    return W_MASS*L_mass + W_EN*L_en + W_MOM*L_mom, dict(mass=L_mass, energy=L_en, mom=L_mom), aux


# ===== CELL 29 =====
class ParticleField(nn.Module):
    """значения полей в частицах как параметры + BE-производные по времени от состояния_n (для точного солвера лосса)"""
    def __init__(self, G_n, h_n, dt):
        super().__init__(); self.G = nn.Parameter(G_n.clone()); self.h = nn.Parameter(h_n.clone()); self.G_n, self.h_n, self.dt = G_n, h_n, dt
    def forward(self, Z, T):        # интерфейс model(z,t): значения в частицах (Z совпадает с zp_t по построению fields_particles)
        return (self.G / case_fv.G0_star).reshape(-1, 1), ((self.h - h_in) / (case_fv.nspc * zp_t.reshape(-1))).reshape(-1, 1), None

def exact_step_loss(pf):
    """копия lsfvp_residuals с BE-производными: (u_{n+1}-u_n)/dt вместо автограда"""
    G, hh = pf.G.reshape(1, -1), pf.h.reshape(1, -1)
    rho = rho_of(hh); rho_n = rho_of(pf.h_n.reshape(1, -1))
    rho_t = (rho - rho_n) / pf.dt; h_t = (hh - pf.h_n.reshape(1, -1)) / pf.dt; G_t = (G - pf.G_n.reshape(1, -1)) / pf.dt
    NQ = physics.NQ_prime(torch.tensor([[pf.t1]], device=device, dtype=dtype))
    G_f_c = (A_C @ G.T).T; sgn = G_f_c
    G_f = (torch.where(sgn >= 0, (A_L @ G.T).T, (A_R @ G.T).T) if UPWIND else G_f_c)
    Gh_f = (torch.where(sgn >= 0, (A_L @ (G*hh).T).T, (A_R @ (G*hh).T).T) if UPWIND else (A_C @ (G*hh).T).T)
    Gh_f = torch.cat([G_f[:, :1] * h_in, Gh_f[:, 1:]], 1)
    R_mass = rho_t + (G_f[:, 1:] - G_f[:, :-1]) / Vi_t.T
    R_en = (rho * h_t + hh * rho_t) + (Gh_f[:, 1:] - Gh_f[:, :-1]) / Vi_t.T - NQ
    IG_t = (G_t * Vi_t.T).sum(1); Gin, Gout, rout = G_f[:, 0], G_f[:, -1], rho[:, -1]
    dpc = ((rho / case_fv.Fr) * Vi_t.T).sum(1) + (Lambda_dyn(G, hh) * G * G.abs() / rho * Vi_t.T).sum(1) \
          + 0.5 * case_fv.kin * Gin * Gin.abs() / rho_in + 0.5 * case_fv.kout * Gout * Gout.abs() / rout
    R_mom = IG_t - (case_fv.dpi_star - dpc)
    return W_MASS*(R_mass/case_fv.mass_scale).pow(2).mean() + W_EN*(R_en/case_fv.energy_scale).pow(2).mean() + W_MOM*(R_mom/case_fv.dpi_star).pow(2).mean(), float(Gin.reshape(-1)[0])

def exact_march(t0_s=1400.0, t_end_s=2100.0, dt_s=0.1, iters=150):
    """марш точного солвера лосса от состояния явного TempaFV при t0_s (интерполяция 60 ячеек -> частицы)"""
    ref = fv.run(T=(t_end_s - 2.0) / K_TIME, dt_sec=0.004, rec_dt_sec=0.1, n_snap=800)
    j = int(np.argmin(np.abs(ref["tsnap"] * K_TIME + 2.0 - t0_s)))
    zc60 = (np.arange(60) + 0.5) / 60
    h_n = torch.tensor(np.interp(z_p, zc60, ref["hsnap"][j]), dtype=dtype, device=device)
    k = int(np.argmin(np.abs(ref["t_sec"] - t0_s))); G_n = torch.full((N_P,), float(ref["Gin"][k]), dtype=dtype, device=device)
    t = float(ref["tsnap"][j]); dt = dt_s / K_TIME; out = {"t": [], "Gin": [], "loss": []}
    while t * K_TIME + 2.0 < t_end_s:
        pf = ParticleField(G_n, h_n, dt).to(device); pf.t1 = t + dt
        opt = torch.optim.LBFGS(pf.parameters(), max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)
        def closure():
            opt.zero_grad(); L, _ = exact_step_loss(pf); L.backward(); return L
        opt.step(closure)
        with torch.no_grad(): L, gin = exact_step_loss(pf)
        G_n, h_n = pf.G.detach().clone(), pf.h.detach().clone(); t += dt
        out["t"].append(t * K_TIME + 2.0); out["Gin"].append(gin * K_FLOW); out["loss"].append(float(L))
    return {k: np.array(v) for k, v in out.items()}, ref

# === ШАГ 0 (точный солвер лосса без сети) — ОТКЛЮЧЁН по решению пользователя: главное — сеть.
# Для проверки допустимости лосса вручную: RUN_STEP0=True (dt=0.25 s, 100 ит, ~20 мин на режим).
RUN_STEP0 = False
if RUN_STEP0:
    for UPWIND in (True, False):
        ex, ref0 = exact_march(dt_s=0.25, iters=100)
        print(f"UPWIND={UPWIND}: медиана лосса {np.median(ex['loss']):.1e}, размах 1820-2000 s: {np.ptp(ex['Gin'][(ex['t']>1820)&(ex['t']<2000)]):.4f} kg/s")
    UPWIND = True
print("шаг 0 отключён (RUN_STEP0=False); обучение сети — на наветренном лоссе (UPWIND=True)")



# ===== STRICT TANH CAUSAL PERTURBATION EXPERIMENT =====
# One physics setup (exact v13 upwind-LSFVP), local short windows, deterministic
# collocation, hard state continuity, and ONE enthalpy perturbation injection.
# No SIREN/Fourier features, no periodic forcing, no repeated noise.
from scipy.optimize import brentq
from scipy.signal import butter, filtfilt, hilbert, savgol_filter

START_SEC=float(os.environ.get('V13_TANH_START','1650'))
PERT_SEC=float(os.environ.get('V13_TANH_PERT','1720'))
END_SEC=float(os.environ.get('V13_TANH_END','1980'))
SLAB_SEC=float(os.environ.get('V13_TANH_SLAB','10'))
EPS=float(os.environ.get('V13_TANH_EPS','0.001'))
STEPS=int(os.environ.get('V13_TANH_STEPS','180'))
NT=int(os.environ.get('V13_TANH_NT','24'))
LR=float(os.environ.get('V13_TANH_LR','4e-4'))
WIDTH=int(os.environ.get('V13_TANH_WIDTH','64'))
DEPTH=int(os.environ.get('V13_TANH_DEPTH','4'))
SEED=int(os.environ.get('V13_TANH_SEED','17'))
ACT=os.environ.get('V13_ACT','tanh').lower()
torch.manual_seed(SEED); np.random.seed(SEED)
print(f'STRICT {ACT.upper()}: {START_SEC:.0f}..{END_SEC:.0f}s, perturb once at {PERT_SEC:.0f}s, eps={EPS:g}, slab={SLAB_SEC:g}s, steps={STEPS}', flush=True)

# Physics-only quasi-steady initial state at START_SEC. No TEMPA state labels.
def quasi_state_at(sec):
    ts=(sec-2.0)/K_TIME
    nq=float(physics.NQ_prime(torch.tensor([[ts]],device=device,dtype=dtype)).reshape(()))
    def qstate(g):
        if H_PARAM == "cellavg":
            # Exact steady profile for first-order donor FV fluxes:
            # G(h_i-h_{i-1})/V_i = NQ, with boundary face h_{-1}=h_in.
            hq = h_in + (nq/g)*torch.cumsum(Vi_t.reshape(-1), dim=0)
        else:
            hq=h_in+(nq/g)*zp_t.reshape(-1)
        rq=rho_of(hq); Gq=torch.full_like(hq,float(g)); rout=rq[-1]
        dpc=((rq/case_fv.Fr)*Vi_t.reshape(-1)).sum() \
            +(Lambda_dyn(Gq,hq)*Gq*Gq.abs()/rq*Vi_t.reshape(-1)).sum() \
            +0.5*case_fv.kin*g*abs(g)/rho_in \
            +0.5*case_fv.kout*g*abs(g)/rout
        return hq,float(dpc)
    g=brentq(lambda x:qstate(x)[1]-case_fv.dpi_star,.2,6.0)
    return torch.full((N_P,),g,device=device,dtype=dtype), qstate(g)[0].detach()

Gprev,Hprev=quasi_state_at(START_SEC)
print('initial quasi-state mdot=%.7f kg/s h*out=%.5f'%(float(Gprev[0]*K_FLOW),float(Hprev[-1])), flush=True)

class CausalTanhSlab(nn.Module):
    def __init__(self,a_sec,b_sec,Ginit,Hinit,width=64,depth=4):
        super().__init__(); self.a=(a_sec-2.0)/K_TIME; self.b=(b_sec-2.0)/K_TIME
        zn=torch.cat([torch.zeros(1,device=device,dtype=dtype),zp_t.reshape(-1),torch.ones(1,device=device,dtype=dtype)])
        gn=torch.cat([Ginit[:1],Ginit,Ginit[-1:]])
        hn=torch.cat([torch.tensor([h_in],device=device,dtype=dtype),Hinit,Hinit[-1:]])
        self.register_buffer('zn',zn); self.register_buffer('gn',gn); self.register_buffer('hn',hn)
        layers=[]
        for k in range(depth):
            layers += [nn.Linear(2 if k==0 else width,width), (nn.Tanh() if ACT=='tanh' else nn.SiLU())]
        self.net=nn.Sequential(*layers); self.head=nn.Linear(width,3)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        # small initial correction; hard IC carries the actual state
        with torch.no_grad():
            self.head.weight.mul_(0.05); self.head.bias.zero_()
    def interp(self,z,v):
        x=z.reshape(-1)
        idx=torch.searchsorted(self.zn,x.detach(),right=True).clamp(1,self.zn.numel()-1)
        x0=self.zn[idx-1]; x1=self.zn[idx]; w=(x-x0)/(x1-x0+1e-12)
        return ((1-w)*v[idx-1]+w*v[idx]).reshape(-1,1)
    def forward(self,z,t):
        # local coordinate only; no sinusoidal/Fourier features
        tau=(t-self.a)/(self.b-self.a)
        x=torch.cat([2*z-1,2*tau-1],1)
        raw=self.head(self.net(x))
        # hard state at left edge. s=tau makes correction exactly zero at t=a.
        s=tau
        Gb=self.interp(z,self.gn); Hb=self.interp(z,self.hn)
        Ghat=Gb/case_fv.G0_star + s*raw[:,0:1]
        if H_PARAM == "cellavg":
            hbase=(Hb-h_in)/case_fv.nspc
            hhat=hbase+s*raw[:,1:2]
        else:
            zsafe=torch.clamp(z,min=1e-6)
            hbase=(Hb-h_in)/(case_fv.nspc*zsafe)
            hbase=torch.where(z>1e-7,hbase,torch.zeros_like(hbase))
            hhat=hbase+s*raw[:,1:2]
        return Ghat,hhat,raw[:,2:3]

def copy_trainable(dst,src_state):
    if src_state is None: return
    own=dst.state_dict()
    for k,v in src_state.items():
        if k.startswith('net.') or k.startswith('head.'):
            if k in own and own[k].shape==v.shape: own[k].copy_(v.to(own[k].device,own[k].dtype))
    dst.load_state_dict(own)

def fixed_times(a,b,n):
    aa=(a-2.0)/K_TIME; bb=(b-2.0)/K_TIME
    # include endpoints and midpoints. No optimizer-time stochastic forcing.
    return torch.linspace(aa,bb,n,device=device,dtype=dtype).reshape(-1,1)

Trec=[]; Grec=[]; stats=[]; state_prev=None; sec=START_SEC; slabno=0; injected=False
# also record spatial perturbation norm at each endpoint
endpoint=[]
while sec<END_SEC-1e-9:
    # Inject once exactly at the requested physical time, before solving next slab.
    if (not injected) and abs(sec-PERT_SEC)<1e-8:
        Hprev=(Hprev + EPS*torch.sin(math.pi*zp_t.reshape(-1))).detach()
        injected=True
        print('*** single perturbation injected at %.1fs: max |dh*|=%.3g'%(sec,EPS),flush=True)
    slabno+=1; nxt=min(sec+SLAB_SEC,END_SEC)
    model=CausalTanhSlab(sec,nxt,Gprev,Hprev,WIDTH,DEPTH).to(device=device,dtype=dtype)
    copy_trainable(model,state_prev)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    tc=fixed_times(sec,nxt,NT)
    best=1e99; bestsd=None; tw=time.time()
    for it in range(1,STEPS+1):
        opt.zero_grad(set_to_none=True)
        L,parts,_=lsfvp_loss(model,tc)
        L.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        lv=float(L.detach())
        if np.isfinite(lv) and lv<best:
            best=lv; bestsd={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if bestsd is None: raise RuntimeError('training diverged')
    model.load_state_dict(bestsd)
    # deterministic validation grid
    tv=fixed_times(sec,nxt,max(48,2*NT)); Le,pe,_=lsfvp_loss(model,tv)
    if os.environ.get("V13_ENERGY_DIAG", "0") == "1":
        rm_diag,re_diag,rp_diag,_ = lsfvp_residuals(model,tv)
        et = (re_diag**2).mean(dim=1).detach().cpu().numpy()
        ez = (re_diag**2).mean(dim=0).detach().cpu().numpy()
        print("ENERGY_DIAG time_mse min/med/max", float(et.min()), float(np.median(et)), float(et.max()), flush=True)
        print("ENERGY_DIAG worst time indices", np.argsort(et)[-5:].tolist(), et[np.argsort(et)[-5:]].tolist(), flush=True)
        print("ENERGY_DIAG cell_mse min/med/max", float(ez.min()), float(np.median(ez)), float(ez.max()), flush=True)
        print("ENERGY_DIAG worst cells", np.argsort(ez)[-8:].tolist(), ez[np.argsort(ez)[-8:]].tolist(), flush=True)
        np.savez(f"/mnt/data/energy_diag_{EOS_MODE}.npz", t=tv.detach().cpu().numpy(), energy=re_diag.detach().cpu().numpy(), mass=rm_diag.detach().cpu().numpy(), mom=rp_diag.detach().cpu().numpy(), et=et, ez=ez)
    # dense inlet trace and endpoint state
    with torch.no_grad():
        ttsec=np.arange(sec,nxt+1e-10,0.05); vals=[]
        for j in range(0,len(ttsec),1024):
            x=ttsec[j:j+1024]; tt=torch.tensor((x-2.0)/K_TIME,device=device,dtype=dtype).reshape(-1,1)
            zz=torch.zeros_like(tt); gh,_,_=model(zz,tt)
            vals.append((case_fv.G0_star*gh*K_FLOW).cpu().numpy().ravel())
        Trec.extend(ttsec.tolist()); Grec.extend(np.concatenate(vals).tolist())
        te=torch.full((N_P,1),(nxt-2.0)/K_TIME,device=device,dtype=dtype)
        gh,hhhat,_=model(zp_t,te)
        Gnext=(case_fv.G0_star*gh).reshape(-1).detach()
        if H_PARAM == "cellavg":
            Hnext=(h_in+case_fv.nspc*hhhat).reshape(-1).detach()
        else:
            Hnext=(h_in+case_fv.nspc*zp_t*hhhat).reshape(-1).detach()
    # warm-start trainable weights, but base state is the physical endpoint
    state_prev={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.startswith('net.') or k.startswith('head.')}
    # endpoint change relative to a quasi-steady profile with same instantaneous power and mean G
    endpoint.append((nxt,float(Gnext[0]*K_FLOW),float(Hnext[-1]),float(torch.linalg.vector_norm(Hnext-Hprev))))
    stats.append((sec,nxt,float(Le),float(pe['mass']),float(pe['energy']),float(pe['mom']),best))
    if slabno%5==0 or sec<PERT_SEC+20 or abs(sec-PERT_SEC)<1e-8:
        print('TSLAB %02d %.0f-%.0f eval=%.3e mass=%.1e en=%.1e mom=%.1e mdot=%.6f dt=%.1fs'%(
            slabno,sec,nxt,float(Le),float(pe['mass']),float(pe['energy']),float(pe['mom']),float(Gnext[0]*K_FLOW),time.time()-tw),flush=True)
    Gprev,Hprev=Gnext,Hnext; sec=nxt

if not injected: raise RuntimeError('perturbation time did not coincide with slab boundary')
if os.environ.get("V13_ENERGY_ONLY", "0") == "1":
    print("ENERGY_ONLY_DONE", EOS_MODE, stats[-1] if stats else None, flush=True)
    raise SystemExit(0)

t=np.asarray(Trec); g=np.asarray(Grec); keep=np.r_[True,np.diff(t)>1e-8]; t=t[keep]; g=g[keep]
# Smooth branch estimate and broad oscillatory band. Do not lock to the known 5.63 s period.
dt=float(np.median(np.diff(t))); fs=1/dt
# low-frequency trend via Savitzky-Golay, ~31 s window
wl=int(round(31.0/dt)); wl += (wl+1)%2
trend=savgol_filter(g,wl,3,mode='interp')
res=g-trend
# periods 2.5--15 s
bb,aa=butter(3,[1/15/(fs/2),1/2.5/(fs/2)],btype='band')
band=filtfilt(bb,aa,res)
env=np.abs(hilbert(band))
# 20-s RMS and log-envelope growth-rate estimate
centers=np.arange(START_SEC+10,END_SEC-10+1e-9,5.0); rms=[]
for c in centers:
    m=(t>=c-10)&(t<=c+10); rms.append(float(np.sqrt(np.mean(band[m]**2))))
rms=np.asarray(rms)
# local slope d log(A)/dt over 40-s windows; robust floor from pre-perturbation noise
floor=max(np.median(rms[centers<PERT_SEC])*0.5 if np.any(centers<PERT_SEC) else 1e-12,1e-12)
logA=np.log(np.maximum(rms,floor)); growth=[]
for i,c in enumerate(centers):
    m=np.abs(centers-c)<=20
    if m.sum()>=5: growth.append(np.polyfit(centers[m],logA[m],1)[0])
    else: growth.append(np.nan)
growth=np.asarray(growth)

# dominant period in 40-s windows using FFT of detrended residual
periods=[]
for c in centers:
    m=(t>=c-20)&(t<=c+20); yy=res[m]
    if len(yy)<20: periods.append(np.nan); continue
    fr=np.fft.rfftfreq(len(yy),dt); sp=np.abs(np.fft.rfft(yy-np.mean(yy)))
    q=(fr>=1/15)&(fr<=1/2.5)
    if not q.any(): periods.append(np.nan); continue
    fq=fr[q][np.argmax(sp[q])]; periods.append(1/fq)
periods=np.asarray(periods)

np.savez('/mnt/data/v13_tanh_causal_eps%g.npz'%EPS,t=t,gin=g,trend=trend,band=band,env=env,centers=centers,rms=rms,growth=growth,periods=periods,stats=np.asarray(stats),endpoint=np.asarray(endpoint))

fig,ax=plt.subplots(figsize=(12,4.2)); ax.plot(t,g,lw=1.0,label='PINN inlet flow'); ax.plot(t,trend,lw=1.4,label='smooth branch estimate'); ax.axvline(PERT_SEC,ls='--',lw=1,label='single perturbation'); ax.set_xlabel('time [s]'); ax.set_ylabel('inlet mass flow [kg/s]'); ax.set_title('v13 tanh causal transient, eps=%g'%EPS); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig('/mnt/data/v13_tanh_causal_eps%g.png'%EPS,dpi=170); plt.close(fig)
fig,ax=plt.subplots(figsize=(12,4.2)); ax.plot(t,band,lw=.7,label='2.5-15 s component'); ax.plot(centers,rms,lw=1.6,label='20 s RMS'); ax.axvline(PERT_SEC,ls='--',lw=1); ax.set_xlabel('time [s]'); ax.set_ylabel('oscillatory component [kg/s]'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig('/mnt/data/v13_tanh_causal_band_eps%g.png'%EPS,dpi=170); plt.close(fig)
fig,ax=plt.subplots(figsize=(12,4.2)); ax.plot(centers,growth,lw=1.3,label='d ln(A)/dt'); ax.axhline(0,lw=1); ax.axvline(PERT_SEC,ls='--',lw=1); ax.set_xlabel('time [s]'); ax.set_ylabel('local growth rate [1/s]'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig('/mnt/data/v13_tanh_causal_growth_eps%g.png'%EPS,dpi=170); plt.close(fig)

# concise diagnostics
print('PRE_RMS median',float(np.median(rms[centers<PERT_SEC])) if np.any(centers<PERT_SEC) else np.nan,flush=True)
for a0,b0 in [(PERT_SEC,PERT_SEC+40),(PERT_SEC+40,PERT_SEC+80),(1800,1840),(1840,1880),(1880,1920),(1920,1960),(1960,END_SEC)]:
    m=(centers>=a0)&(centers<b0)
    if m.any():
        print('DIAG %.0f-%.0f rms=%.3e growth=%.3e period=%.3f'%(a0,b0,float(np.median(rms[m])),float(np.nanmedian(growth[m])),float(np.nanmedian(periods[m]))),flush=True)
print('DONE eps',EPS,flush=True)
