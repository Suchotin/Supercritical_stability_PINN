"""Shared conservative momentum balance for the v13 cold PINN and its LM path.

All arguments use the original v13 nondimensionalization. Pressure is scaled by
rho_pc*w0**2, so the boundary momentum flux has coefficient 1, not 1/2.
Ambrosini (2011), Ann. Nucl. Energy 38, Eq. (8), DOI 10.1016/j.anucene.2010.09.008.
Large-plenum pressure boundaries: IAEA-TECDOC-1746, printed pp. 419, 473.
Specified Kin/Kout are irreversible; reversible corrections are +1/-1.
Candidate inlet-backflow extension: donor density, signed irreversible loss;
K_reverse=K_forward is an explicit assumption, not a recovered TEMPA input.
Outlet backflow requires a downstream reservoir state and is rejected.
Reverse internal flow uses conservative signed donor flux splitting.
"""
from pathlib import Path
import os
import torch

PHYSICS_ID = 'v13_full_momentum_plena_iapws95_25mpa_20260929_v1_K20_N2p5_inlet_backflow_v2_signed_donor'


def convective_pressure_drop(gin, gout, rho_in, rho_out):
    """Integral of d(G**2/rho)/dz; it does not vanish by telescoping."""
    return gout.square() / rho_out - gin.square() / rho_in


def pressure_terms(g, rho, lam, volumes, gin, gout, rho_in, fr, kin, kout):
    # Boundary fluid comes from the reservoir on inflow and cell 0 on outflow.
    rho_in = torch.where(gin >= 0, torch.as_tensor(rho_in, device=gin.device, dtype=gin.dtype), rho[:, 0])
    terms = {
        'gravity': (rho / fr * volumes).sum(1),
        'friction': (lam * g * g.abs() / rho * volumes).sum(1),
        'local_in': .5 * kin * gin * gin.abs() / rho_in,
        'local_out': .5 * kout * gout * gout.abs() / rho[:, -1],
        'convection': convective_pressure_drop(gin, gout, rho_in, rho[:, -1]),
        'reversible_in': .5 * gin.square() / rho_in,
        'reversible_out': -.5 * gout.square() / rho[:, -1],
    }
    terms['total'] = sum(terms.values())
    return terms


def transport_face_fluxes(g, h, gin, h_in, central, left, right, upwind):
    """Conservative signed donor split at faces touching reverse flow.

    At nonnegative donors retain the exact legacy operation order. At a
    reverse/mixed face, mass flux is G_L^+ + G_R^- and enthalpy flux is
    (G h)_L^+ + (G h)_R^-. These are shared face fluxes, not extra sources.
    The split is continuous at G=0 and agrees with the one-sided donor for
    uniform-sign flow. Intended for the existing P_CONV=0 donor matrices.
    """
    gc = (central @ g.T).T
    if upwind:
        gl, gr = (left @ g.T).T, (right @ g.T).T
        legacy_g = torch.where(gc >= 0, gl, gr)
        legacy_h = torch.where(gc >= 0, (left @ (g*h).T).T, (right @ (g*h).T).T)
        gp, gm = g.clamp_min(0), g.clamp_max(0)
        split_g = (left @ gp.T).T + (right @ gm.T).T
        split_h = (left @ (gp*h).T).T + (right @ (gm*h).T).T
        reverse_donor = (gl < 0) | (gr < 0)
        gf = torch.where(reverse_donor, split_g, legacy_g)
        gh = torch.where(reverse_donor, split_h, legacy_h)
    else:
        gf, gh = gc, (central @ (g*h).T).T
    gin = gin.reshape(-1, 1)
    gh_in = torch.where(gin >= 0, gin*h_in, gin*h[:, :1])
    return torch.cat([gin, gf[:, 1:]], 1), torch.cat([gh_in, gh[:, 1:]], 1)

def assert_checkpoint_physics(checkpoint):
    if (checkpoint.get('physics_id') != PHYSICS_ID or
            checkpoint.get('momentum_flux_coefficient') != 1.0):
        raise ValueError('Checkpoint uses different/legacy momentum physics; start from cold state in a new output directory')


def save_physics_checkpoint(value, path):
    """Versioned atomic replacement; never relabel an old accepted trajectory."""
    value = dict(value, physics_id=PHYSICS_ID, momentum_flux_coefficient=1.0)
    path = Path(path)
    tmp = path.with_name(path.name + '.writing')
    with tmp.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def boundary_audit(ns, aux):
    """Permit inlet outflow, while keeping unsupported flow patterns explicit."""
    g, gin, gout = aux['G'], aux['Gin'], aux['Gout']
    gl, gr = (ns['A_L'] @ g.T).T, (ns['A_R'] @ g.T).T
    split_faces = ((gl < 0) | (gr < 0))[:, 1:-1]
    outlet_ok = bool((gout >= 0).all())
    density_ok = bool((aux['rho'] > 0).all())
    reasons = []
    if not outlet_ok:
        reasons.append('outlet_backflow_requires_reservoir_state')
    if not density_ok:
        reasons.append('nonpositive_density')
    scale = ns['K_FLOW']
    return dict(boundary_flow_supported=outlet_ok and density_ok,
                boundary_rejection_reasons=reasons,
                inlet_backflow=bool((gin < 0).any()),
                min_inlet_flow_kg_s=float(gin.min().detach())*scale,
                min_outlet_flow_kg_s=float(gout.min().detach())*scale,
                min_cell_flow_kg_s=float(g.min().detach())*scale,
                internal_signed_split_faces=int(split_faces.sum()),
                boundary_model='inlet_backflow_signed_donor_v2')
