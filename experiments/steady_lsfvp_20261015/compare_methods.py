"""Controlled stationary donor-PINN versus full Type-B reconstruction.

Same network, seeds, nodes, loss scales, optimizer and midpoint pressure
quadrature. The existing donor transport operator is imported unchanged.
Reference profiles are used ONLY in checks and post-training evaluation.
This isolates spatial/residual schemes, not production transient networks.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reference import build_context
from train import type_b

HERE = Path(__file__).resolve().parent


class Net(nn.Module):
    def __init__(self, h_in):
        super().__init__()
        layers, d = [], 1
        for _ in range(4):
            layers.extend([nn.Linear(d, 60), nn.SiLU()]); d = 60
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers).double()
        self.h_in = h_in

    def forward(self, z):
        x = self.net(2*z.reshape(-1, 1)-1)
        # h(0) is not constrained: inlet enthalpy enters the boundary flux.
        return 1+x[:, 0], self.h_in+x[:, 1]


class Experiment:
    def __init__(self, ctx, method):
        self.ctx, self.method = ctx, method
        self.n = ctx.system.n
        self.z = ctx.ns['zp_t'].reshape(-1)
        self.v = ctx.system.v.reshape(-1)
        self.w = torch.ones_like(self.z)/self.n
        edges = np.linspace(0, 1, self.n+1)
        self.faces = np.column_stack([edges[:-1], edges[1:]])
        W, self.checks = type_b(self.z.numpy(), self.faces, 1/self.n)
        self.W = ctx.tensor(W)
        assert np.allclose(self.z.numpy(), (np.arange(self.n)+.5)/self.n)
        assert np.allclose(self.v.numpy(), 1/self.n)

    def transport(self, g, h, gin):
        if self.method == 'donor':
            ns = self.ctx.ns
            gf, ef = self.ctx.system.transport(
                g[None], h[None], gin.reshape(1, 1), self.ctx.h_in,
                ns['A_C'], ns['A_L'], ns['A_R'], ns['UPWIND'])
            return torch.stack([gf[0, :-1], gf[0, 1:]], 1), torch.stack([ef[0, :-1], ef[0, 1:]], 1)
        gf = (self.W@g).reshape(-1, 2)
        hf = (self.W@h).reshape(-1, 2)
        gf = torch.cat([gin.reshape(1), gf.flatten()[1:]]).reshape(-1, 2)
        hf = torch.cat([self.ctx.tensor([self.ctx.h_in]), hf.flatten()[1:]]).reshape(-1, 2)
        return gf, gf*hf

    def fields(self, model):
        g, h = model(self.z)
        gin = model(self.ctx.tensor([0.]))[0][0]
        gf, ef = self.transport(g, h, gin)
        gout, hout = gf[-1, 1], ef[-1, 1]/gf[-1, 1]
        return g, h, gin, gf, ef, gout, hout

    def residuals(self, g, h, gin, gf, ef, gout, hout):
        rm = (gf[:, 1]-gf[:, 0])/self.v
        re = ((ef[:, 1]-ef[:, 0])/self.v-self.ctx.q)/self.ctx.q
        dp = self.ctx.pressure(g, h, gin, gout, hout, self.w)
        rp = dp/self.ctx.c.dpi_star-1
        return rm, re, rp

    def loss(self, model):
        fields = self.fields(model)
        g, h, gin, gf, ef, gout, hout = fields
        rm, re, rp = self.residuals(*fields)
        lo, hi = self.ctx.system.h_lo, self.ctx.system.h_hi
        h_all = torch.cat([h, hout.reshape(1)])
        bounds = (torch.relu(lo-h_all).square().mean()
                  + torch.relu(h_all-hi).square().mean()
                  + torch.relu(.05-gf).square().mean())
        terms = torch.stack([rm.square().mean(), re.square().mean(), rp.square(), bounds])
        return terms[:3].sum()+100*terms[3], terms

    def evaluate(self, model, ref, discrete):
        ctx = self.ctx
        with torch.no_grad():
            fields = self.fields(model)
            g, h, gin, gf, ef, gout, hout = fields
            loss, terms = self.loss(model)
            rm, re, rp = self.residuals(*fields)
            gs = ref['continuous']['g_star']; rise = ctx.q/gs
            hs = ctx.h_in+rise*self.z
            prefix = '' if self.method == 'donor' else 'central_'
            gd, hd = ctx.tensor(discrete[prefix+'G_star']), ctx.tensor(discrete[prefix+'h_star'])
            def metrics(a, b, scale):
                e = (a-b)/scale
                return dict(rms=float(e.square().mean().sqrt()), max=float(e.abs().max()), mean=float(e.mean()))
            hscale = ctx.c.Cp_pc/ctx.c.beta_pc
            hp_in, hp_out = ctx.c.h_pc+ctx.h_in*hscale, ctx.c.h_pc+hout*hscale
            physical_energy_W = ctx.system.kflow*(gout*hp_out-gin*hp_in)-ctx.power_W
            result = dict(
                loss=float(loss), loss_terms=terms.tolist(),
                error_to_continuous=dict(G=metrics(g, gs, gs), h_over_rise=metrics(h, hs, rise)),
                error_to_discrete=dict(G=metrics(g, gd, gs), h_over_rise=metrics(h, hd, rise)),
                residual_rms=dict(mass=float(rm.square().mean().sqrt()), energy=float(re.square().mean().sqrt()), momentum=float(rp.abs())),
                flow_mean_kg_s=float(g.mean())*ctx.system.kflow,
                mass_global_relative=float((gout-gin)/gs),
                energy_global_relative=float(physical_energy_W/ctx.power_W),
                energy_global_W=float(physical_energy_W),
                shifted_energy_global_relative=float((ef[-1, 1]-ef[0, 0]-ctx.q)/ctx.q),
                min_G_star=float(gf.min()), min_h_star=float(h.min()), max_h_star=float(h.max()),
                outlet_h_star=float(hout), admissibility_penalty=float(terms[3]),
                max_internal_mass_flux_mismatch=float((gf[:-1, 1]-gf[1:, 0]).abs().max()),
                max_internal_energy_flux_mismatch=float((ef[:-1, 1]-ef[1:, 0]).abs().max()))
            arrays = dict(z_star=self.z.numpy(), G_star=g.numpy(), h_star=h.numpy(),
                          mass_flux=gf.numpy(), enthalpy_flux=ef.numpy(),
                          Gin_star=gin.numpy(), hout_star=hout.numpy(),
                          G_reference=np.full(self.n, gs), h_reference=hs.numpy(),
                          G_discrete=gd.numpy(), h_discrete=hd.numpy())
        return result, arrays


def checks(ctx, reference, discrete):
    out = {}
    for method, prefix in [('donor', ''), ('mls', 'central_')]:
        exp = Experiment(ctx, method)
        g, h, gin = [ctx.tensor(discrete[prefix+k]) for k in ['G_star', 'h_star', 'Gin_star']]
        gf, ef = exp.transport(g, h, gin)
        gout, hout = gf[-1, 1], ef[-1, 1]/gf[-1, 1]
        rm, re, rp = exp.residuals(g, h, gin, gf, ef, gout, hout)
        vals = dict(mass=float(rm.abs().max()), energy=float(re.abs().max()), momentum=float(rp.abs()), **exp.checks)
        assert max(vals[x] for x in ['mass', 'energy', 'momentum']) < 1e-9, vals
        out[method] = vals
    return out


def run(ctx, ref, discrete, method, seed, steps, out, polish):
    torch.manual_seed(seed)
    net = Net(ctx.h_in)
    exp = Experiment(ctx, method)
    run_dir = out/f'{method}_seed{seed}'
    run_dir.mkdir(parents=True, exist_ok=False)
    initial_hash = hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in net.state_dict().values())).hexdigest()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    history, best, best_state, best_step = [], float('inf'), None, None
    start = time.perf_counter()
    for i in range(steps+1):
        opt.zero_grad(set_to_none=True)
        loss, terms = exp.loss(net)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss {method} seed{seed} at {i}')
        if i%50 == 0 or i == steps:
            value = float(loss.detach())
            history.append(dict(step=i, loss=value, terms=terms.detach().tolist()))
            if value < best:
                best, best_step, best_state = value, i, copy.deepcopy(net.state_dict())
        if i%2500 == 0 or i == steps:
            print(json.dumps(dict(method=method, seed=seed, step=i, loss=float(loss.detach()), seconds=time.perf_counter()-start)), flush=True)
        if i == steps: break
        loss.backward(); opt.step()
    net.load_state_dict(best_state)
    elapsed = time.perf_counter()-start
    adam, arrays = exp.evaluate(net, ref, discrete)
    adam.update(seconds=elapsed, selected_step=best_step, steps=steps)
    np.savez_compressed(run_dir/'adam_profiles.npz', **arrays)
    torch.save(net.state_dict(), run_dir/'adam_model.pt')
    result = dict(method=method, seed=seed, initial_hash=initial_hash, adam=adam)
    if polish:
        opt = torch.optim.LBFGS(net.parameters(), lr=1., max_iter=polish,
                               tolerance_grad=1e-12, tolerance_change=1e-16,
                               history_size=100, line_search_fn='strong_wolfe')
        calls = 0; start = time.perf_counter()
        def closure():
            nonlocal calls
            opt.zero_grad(set_to_none=True)
            loss, _ = exp.loss(net); loss.backward(); calls += 1
            return loss
        opt.step(closure)
        elapsed = time.perf_counter()-start
        lbfgs, arrays = exp.evaluate(net, ref, discrete)
        lbfgs.update(seconds=elapsed, function_evaluations=calls, max_iterations=polish)
        result['lbfgs'] = lbfgs
        np.savez_compressed(run_dir/'lbfgs_profiles.npz', **arrays)
        torch.save(net.state_dict(), run_dir/'lbfgs_model.pt')
    (run_dir/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (run_dir/'history.json').write_text(json.dumps(history, indent=2)+'\n')
    print(json.dumps(dict(method=method, seed=seed, completed=result), ensure_ascii=False), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--polish', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--methods', nargs='+', choices=['donor', 'mls'], default=['donor', 'mls'])
    ap.add_argument('--output', type=Path, default=HERE/'comparison')
    args = ap.parse_args()
    ctx = build_context()
    ref = json.loads((HERE/'reference.json').read_text())
    fvm = json.loads((HERE/'fvm_reference.json').read_text())
    discrete = dict(np.load(HERE/'fvm_reference.npz'))
    for saved in [ref['metadata'], fvm['metadata']]:
        assert saved['eos_sha256'] == ctx.metadata()['eos_sha256']
        assert saved['thermal_sha256'] == ctx.metadata()['thermal_sha256']
        assert abs(saved['q_star']-ctx.q) < 1e-12
    protocol = dict(metadata=ctx.metadata(), checks=checks(ctx, ref, discrete),
                    N=128, architecture='4x60 SiLU, two outputs, float64',
                    optimizer='Adam lr=1e-3; checkpoint selected every 50 steps by training loss only',
                    steps=args.steps, seeds=args.seeds, lbfgs_iterations=args.polish,
                    type_b=dict(re_over_dz=3.1, rs_over_dz=.2, weight='(1-r/re)^2', degree=2),
                    boundary='Gin=network G(0); inflow enthalpy in flux only; outlet from each scheme',
                    pressure_quadrature='same 128 midpoint values; outlet density from scheme outlet enthalpy',
                    loss='mean(r_mass^2)+mean((r_energy/q)^2)+(dp/dpi-1)^2+100*admissibility',
                    errors='same 128 centers; G normalized by continuous G; h by continuous enthalpy rise',
                    scope='stationary comparison of spatial residuals, not original transient architectures or exact author code',
                    reference_used_for_training=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2)+'\n')
    for seed in args.seeds:
        for method in args.methods:
            run(ctx, ref, discrete, method, seed, args.steps, args.output, args.polish)


if __name__ == '__main__': main()
