"""Conditional continuous neural PINN, original v13 donor LSFVP physics.
Parameters: N_SPC, K_out, Q10 [W]. No time integrator or trajectory supervision.
"""
import copy
import hashlib
import itertools
import json
import math
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

BOUNDS = ((0.5, 2.5), (2., 20.), (21336., 106680.))


def read_benchmarks(directory='.'):
    from read_strict_xlsx import read_strict_xlsx
    rows, traces = [], {}
    for path in sorted(Path(directory).glob('Churkin-Kout*-Nspc*-Transient-Water-Vertical.xlsx')):
        match = re.search(r'Kout(\d+)-Nspc([\d.]+)', path.name)
        d = read_strict_xlsx(path)
        a = d[['Time [s]', 'Flow-in [kg/s]', 'Flow-out [kg/s]', 'Power [W]']].dropna().to_numpy(float)
        a = a[np.argsort(a[:, 0])]
        tau = a[:, 0]-2.
        mask = (tau > 20) & (tau < 990)
        slope, intercept = np.polyfit(tau[mask], a[mask, 3], 1)
        q10 = float(intercept+10*slope)
        pred = q10*np.clip(tau/10, 0, 1)+21.336*np.maximum(tau-10, 0)
        error = float(np.max(np.abs(pred-a[:, 3])))
        if error > 0.01:
            raise ValueError(f'{path.name}: ramp does not match assumed family ({error} W)')
        pre = (a[:, 0] >= 1.) & (a[:, 0] <= 1.8)
        rows.append(dict(file=path.name, nspc=float(match[2]), kout=float(match[1]),
                         q10=round(q10, 6), slope=float(slope), power_max_error_W=error,
                         cold_mdot=float(a[pre, 1].mean()), end_tau=float(tau[-1])))
        traces[path.name] = a
    if len(rows) != 8:
        raise ValueError(f'Expected exactly 8 root-level XLSX files, got {len(rows)}')
    return rows, traces


class Physics(nn.Module):
    """Fixed reference normalization; original cubic EOS and exact sparse operators."""
    def __init__(self, path='v13_parametric_physics_iapws_cold.npz', device='cpu'):
        super().__init__()
        raw = Path(path).read_bytes()
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        d = np.load(path)
        self.c = json.loads(str(d['meta']))
        for k in ['h_grid', 'rho_coeffs', 'mu_h', 'mu_v', 'z', 'v']:
            self.register_buffer(k, torch.as_tensor(d[k].copy(), dtype=torch.float64, device=device))
        for name in ['A_L', 'A_R', 'A_C']:
            a = d[name]
            count = int((a != 0).sum(1).max())
            idx = np.zeros((len(a), count), dtype=np.int64)
            val = np.zeros((len(a), count))
            for row in range(len(a)):
                j = np.flatnonzero(a[row])
                idx[row, :len(j)] = j
                val[row, :len(j)] = a[row, j]
            self.register_buffer(name+'_i', torch.tensor(idx, device=device))
            self.register_buffer(name+'_w', torch.tensor(val, dtype=torch.float64, device=device))
        self.register_buffer('bounds', torch.tensor(BOUNDS, dtype=torch.float64, device=device))
        self.register_buffer('zg', torch.cat([self.z.new_zeros(1), self.z]))

    def normalize(self, p):
        return 2*(p-self.bounds[:, 0])/(self.bounds[:, 1]-self.bounds[:, 0])-1

    def validate_parameters(self, p):
        if p.ndim != 2 or p.shape[1] != 3 or not bool(torch.isfinite(p).all()):
            raise ValueError('Parameters must be finite B×3: [N_SPC, K_out, Q10 in W]')
        if bool(((p < self.bounds[:, 0]) | (p > self.bounds[:, 1])).any()):
            raise ValueError('Parameters outside the configured family bounds')

    def rho_chi(self, h):
        c = self.c
        hc = h.clamp(c['h_lo'], c['h_hi'])
        ha = c['h_pc']+c['Cp_pc']/c['beta_pc']*hc
        i = (torch.searchsorted(self.h_grid, ha.detach().contiguous(), right=True)-1).clamp(0, self.h_grid.numel()-2)
        x = ha-self.h_grid[i]
        co = self.rho_coeffs[:, i]
        rho = ((co[0]*x+co[1])*x+co[2])*x+co[3]
        chi = (3*co[0]*x+2*co[1])*x+co[2]
        rho = rho/c['rho_pc']
        chi = chi*c['Cp_pc']/(c['beta_pc']*c['rho_pc'])
        f = 1/(1+c['a_hi']*(h-c['h_hi']).clamp_min(0))
        rho = torch.where(h > c['h_hi'], c['rho_hi']*f, rho)
        chi = torch.where(h > c['h_hi'], c['chi_hi']*f*f, chi)
        rho = torch.where(h < c['h_lo'], c['rho_lo']+c['chi_lo']*(h-c['h_lo']), rho)
        chi = torch.where(h < c['h_lo'], c['chi_lo'], chi)
        return rho, chi

    def friction(self, g, h):
        c = self.c
        ha = c['h_pc']+c['Cp_pc']/c['beta_pc']*h.clamp(c['h_lo'], c['h_hi'])
        ha = ha.clamp(self.mu_h[0], self.mu_h[-1])
        i = torch.searchsorted(self.mu_h, ha.detach().contiguous(), right=True).clamp(1, len(self.mu_h)-1)
        w = (ha-self.mu_h[i-1])/(self.mu_h[i]-self.mu_h[i-1])
        mu = self.mu_v[i-1]*(1-w)+self.mu_v[i]*w
        re = (c['rho_pc']*c['w0']*torch.sqrt(g*g+1e-12)*c['Dh']/mu).clamp_min(1)
        s = torch.sigmoid((re-2300)/200)
        return ((1-s)*64/re+s*.3164/re**.25)*c['L']/(2*c['Dh'])

    def cold(self, p):
        # Family assumption, explicit in notebook: cold flow is defined at
        # K_out=20, Δp=120 kPa; pressure then changes with K_out to keep this flow.
        # Newton solves only the scalar stationary initial balance, never time.
        h = -p[:, 0]
        rho = self.rho_chi(h)[0]
        g = torch.ones_like(h)*self.c['G0_star']
        for _ in range(10):
            def balance(gg):
                return rho/self.c['Fr']+(self.friction(gg, h)+20)*gg**2/rho-self.c['dpi_star']
            f, df = torch.func.jvp(balance, (g,), (torch.ones_like(g),))
            g = g-f/df
        dp = rho/self.c['Fr']+(self.friction(g, h)+.5*(self.c['kin']+p[:, 1]))*g**2/rho
        return g, dp, rho

    def initial(self, z, p):
        g, _, _ = self.cold(p)
        return torch.stack([g/self.c['G0_star'], torch.zeros_like(g)], -1)[:, None, :].expand(-1, len(z), -1)

    def context(self, base, p):
        h = p[:, None, 0]*(base[..., 1]-1)
        r, chi = self.rho_chi(h)
        return torch.stack([base[..., 1], r/2, chi/2], -1)

    def power(self, tau, p, hold_time=None):
        if hold_time is not None:
            tau = tau.clamp_max(hold_time)
        return p[:, None, 2]*(tau[None, :]/10).clamp(0, 1)+21.336*(tau[None, :]-10).clamp_min(0)

    def op(self, x, name):
        return (x[..., getattr(self, name+'_i')]*getattr(self, name+'_w')).sum(-1)

    def residual(self, y, yt, p, q, dp, rho_in):
        c = self.c
        g = c['G0_star']*y[..., 0]
        h = p[:, None, None, 0]*(y[..., 1]-1)
        gd = c['G0_star']*yt[..., 0]
        hd = p[:, None, None, 0]*yt[..., 1]
        gi = g[..., :1]
        g, h, gd, hd = [v[..., 1:] for v in (g, h, gd, hd)]
        rho, chi = self.rho_chi(h)
        sign = self.op(g, 'A_C') >= 0
        gf = torch.where(sign, self.op(g, 'A_L'), self.op(g, 'A_R'))
        gh = torch.where(sign, self.op(g*h, 'A_L'), self.op(g*h, 'A_R'))
        gf = torch.cat([gi, gf[..., 1:]], -1)
        gh_in = torch.where(gi >= 0, -gi*p[:, None, None, 0], gi*h[..., :1])
        gh = torch.cat([gh_in, gh[..., 1:]], -1)
        rm = (chi*hd+(gf[..., 1:]-gf[..., :-1])/self.v)/c['mass_scale']
        re = ((rho+h*chi)*hd+(gh[..., 1:]-gh[..., :-1])/self.v-q[..., None])/c['energy_scale']
        gin, gout = gi[..., 0], gf[..., -1]
        dpc = (rho/self.c['Fr']*self.v).sum(-1)+(self.friction(g, h)*g*g.abs()/rho*self.v).sum(-1)
        dpc = dpc+.5*c['kin']*gin*gin.abs()/rho_in[:, None]+.5*p[:, None, 1]*gout*gout.abs()/rho[..., -1]
        rp = ((gd*self.v).sum(-1)+dpc-dp[:, None])/dp[:, None]
        return rm, re, rp, h


def branch(din, width, depth, dout):
    layers = []
    for i in range(depth):
        layer = nn.Linear(din if i == 0 else width, width)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers += [layer, nn.Tanh()]
    layer = nn.Linear(width, dout)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    layers.append(layer)
    return nn.Sequential(*layers)


def time_dual(net, x):
    """Exact forward derivative wrt local s; differentiable wrt every weight."""
    dx = torch.cat([torch.ones_like(x[..., :1])*2, torch.zeros_like(x[..., 1:])], -1)
    for layer in net:
        if isinstance(layer, nn.Linear):
            x, dx = layer(x), nn.functional.linear(dx, layer.weight)
        else:
            x = torch.tanh(x)
            dx = dx*(1-x*x)
    return x, dx


class ConditionalNet(nn.Module):
    def __init__(self, width=32, depth=2, rank=12):
        super().__init__()
        self.rank = rank
        self.space = branch(7, width, depth, 2*rank)
        self.time = branch(4, max(16, width//2), depth, rank)
        with torch.no_grad():
            self.space[-1].weight.mul_(.01)

    def features(self, z, pn, context):
        b, nz = context.shape[:2]
        zz = (2*torch.log1p(64*z)/math.log(65)-1)[None, :, None].expand(b, -1, -1)
        a = self.space(torch.cat([zz, pn[:, None, :].expand(-1, nz, -1), context], -1)).reshape(b, nz, 2, self.rank)
        # Output scaling only: Q10, N_SPC and local density set natural thermal
        # scales. All factors are nonzero; no solution or time update is imposed.
        qscale = 1+(2/3)*pn[:, 2]
        nspc = pn[:, 0]+1.5
        rho = 2*context[..., 1]
        gain_g = qscale[:, None]*(-2*context[..., 2]/rho)/.2571
        gain_h = qscale[:, None]/(nspc[:, None]*rho)
        return a*torch.stack([gain_g, gain_h], -1)[..., None]

    def grid(self, z, s, pn, context):
        a = self.features(z, pn, context)
        x = torch.cat([(2*s-1)[None, :, None].expand(len(pn), -1, -1), pn[:, None, :].expand(-1, len(s), -1)], -1)
        b, bd = time_dual(self.time, x)
        return (torch.einsum('bzcr,btr->btzc', a, v)/math.sqrt(self.rank) for v in (b, bd))

    def terminal(self, z, pn, context):
        a = self.features(z, pn, context)
        b = self.time(torch.cat([torch.ones_like(pn[:, :1]), pn], -1))
        return (a*b[:, None, None, :]).sum(-1)/math.sqrt(self.rank)


class NeuralFamily:
    def __init__(self, physics, width=32, depth=2, rank=12):
        self.physics = physics
        self.arch = dict(width=width, depth=depth, rank=rank)
        self.nets, self.dts = [], []
        self.elapsed = 0.

    def profile(self, z, p):
        value = self.physics.initial(z, p)
        pn = self.physics.normalize(p)
        for net, ds in zip(self.nets, self.dts):
            value = value+ds*net.terminal(z, pn, self.physics.context(value, p))
        return value

    def evaluate(self, z, tau, p):
        """Cartesian output [parameters, times, coordinates, 2], G kg/s and h J/kg.
        Coordinates z are dimensionless; time is seconds since heating started.
        Arbitrary interior coordinates/parameters retain torch autograd support.
        """
        self.physics.validate_parameters(p)
        if bool((z < 0).any() | (z > 1).any() | (tau < 0).any() | (tau > self.elapsed+1e-9).any()):
            raise ValueError('Query outside the accepted space/time domain')
        ph = self.physics
        base = ph.initial(z, p)
        value = base[:, None].expand(-1, len(tau), -1, -1)
        pn, start = ph.normalize(p), 0.
        for index, (net, ds) in enumerate(zip(self.nets, self.dts)):
            if float(tau.max().detach()) < start*ph.c['K_TIME']:
                break
            raw_s = (tau/ph.c['K_TIME']-start)/ds
            s = raw_s.clamp(0, 1)
            if index > 0:
                # At a seam use the left derivative, not the sum of two
                # clamp endpoint derivatives. Values remain exactly continuous.
                s = torch.where(raw_s <= 0, torch.zeros_like(s), s)
            delta, _ = net.grid(z, s, pn, ph.context(base, p))
            value = value+ds*s[None, :, None, None]**ph.z.new_tensor([1., 2. if index == 0 else 1.])*delta
            base = base+ds*net.terminal(z, pn, ph.context(base, p))
            start += ds
        mass = value[..., 0]*ph.c['G0_star']*ph.c['K_FLOW']
        hstar = p[:, None, None, 0]*(value[..., 1]-1)
        enthalpy = ph.c['h_pc']+ph.c['Cp_pc']/ph.c['beta_pc']*hstar
        return torch.stack([mass, enthalpy], -1)


@dataclass
class TrainConfig:
    duration: float = .5
    window: float = .05
    min_window: float = .025
    width: int = 48
    depth: int = 2
    rank: int = 16
    n_sobol: int = 512
    n_validation: int = 4096
    validation_grid: int = 11
    gn_iterations: int = 40
    gn_cg_steps: int = 150
    adaptive_window: bool = True
    worst_case_steps: int = 4000
    worst_case_points: int = 128
    nt: int = 12
    adam: int = 200
    lbfgs: int = 8000
    chunk: int = 100
    target: float = 1e-8
    validation_margin: float = .5
    seed: int = 1301
    compile: bool = True
    hold_time: float | None = None
    audit_every: int = 1
    architecture_revision: str = 'conditional_gain_v2_thermal_expansion'


def parameters(physics, rows, count=24, seed=1301, anchors=True):
    engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed)
    unit = engine.draw(count).to(physics.bounds)
    p = physics.bounds[:, 0]+unit*(physics.bounds[:, 1]-physics.bounds[:, 0])
    if anchors:
        known = [[r['nspc'], r['kout'], r['q10']] for r in rows]
        corners = list(itertools.product(*BOUNDS))
        # The XLSX span only two parameter lines. Cover faces as well as the
        # interior so near-boundary regimes are not left to corner extrapolation.
        faces = []
        face_unit = engine.draw(8).to(physics.bounds)
        face_p = physics.bounds[:, 0]+face_unit*(physics.bounds[:, 1]-physics.bounds[:, 0])
        for axis in range(3):
            for side in range(2):
                face = face_p.clone()
                face[:, axis] = physics.bounds[axis, side]
                faces.append(face)
        # Cover all 12 edges explicitly: faces and corners alone miss edge interiors.
        edges = []
        for free in range(3):
            fixed = [j for j in range(3) if j != free]
            for sides in itertools.product([0, 1], repeat=2):
                edge = physics.bounds[:, 0].expand(9, -1).clone()
                edge[:, free] = torch.linspace(*BOUNDS[free], 11, device=p.device, dtype=p.dtype)[1:-1]
                for axis, side in zip(fixed, sides): edge[:, axis] = physics.bounds[axis, side]
                edges.append(edge)
        p = torch.cat([p, p.new_tensor(known+corners), *faces, *edges])
    return p


class WindowBatch:
    """Exact previous function evaluated once for this parameter/coordinate batch."""
    def __init__(self, family, p, t0, duration, s, hold_time=None):
        ph = family.physics
        self.p, self.s, self.pn = p, s, ph.normalize(p)
        self.ds = duration/ph.c['K_TIME']
        self.exponent = ph.z.new_tensor([1., 2. if t0 == 0 else 1.])
        with torch.no_grad():
            self.base = family.profile(ph.zg, p).detach()
            self.context = ph.context(self.base, p).detach()
            _, self.dp, self.rho_in = ph.cold(p)
            self.q = ph.power(t0+duration*s, p, hold_time)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']

    def parts(self, ph, net):
        delta, derivative = net.grid(ph.zg, self.s, self.pn, self.context)
        ss = self.s[None, :, None, None]
        y = self.base[:, None]+self.ds*ss**self.exponent*delta
        yt = self.exponent*ss**(self.exponent-1)*delta+ss**self.exponent*derivative
        return ph.residual(y, yt, self.p, self.q, self.dp, self.rho_in)


def case_loss(parts):
    rm, re, rp, _ = parts
    return 2*rm.square().mean((1, 2))+.5*re.square().mean((1, 2))+20*rp.square().mean(1)


def objective(ph, net, batch):
    rm, re, rp, h = batch.parts(ph, net)
    rh = re-h*ph.c['mass_scale']/ph.c['energy_scale']*rm
    loss = 2*rm.square().mean((1, 2))+.5*rh.square().mean((1, 2))+20*rp.square().mean(1)
    # Smooth RMS emphasizes difficult regimes without max-switch line-search stalls.
    return (loss.mean()+torch.sqrt(loss.square().mean()+1e-30))*1e6


def sync(ph):
    if ph.z.is_cuda:
        torch.cuda.synchronize(ph.z.device)


def save_checkpoint(path, family, config, records, rows):
    # Frozen windows are immutable: write each network once, not the full GPU
    # history after every window. Commit the small manifest only after weights.
    folder = path.parent/'networks'
    folder.mkdir(exist_ok=True)
    files = []
    for i, net in enumerate(family.nets):
        name = f'networks/window_{i:06d}.pt'
        files.append(name)
        target = path.parent/name
        if not target.exists():
            tmp = target.with_suffix('.tmp')
            torch.save({k: v.detach().cpu() for k,v in net.state_dict().items()}, tmp)
            tmp.replace(target)
    ck = dict(version=2, physics_hash=family.physics.fingerprint,
              config=asdict(config), elapsed=family.elapsed, dts=family.dts,
              network_files=files, records=records, benchmarks=rows, bounds=BOUNDS,
              pressure_policy='cold_root_dp120k_K20_then_matched_flow',
              ramp_policy='Q10 first10sec_then21.336W_per_s')
    tmp = path.with_suffix('.tmp')
    torch.save(ck, tmp)
    tmp.replace(path)


def checkpoint_weights(ck, path):
    if ck.get('version') != 2:
        raise ValueError('Unsupported checkpoint format; use a new output directory')
    root = Path(path).parent.resolve()
    for name in ck['network_files']:
        target = (root/name).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Invalid checkpoint path')
        yield torch.load(target, map_location='cpu', weights_only=True)


def _train_family_impl(ph, rows, cfg=TrainConfig(), output='results_v13_parametric_neural', resume=False):
    if (cfg.duration <= 0 or cfg.window <= 0 or cfg.min_window <= 0 or cfg.nt < 4 or cfg.chunk < 1
        or cfg.worst_case_steps < 0 or cfg.worst_case_points < 1
        or cfg.validation_grid < 2 or cfg.gn_iterations < 0 or cfg.gn_cg_steps < 1
        or cfg.audit_every < 1 or cfg.n_validation < 1 or cfg.n_sobol < 1 or cfg.lbfgs < 1
        or cfg.target <= 0 or not 0 < cfg.validation_margin <= 1 or (cfg.hold_time is not None and cfg.hold_time < 0)):
        raise ValueError('Invalid training configuration')
    torch.manual_seed(cfg.seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out/'family.pt'
    if checkpoint.exists() and not resume:
        raise FileExistsError('Result exists: choose another output or resume=True')
    family = NeuralFamily(ph, cfg.width, cfg.depth, cfg.rank)
    records = []
    if resume and checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        same = ['width', 'depth', 'rank', 'seed', 'n_sobol', 'n_validation', 'hold_time', 'architecture_revision', 'target', 'validation_grid']
        if ck['physics_hash'] != ph.fingerprint or any(ck['config'].get(k) != asdict(cfg)[k] for k in same) or ck['benchmarks'] != rows:
            raise ValueError('Checkpoint physics, family, ramp or parameter sample set mismatch')
        for weights in checkpoint_weights(ck, checkpoint):
            net = ConditionalNet(**family.arch).to(ph.z)
            net.load_state_dict(weights)
            net.requires_grad_(False)
            family.nets.append(net)
        family.dts, family.elapsed, records = ck['dts'], ck['elapsed'], ck['records']
    train_p = parameters(ph, rows, cfg.n_sobol, cfg.seed)
    val_p = parameters(ph, rows, cfg.n_validation, cfg.seed+1, anchors=False)
    lattice = torch.cartesian_prod(*[torch.linspace(*limits, cfg.validation_grid, device=ph.z.device, dtype=ph.z.dtype) for limits in BOUNDS])
    val_p = torch.cat([val_p, lattice])
    s = ph.z.new_tensor(np.r_[0, (np.polynomial.legendre.leggauss(cfg.nt-2)[0]+1)/2, 1])
    sv = ph.z.new_tensor(np.r_[0, (np.arange(2*cfg.nt)+.5)/(2*cfg.nt), 1])
    # Cache is of exact neural functions at repeated points, never interpolation.
    cached = {}
    cold_regimes = {}
    for label, p in [('train', train_p), ('validation', val_p)]:
        with torch.no_grad():
            cached[label] = family.profile(ph.zg, p).detach()
            _, dp, rin = ph.cold(p)
            cold_regimes[label] = (dp, rin)
    next_window = min(cfg.window, family.dts[-1]*ph.c['K_TIME']) if cfg.adaptive_window and family.dts else cfg.window
    while family.elapsed < cfg.duration-1e-10:
        ds = min(next_window, cfg.duration-family.elapsed)
        cut_at_ramp_kink = False
        # Respect derivative kink in the specified power ramp exactly.
        for kink in [10., cfg.hold_time]:
            if kink is not None and family.elapsed < kink < family.elapsed+ds:
                ds = kink-family.elapsed
                cut_at_ramp_kink = True
        accepted = False
        while not accepted:
            net = ConditionalNet(**family.arch).to(ph.z)
            if family.nets:
                net.load_state_dict(family.nets[-1].state_dict())
            # Bypass recursive profile evaluation for these exact same samples.
            batches = []
            for label, p, times in [('train', train_p, s), ('validation', val_p, sv), ('train', train_p, sv)]:
                batch = object.__new__(WindowBatch)
                batch.p, batch.s, batch.pn, batch.ds = p, times, ph.normalize(p), ds/ph.c['K_TIME']
                batch.exponent = ph.z.new_tensor([1., 2. if family.elapsed == 0 else 1.])
                with torch.no_grad():
                    batch.base = cached[label]
                    batch.context = ph.context(batch.base, p)
                    batch.dp, batch.rho_in = cold_regimes[label]
                    batch.q = ph.power(family.elapsed+ds*times, p, cfg.hold_time)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
                batches.append(batch)
            tr, va, tc = batches
            audit_batch = None
            if len(family.nets) % cfg.audit_every == 0:
                ap = parameters(ph, rows, 256, cfg.seed+10000+len(family.nets), False)
                audit_batch = WindowBatch(family, ap, family.elapsed, ds, sv, cfg.hold_time)
            loss_fn = lambda: objective(ph, net, tr)
            if cfg.compile:
                loss_fn = torch.compile(loss_fn, fullgraph=True)
            sync(ph)
            start = time.perf_counter()
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            for _ in range(cfg.adam):
                opt.zero_grad(set_to_none=True)
                loss_fn().backward()
                opt.step()
            opt = torch.optim.LBFGS(net.parameters(), lr=1., max_iter=cfg.chunk,
                                   history_size=50, tolerance_grad=1e-10,
                                   tolerance_change=1e-14, line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad(set_to_none=True)
                loss = loss_fn()
                loss.backward()
                return loss
            worst = float('inf')
            audit = None
            for step in range(0, cfg.lbfgs, cfg.chunk):
                opt.step(closure)
                with torch.no_grad():
                    train_loss = case_loss(tc.parts(ph, net))
                    val_parts = va.parts(ph, net)
                    val_loss = case_loss(val_parts)
                    eos_ok = bool(((val_parts[3] >= ph.c['h_lo']) & (val_parts[3] <= ph.c['h_hi'])).all())
                    worst = float(torch.cat([train_loss, val_loss]).max())
                    if audit_batch is not None:
                        audit = float(case_loss(audit_batch.parts(ph, net)).max())
                        worst = max(worst, audit)
                if not math.isfinite(worst) or (worst <= cfg.target*cfg.validation_margin and eos_ok):
                    break
            gn_used = False
            if worst > cfg.target and cfg.gn_iterations:
                # Rescue the fully trainable NN, not the state trajectory.
                from v13_neural_gn import gn_polish
                old_weights = {k: v.detach().clone() for k,v in net.state_dict().items()}
                old_worst = worst
                checks = [tc, va]+([audit_batch] if audit_batch is not None else [])
                gn_checks = [0]
                def gn_gate(x, named, sizes, shapes):
                    gn_checks[0] += 1
                    if gn_checks[0] % 5: return False
                    with torch.no_grad():
                        for (_, weight), chunk, shape in zip(named, x.split(sizes), shapes):
                            weight.copy_(chunk.reshape(shape))
                        return all(float(case_loss(b.parts(ph, net)).max()) <= cfg.target*.7 for b in checks)
                gn_polish(ph, net, tr, iterations=cfg.gn_iterations, cg_steps=cfg.gn_cg_steps,
                          compiled=cfg.compile, weighted=True, callback=gn_gate)
                with torch.no_grad():
                    candidate = max(float(case_loss(b.parts(ph, net)).max()) for b in checks)
                    if not math.isfinite(candidate) or candidate >= old_worst:
                        net.load_state_dict(old_weights)
                    else:
                        gn_used = True
                    train_loss = case_loss(tc.parts(ph, net))
                    val_parts = va.parts(ph, net); val_loss = case_loss(val_parts)
                    eos_ok = bool(((val_parts[3] >= ph.c['h_lo']) & (val_parts[3] <= ph.c['h_hi'])).all())
                    audit = float(case_loss(audit_batch.parts(ph, net)).max()) if audit_batch is not None else None
                    worst = max(float(train_loss.max()), float(val_loss.max()), audit or 0.)
            worst_case_report = None
            if worst > cfg.target and cfg.worst_case_steps:
                from v13_worst_case import polish_window
                checks = [tc, va]+([audit_batch] if audit_batch is not None else [])
                worst_case_report = polish_window(ph, family, net, tr, va, checks, ds, rows, cfg)
                with torch.no_grad():
                    train_loss = case_loss(tc.parts(ph, net))
                    val_parts = va.parts(ph, net); val_loss = case_loss(val_parts)
                    eos_ok = bool(((val_parts[3] >= ph.c['h_lo']) & (val_parts[3] <= ph.c['h_hi'])).all())
                    audit = float(case_loss(audit_batch.parts(ph, net)).max()) if audit_batch is not None else None
                    worst = max(float(train_loss.max()), float(val_loss.max()), audit or 0.)
                    if worst_case_report['used']:
                        worst = max(worst, worst_case_report['fresh_max'])
            sync(ph)
            record = dict(t0=family.elapsed, t1=family.elapsed+ds,
                          max_case_loss=worst, training_max=float(train_loss.max()),
                          unseen_parameter_max=float(val_loss.max()), fresh_audit=audit,
                          seconds=time.perf_counter()-start, inside_tabulated_EOS=eos_ok, gn_rescue_used=gn_used, worst_case_polish=worst_case_report, validation_cases=len(val_p), accepted=worst <= cfg.target and eos_ok)
            records.append(record)
            print(json.dumps(record), flush=True)
            (out/'progress.tmp').write_text(json.dumps(records, indent=2))
            (out/'progress.tmp').replace(out/'progress.json')
            accepted = record['accepted']
            if not accepted:
                rejected = dict(t0=family.elapsed, duration=ds, config=asdict(cfg),
                                physics_hash=ph.fingerprint, metrics=record,
                                weights={k: v.detach().cpu() for k,v in net.state_dict().items()})
                tmp = out/'rejected_window.tmp'
                torch.save(rejected, tmp)
                tmp.replace(out/'rejected_window.pt')
                if ds/2 < cfg.min_window-1e-12:
                    save_checkpoint(checkpoint, family, cfg, records, rows)
                    raise RuntimeError('Physical residual gate failed; no unvalidated future saved. Increase model/collocation/optimizer budget.')
                ds /= 2
                cut_at_ramp_kink = False
        if cfg.adaptive_window and not cut_at_ramp_kink:
            # Retain an accepted window size; do not repeat already failed large
            # windows at every seam. Grow only after inexpensive convergence.
            grow = 1.25 if step < cfg.lbfgs*.3 and worst <= cfg.target*.7 and not gn_used else 1.
            next_window = min(cfg.window, ds*grow)
        net.requires_grad_(False)
        with torch.no_grad():
            for label, p in [('train', train_p), ('validation', val_p)]:
                base = cached[label]
                cached[label] = base+tr.ds*net.terminal(ph.zg, ph.normalize(p), ph.context(base, p))
        orphan = out/'networks'/f'window_{len(family.nets):06d}.pt'
        if orphan.exists():
            orphan.unlink()  # Not referenced by the accepted manifest.
        family.nets.append(net)
        family.dts.append(tr.ds)
        family.elapsed += ds
        save_checkpoint(checkpoint, family, cfg, records, rows)
    return family, records


def load_family(ph, path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['physics_hash'] != ph.fingerprint or ck['config'].get('architecture_revision') != TrainConfig().architecture_revision:
        raise ValueError('Physics or architecture mismatch')
    family = NeuralFamily(ph, **{k: ck['config'][k] for k in ['width', 'depth', 'rank']})
    for weights in checkpoint_weights(ck, path):
        net = ConditionalNet(**family.arch).to(ph.z)
        net.load_state_dict(weights)
        net.requires_grad_(False)
        family.nets.append(net)
    family.dts, family.elapsed = ck['dts'], ck['elapsed']
    return family


def audit_family(family, p, nt=17, hold_time=None):
    """Original equation residuals on fresh parameters/times, through full history.
    A finite audit is evidence at sampled points, not a continuum error bound.
    """
    ph = family.physics
    ph.validate_parameters(p)
    s = (torch.arange(nt, device=ph.z.device, dtype=ph.z.dtype)+.371)/nt
    reports = []
    with torch.no_grad():
        base = ph.initial(ph.zg, p)
        _, dp, rho = ph.cold(p)
        pn = ph.normalize(p)
        start = 0.
        for index, (net, ds) in enumerate(zip(family.nets, family.dts)):
            ctx = ph.context(base, p)
            delta, dd = net.grid(ph.zg, s, pn, ctx)
            exponent = ph.z.new_tensor([1., 2. if index == 0 else 1.])
            ss = s[None, :, None, None]
            y = base[:, None]+ds*ss**exponent*delta
            yt = exponent*ss**(exponent-1)*delta+ss**exponent*dd
            q = ph.power((start+ds*s)*ph.c['K_TIME'], p, hold_time)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
            parts = ph.residual(y, yt, p, q, dp, rho)
            losses = case_loss(parts)
            reports.append(dict(window=index, t0=start*ph.c['K_TIME'],
                                t1=(start+ds)*ph.c['K_TIME'], max_case_loss=float(losses.max()),
                                maximum_residuals=[float(v.abs().max()) for v in parts[:3]]))
            base = base+ds*net.terminal(ph.zg, pn, ctx)
            start += ds
    return reports


def compare_benchmarks(family, rows, traces, stride=5):
    """TEMPA traces used ONLY here after training, never by the training loss."""
    ph = family.physics
    records, curves = [], []
    for row in rows:
        a = traces[row['file']]
        mask = (a[:, 0] >= 2) & (a[:, 0] <= family.elapsed+2)
        a = a[mask][::stride]
        if not len(a):
            continue
        p = ph.z.new_tensor([[row['nspc'], row['kout'], row['q10']]])
        # Original v13 benchmark outlet is outgoing donor CV state, not z=1.
        z = torch.stack([ph.z.new_zeros(()), ph.z[-1]])
        pieces = []
        with torch.no_grad():
            for chunk in np.array_split(a[:, 0]-2, max(1, math.ceil(len(a)/256))):
                pieces.append(family.evaluate(z, ph.z.new_tensor(chunk), p)[0, :, :, 0].cpu().numpy())
        pred = np.concatenate(pieces)
        for j, label in enumerate(['inlet', 'outlet']):
            truth = a[:, j+1]
            records.append(dict(file=row['file'], channel=label, until_excel=float(a[-1, 0]),
                                relative_L1=float(np.mean(np.abs(pred[:, j]-truth))/np.mean(np.abs(truth))),
                                rms_kg_s=float(np.sqrt(np.mean((pred[:, j]-truth)**2)))))
        curves.append(dict(row=row, t_excel=a[:, 0], truth=a[:, 1:3], prediction=pred))
    return records, curves


def train_family(ph, rows, cfg=TrainConfig(), output='results_v13_parametric_neural', resume=False):
    """One writer per result directory; readers can inspect atomic checkpoints."""
    import fcntl
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another training process is writing this output directory')
        try:
            return _train_family_impl(ph, rows, cfg, output, resume)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
