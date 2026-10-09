"""Experimental equilibrium + transient PINN. No time integrator or trace targets.

The steady networks are physics-trained and then frozen. Transient networks have
all weights trainable; full v13 dynamic residuals act on their SUM with the base.
"""
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from torch import nn
import v13_parametric_verified as v13

REVISION = 'equilibrium_transport_features_v3'
QMAX = 60000.0  # Reference basis only. The physical power ramp is NOT limited.


class Equilibrium(nn.Module):
    def __init__(self, ph, width=32):
        super().__init__()
        self.ph = ph
        self.width = width
        self.flow = v13.branch(3, width, 2, 1).to(ph.z)
        self.thermal = v13.branch(4, width, 2, 1).to(ph.z)
        with torch.no_grad():
            for net in (self.flow, self.thermal):
                net[-1].weight.mul_(.01)

    def forward(self, z, p, power, cold_g=None):
        """p: B×3 dynamic parameters; power: B instantaneous W; output B×Z×2."""
        ph = self.ph
        if cold_g is None:
            cold_g = ph.cold(p)[0]
        qn = power/QMAX
        x = torch.stack([p[:, 0]-1.5, (p[:, 1]-11)/9, 2*qn-1], -1)
        g = cold_g*torch.exp(qn*.5*self.flow(x)[:, 0])
        xx = torch.cat([x[:, None].expand(-1, len(z), -1),
                        (2*z-1)[None, :, None].expand(len(p), -1, -1)], -1)
        q = power*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
        # Uniform steady mass flux and exact cold/inlet state. Thermal shape
        # remains a trainable continuous NN correction, including FV effects.
        # Continuous coordinate matching the donor CV steady energy flux. The
        # inlet transition lies below the first FV center; no time stepping.
        shape = z+.5*ph.v[0]*(-torch.expm1(-100*z/ph.v[0]))
        dh = q[:, None]/g[:, None]*shape[None]*torch.exp(.2*self.thermal(xx)[..., 0])
        return torch.stack([(g/ph.c['G0_star'])[:, None].expand_as(dh), dh/p[:, None, 0]], -1)


def sample_steady(ph, n, seed):
    unit = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(n).to(ph.z)
    p = torch.stack([.5+2*unit[:, 0], 2+18*unit[:, 1], torch.full_like(unit[:, 2], 64008)], -1)
    return p, unit[:, 2]*QMAX


def steady_parts(model, p, q, cold):
    y = model(model.ph.zg, p, q, cold[0])[:, None]
    ph = model.ph
    return ph.residual(y, torch.zeros_like(y), p,
                       q[:, None]*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW'], cold[1], cold[2])


def train_equilibrium(ph, output, steps=3000):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(19401)
    model = Equilibrium(ph)
    p, q = sample_steady(ph, 1024, 19402)
    # Explicit faces and corners in the *instantaneous* power domain.
    grid = torch.cartesian_prod(ph.z.new_tensor([.5, 1., 1.5, 2., 2.5]),
                               ph.z.new_tensor([2., 5., 10., 15., 20.]),
                               torch.linspace(0, QMAX, 9, device=ph.z.device, dtype=ph.z.dtype))
    p = torch.cat([p, torch.stack([grid[:, 0], grid[:, 1], torch.full_like(grid[:, 0], 64008)], -1)])
    q = torch.cat([q, grid[:, 2]])
    with torch.no_grad(): cold = tuple(x.detach() for x in ph.cold(p))
    def loss_fn():
        parts = steady_parts(model, p, q, cold)
        loss = v13.case_loss(parts)
        h = parts[3]
        outside = (h-ph.c['h_hi']).clamp_min(0).square().mean()+(ph.c['h_lo']-h).clamp_min(0).square().mean()
        return (loss.mean()+torch.sqrt(loss.square().mean()+1e-30)+outside)*1e4
    loss_fn = torch.compile(loss_fn, fullgraph=True)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=100, history_size=100,
                          tolerance_grad=1e-11, tolerance_change=1e-14, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(set_to_none=True); loss = loss_fn(); loss.backward(); return loss
    start = time.perf_counter()
    for step in range(0, steps, 100):
        opt.step(closure)
        if step % 500 == 0:
            with torch.no_grad():
                parts = steady_parts(model, p, q, cold)
                print(json.dumps(dict(stage='steady_training', steps=step+100,
                                      max_case_loss=float(v13.case_loss(parts).max()))), flush=True)
    pv, qv = sample_steady(ph, 4096, 731991)
    worst = 0.; hlo = math.inf; hhi = -math.inf
    with torch.no_grad():
        for pp, qq in zip(pv.split(64), qv.split(64)):
            parts = steady_parts(model, pp, qq, ph.cold(pp))
            worst = max(worst, float(v13.case_loss(parts).max()))
            hlo = min(hlo, float(parts[3].min())); hhi = max(hhi, float(parts[3].max()))
    report = dict(stage='steady_basis', seconds=time.perf_counter()-start,
                  independent_cases=len(pv), max_case_loss=worst, hstar_min=hlo, hstar_max=hhi,
                  inside_EOS=hlo >= ph.c['h_lo'] and hhi <= ph.c['h_hi'],
                  note='Basis approximation only; full dynamic acceptance is independent.')
    print(json.dumps(report), flush=True)
    (out/'steady_report.json').write_text(json.dumps(report, indent=2))
    # Physics buffers are not duplicated in this checkpoint.
    torch.save(dict(revision=REVISION, physics_hash=ph.fingerprint, qmax=QMAX,
                    width=model.width, flow=model.flow.state_dict(), thermal=model.thermal.state_dict()), out/'steady.pt')
    model.requires_grad_(False)
    return model


def load_equilibrium(ph, path):
    ck = torch.load(path, map_location=ph.z.device, weights_only=True)
    if ck['revision'] != REVISION or ck['physics_hash'] != ph.fingerprint or ck['qmax'] != QMAX:
        raise ValueError('Incompatible steady basis')
    model = Equilibrium(ph, ck['width'])
    model.flow.load_state_dict(ck['flow']); model.thermal.load_state_dict(ck['thermal'])
    return model.requires_grad_(False)


def ramp_value_derivative(ph, p, t):
    # Right derivative at cold start; left derivative at 10 s. Integration
    # windows are split there, so either endpoint convention has zero measure.
    q = torch.where(t[None] <= 10, p[:, 2, None]*t[None]/10,
                    p[:, 2, None]+21.336*(t[None]-10))
    qdot = torch.where(t[None] <= 10, p[:, 2, None]/10, torch.full_like(q, 21.336))
    return q, qdot


def basis_shift(model, z, p, t0, duration, s):
    """Full exact chain rule in dimensionless time, including initial tangent.

    Subtract the initial thermal tangent in the first window so h_t(0)=0.
    This is only a choice of representation; the correction is unrestricted.
    """
    ph = model.ph
    t = t0+duration*s
    q, qdot = ramp_value_derivative(ph, p, t)
    # Smooth bounded reference power keeps the BASIS in its trained domain.
    # Batch.q below still contains the unmodified physical ramp.
    tq = torch.tanh(q/QMAX)
    qdot = qdot*(1-tq.square())
    q = QMAX*tq
    cold = ph.cold(p)[0]
    flatp = p[:, None].expand(-1, len(s), -1).reshape(-1, 3)
    flatg = cold[:, None].expand(-1, len(s)).reshape(-1)
    fn = lambda qq: model(z, flatp, qq, flatg)
    value, deriv = torch.func.jvp(fn, (q.reshape(-1),), (qdot.reshape(-1),))
    value = value.reshape(len(p), len(s), len(z), 2)
    deriv = deriv.reshape_as(value)
    q0, qd0 = ramp_value_derivative(ph, p, ph.z.new_tensor([t0]))
    tq0 = torch.tanh(q0/QMAX)
    qd0 = qd0*(1-tq0.square()); q0 = QMAX*tq0
    b0, d0 = torch.func.jvp(lambda qq: model(z, p, qq, cold), (q0[:, 0],), (qd0[:, 0],))
    # Bring in the equilibrium reference smoothly over a cold transit time.
    # This avoids a large artificial steady slope at the start of heating.
    rin = ph.rho_chi(-p[:,0])[0]
    transit2 = (ph.c['K_TIME']*rin/cold).square()[:,None,None,None]
    tt = t[None,:,None,None]
    eta = tt.square()/(tt.square()+transit2)
    etad = 2*tt*transit2/(tt.square()+transit2).square()
    cold_y = torch.stack([cold/ph.c['G0_star'],torch.zeros_like(cold)],-1)[:,None,None,:]
    deriv = eta*deriv+etad*(value-cold_y)
    value = cold_y+eta*(value-cold_y)
    eta0 = t0*t0/(t0*t0+transit2[:,0])
    etad0 = 2*t0*transit2[:,0]/(t0*t0+transit2[:,0]).square()
    d0 = eta0*d0+etad0*(b0-cold_y[:,0])
    b0 = cold_y[:,0]+eta0*(b0-cold_y[:,0])
    value = value-b0[:, None]
    if t0 == 0:
        thermal = ph.z.new_tensor([0., 1.])
        value = value-duration*s[None, :, None, None]*d0[:, None]*thermal
        deriv = deriv-d0[:, None]*thermal
    return value, deriv*ph.c['K_TIME']


class TransientNet(v13.ConditionalNet):
    """Fully trainable low-rank NN with a continuous cold transport feature.

    No state update or trajectory target. A known travel-time coordinate
    multiplies the learned thermal output; all original PDE terms remain.
    """
    def __init__(self, width=48, depth=2, rank=16, t0=0., duration=.5):
        super().__init__(width, depth, rank)
        self.t0, self.duration = float(t0), float(duration)

    def grid(self, z, s, pn, context):
        delta, dd = super().grid(z,s,pn,context)
        # Cold reference velocity only sets a feature scale. The actual mass
        # flow remains an unconstrained learned field in the residual.
        ell = 2.124835180964815*(2*context[...,1])/2.6988764874974858
        zz = torch.where(z>0,z+1/256,torch.zeros_like(z))
        travel = ell[:,None,:]*zz[None,None,:]
        t = (self.t0+self.duration*s)[None,:,None].clamp_min(1e-12)
        ratio = (travel/t).clamp(0,1)
        f = ratio*(2-ratio)
        fd = -2*ratio*(1-ratio)*self.duration/t
        factors = torch.stack([torch.ones_like(f),f],-1)
        derivatives = torch.stack([torch.zeros_like(f),fd],-1)
        return delta*factors, dd*factors+delta*derivatives

    def terminal(self,z,pn,context):
        return self.grid(z,z.new_ones(1),pn,context)[0][:,0]


class Family:
    def __init__(self, ph, steady, arch=None):
        self.physics, self.steady = ph, steady
        self.arch = arch or dict(width=48, depth=2, rank=16)
        self.nets, self.durations = [], []
        self.elapsed = 0.

    def profile(self, z, p):
        ph = self.physics; value = ph.initial(z, p); start = 0.
        for net, duration in zip(self.nets, self.durations):
            shift, _ = basis_shift(self.steady, z, p, start, duration, ph.z.new_ones(1))
            value = value+shift[:, 0]+duration/ph.c['K_TIME']*net.terminal(z, ph.normalize(p), ph.context(value, p))
            start += duration
        return value

    def states(self, z, t, p):
        ph = self.physics
        ph.validate_parameters(p)
        if bool(((z < 0) | (z > 1)).any() | ((t < 0) | (t > self.elapsed+1e-9)).any()):
            raise ValueError('Outside accepted neural domain')
        base = ph.initial(z, p); value = base[:, None].expand(-1, len(t), -1, -1); start = 0.
        for i, (net, duration) in enumerate(zip(self.nets, self.durations)):
            if float(t.max().detach()) < start: break
            raw = (t-start)/duration
            s = raw.clamp(0, 1)
            if i: s = torch.where(raw <= 0, torch.zeros_like(s), s)
            shift, _ = basis_shift(self.steady, z, p, start, duration, s)
            delta, _ = net.grid(z, s, ph.normalize(p), ph.context(base, p))
            exponent = ph.z.new_tensor([1., 2. if i == 0 else 1.])
            value = value+shift+duration/ph.c['K_TIME']*s[None, :, None, None]**exponent*delta
            end, _ = basis_shift(self.steady, z, p, start, duration, ph.z.new_ones(1))
            base = base+end[:, 0]+duration/ph.c['K_TIME']*net.terminal(z, ph.normalize(p), ph.context(base, p))
            start += duration
        return value

    def evaluate(self, z, tau, p):
        y = self.states(z, tau, p); ph = self.physics
        return torch.stack([y[..., 0]*ph.c['G0_star']*ph.c['K_FLOW'],
            ph.c['h_pc']+ph.c['Cp_pc']/ph.c['beta_pc']*p[:, None, None, 0]*(y[..., 1]-1)], -1)


class Batch:
    def __init__(self, family, p, t0, duration, s, base=None):
        ph = family.physics
        self.p, self.s, self.pn = p, s, ph.normalize(p)
        self.ds = duration/ph.c['K_TIME']
        self.exponent = ph.z.new_tensor([1., 2. if t0 == 0 else 1.])
        with torch.no_grad():
            self.base = family.profile(ph.zg, p).detach() if base is None else base
            self.context = ph.context(self.base, p)
            _, self.dp, self.rho_in = ph.cold(p)
            self.q = ph.power(t0+duration*s, p)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
            shifts, derivatives = [], []
            for pp in p.split(64):
                b, bd = basis_shift(family.steady, ph.zg, pp, t0, duration, s)
                shifts.append(b); derivatives.append(bd)
            self.shift = torch.cat(shifts).detach(); self.shift_t = torch.cat(derivatives).detach()

    def states(self, ph, net):
        delta, dd = net.grid(ph.zg, self.s, self.pn, self.context)
        ss = self.s[None, :, None, None]
        y = self.base[:, None]+self.shift+self.ds*ss**self.exponent*delta
        yt = self.shift_t+self.exponent*ss**(self.exponent-1)*delta+ss**self.exponent*dd
        return y, yt

    def parts(self, ph, net):
        y, yt = self.states(ph, net)
        return ph.residual(y, yt, self.p, self.q, self.dp, self.rho_in)


def metrics(ph, net, batches):
    worst = 0.; inside = True
    with torch.no_grad():
        for b in batches:
            parts = b.parts(ph, net)
            value = float(v13.case_loss(parts).max())
            worst = max(worst, value) if math.isfinite(value) else math.inf
            inside = inside and bool(((parts[3] >= ph.c['h_lo']) & (parts[3] <= ph.c['h_hi'])).all())
    return worst, inside


def save_family(family, output, records, steady_hash):
    out = Path(output); (out/'networks').mkdir(exist_ok=True)
    files = []
    for i, net in enumerate(family.nets):
        name = f'networks/window_{i:06d}.pt'; files.append(name)
        if not (out/name).exists():
            torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()}, out/name)
    ck = dict(revision=REVISION, physics_hash=family.physics.fingerprint, steady_hash=steady_hash,
              arch=family.arch, durations=family.durations, elapsed=family.elapsed,
              network_files=files, records=records, target=1e-7, bounds=v13.BOUNDS)
    torch.save(ck, out/'family.tmp'); (out/'family.tmp').replace(out/'family.pt')


def train_dynamic(ph, steady, rows, output, duration=20., budget=3000, window=.5):
    if duration > 20 or duration <= 0: raise ValueError('This first validation experiment is restricted to 0–20 s')
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    if (out/'family.pt').exists(): raise FileExistsError('Choose a fresh experiment output directory')
    steady_hash = hashlib.sha256((out/'steady.pt').read_bytes()).hexdigest()
    torch.manual_seed(1301)
    family = Family(ph, steady); records = []
    p = v13.parameters(ph, rows, 512, 1301)
    pv = v13.parameters(ph, rows, 4096, 1302, False)
    pv = torch.cat([pv, torch.cartesian_prod(*[torch.linspace(*b, 11, device=ph.z.device, dtype=ph.z.dtype) for b in v13.BOUNDS])])
    # Dense time samples in the optimization as well as independent acceptance.
    s = torch.linspace(0, 1, 26, device=ph.z.device, dtype=ph.z.dtype)
    sv = torch.cat([ph.z.new_zeros(1), (torch.arange(29, device=ph.z.device, dtype=ph.z.dtype)+.37)/29, ph.z.new_ones(1)])
    with torch.no_grad(): cache = {'train':ph.initial(ph.zg, p), 'val':ph.initial(ph.zg, pv)}
    next_window = window
    while family.elapsed < duration-1e-10:
        dt = min(next_window, duration-family.elapsed)
        if family.elapsed < 10 < family.elapsed+dt: dt = 10-family.elapsed
        while True:
            began = time.perf_counter()
            tr = Batch(family, p, family.elapsed, dt, s, cache['train'])
            va = [Batch(family, pp, family.elapsed, dt, sv, bb) for pp, bb in zip(pv.split(128), cache['val'].split(128))]
            net = TransientNet(**family.arch,t0=family.elapsed,duration=dt).to(ph.z)
            if family.nets: net.load_state_dict(family.nets[-1].state_dict())
            loss_fn = torch.compile(lambda: v13.objective(ph, net, tr), fullgraph=True)
            opt = torch.optim.LBFGS(net.parameters(), max_iter=100, history_size=100,
                                  tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad(set_to_none=True); loss = loss_fn(); loss.backward(); return loss
            best = math.inf; best_weights = None
            for step in range(0, budget, 100):
                opt.step(closure)
                if step % 500 == 0 or step+100 >= budget:
                    worst, inside = metrics(ph, net, [tr, *va])
                    print(json.dumps(dict(stage='dynamic_optimizer', t0=family.elapsed, dt=dt,
                                          steps=step+100, maximum=worst)), flush=True)
                    if worst < best:
                        best = worst; best_weights = {k:v.detach().clone() for k,v in net.state_dict().items()}
                    if worst <= 7e-8 and inside: break
            net.load_state_dict(best_weights)
            worst, inside = metrics(ph, net, [tr, *va])
            fresh_max = None
            if worst <= 1e-7 and inside:
                # Held-out audit is never optimized against within this attempt.
                pf = v13.parameters(ph, rows, 8192, 809911+len(family.nets), False)
                pf = torch.cat([pf, torch.cartesian_prod(*[torch.linspace(*b, 17, device=ph.z.device, dtype=ph.z.dtype) for b in v13.BOUNDS])])
                fresh_max = 0.
                sf = torch.linspace(0, 1, 33, device=ph.z.device, dtype=ph.z.dtype)
                for pp in pf.split(64):
                    audit = Batch(family, pp, family.elapsed, dt, sf)
                    m, ok = metrics(ph, net, [audit]); fresh_max = max(fresh_max, m); inside = inside and ok
                worst = max(worst, fresh_max)
            record = dict(t0=family.elapsed, t1=family.elapsed+dt, max_case_loss=worst,
                          fresh_max=fresh_max, inside_EOS=inside, seconds=time.perf_counter()-began,
                          accepted=worst <= 1e-7 and inside, optimizer_steps=step+100)
            records.append(record); print(json.dumps(record), flush=True)
            (out/'progress.tmp').write_text(json.dumps(records, indent=2)); (out/'progress.tmp').replace(out/'progress.json')
            if record['accepted']: break
            torch.save(net.state_dict(), out/'rejected_window.pt')
            if dt/2 < .025-1e-12:
                save_family(family, out, records, steady_hash)
                raise RuntimeError('Experimental dynamic residual gate failed; accepted prefix preserved')
            dt /= 2
        with torch.no_grad():
            for label, pp in [('train', p), ('val', pv)]:
                pieces = []
                for ppart, bpart in zip(pp.split(128), cache[label].split(128)):
                    bb = Batch(family, ppart, family.elapsed, dt, ph.z.new_ones(1), bpart)
                    pieces.append(bb.states(ph, net)[0][:, 0])
                cache[label] = torch.cat(pieces)
        family.nets.append(net.requires_grad_(False)); family.durations.append(dt); family.elapsed += dt
        save_family(family, out, records, steady_hash)
        next_window = min(window, dt*1.5 if step < budget*.4 and worst < 7e-8 else dt)
    return family, records


def load_family(ph, output):
    out = Path(output)
    ck = torch.load(out/'family.pt', map_location='cpu', weights_only=True)
    fingerprint = hashlib.sha256((out/'steady.pt').read_bytes()).hexdigest()
    if (ck['revision'] != REVISION or ck['physics_hash'] != ph.fingerprint
            or ck['steady_hash'] != fingerprint or ck['bounds'] != v13.BOUNDS):
        raise ValueError('Checkpoint physics, basis, or parameter domain mismatch')
    family = Family(ph, load_equilibrium(ph, out/'steady.pt'), ck['arch'])
    for index,name in enumerate(ck['network_files']):
        path = (out/name).resolve()
        if not path.is_relative_to(out.resolve()): raise ValueError('Invalid network path')
        net = TransientNet(**family.arch,t0=sum(ck['durations'][:index]),duration=ck['durations'][index]).to(ph.z)
        net.load_state_dict(torch.load(path, map_location=ph.z.device, weights_only=True))
        family.nets.append(net.requires_grad_(False))
    family.durations = ck['durations']; family.elapsed = ck['elapsed']
    return family
