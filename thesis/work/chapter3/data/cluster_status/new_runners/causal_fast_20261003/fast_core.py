"""Exact archived neural prefix and bounded all-weight C1 optimization.

No fitted prefix, ODE stepping, reference flow labels, or stationary predictor.
Old neural functions remain evaluable at arbitrary z. Training coordinates are
cached exactly, including the inherited time derivative.
"""
import copy
import math
import time
import numpy as np
import torch
from torch import nn
from c1_network import FORMAT, Window, ResidualVector, context, endpoint
from v13_nncg import NNCGConfig, NysNewtonCG


class ExactPrefix(nn.Module):
    def __init__(self, ns, checkpoint, future=()):
        super().__init__()
        self.ns = ns
        self.initial = ns['SteadyProfile'](checkpoint['initial_g'], checkpoint['initial_q'], ns)
        self.initial.shift = checkpoint['initial_shift']
        self.archived = [(w, float(f), 'legacy') for w, f in zip(checkpoint['windows'], checkpoint['factors'])]
        self.archived += [(r['weights'], float(r['factor']), FORMAT) for r in future]
        self.cache = None
        self.last = None

    def network(self, weights):
        net = self.ns['SeparableMLP'](weights['space.0.weight'].shape[0], 2).to(
            device=self.ns['device'], dtype=self.ns['dtype'])
        net.load_state_dict(weights)
        return net.eval().requires_grad_(False)

    def evaluate(self, z):
        value, slope = self.initial(z), torch.zeros((len(z), 2), device=z.device, dtype=z.dtype)
        net = None
        for i, (weights, factor, mode) in enumerate(self.archived):
            if net is None:
                net = self.network(weights)
            else:
                net.load_state_dict(weights)
            x = context(self.ns, value)
            if mode == FORMAT or i == len(self.archived)-1 or self.archived[i+1][2] == FORMAT:
                end, deriv = endpoint(net, z, x)
            else:
                end, deriv = net(z, torch.ones_like(z), x), 0.
            if mode == 'legacy':
                value, slope = value+factor*end, end+deriv
            elif mode == FORMAT:
                value, slope = value+factor*(slope+end), slope+2*end+deriv
            else:
                raise ValueError('Unknown network format')
            # Spatial autograd needs independent parameter versions during replay.
            if z.requires_grad and i+1 < len(self.archived):
                net = None
        return value, slope

    def warm(self):
        ns = self.ns
        z = torch.unique(torch.cat([torch.zeros(1, 1, device=ns['device'], dtype=ns['dtype']),
            ns['zp_t'], torch.linspace(0, 1, 257, device=ns['device'], dtype=ns['dtype']).reshape(-1, 1)]))
        with torch.no_grad():
            value, slope = self.evaluate(z[:, None])
        self.cache = (z, value.detach(), slope.detach())
        self.last = self.network(self.archived[-1][0]) if self.archived else None

    def pair(self, z):
        if not z.requires_grad and self.cache is not None:
            nodes, value, slope = self.cache
            ids = torch.searchsorted(nodes, z.reshape(-1)).clamp_max(len(nodes)-1)
            if torch.equal(nodes[ids], z.reshape(-1)):
                return value[ids], slope[ids]
        return self.evaluate(z)

    def forward(self, z):
        return self.pair(z)[0]

    def append(self, model):
        weights = {k:v.detach().cpu().clone() for k,v in model.correction.state_dict().items()}
        if self.cache is not None:
            z, value, slope = self.cache
            with torch.no_grad():
                end, deriv = endpoint(model.correction, z[:, None], context(self.ns, value))
                self.cache = (z, (value+model.dt*(slope+end)).detach(), (slope+2*end+deriv).detach())
        self.archived.append((weights, model.dt, FORMAT))
        self.last = copy.deepcopy(model.correction).eval().requires_grad_(False)
        return weights


class Deadline(Exception):
    pass


def reuse_trial(old, new):
    """Exactly restrict a rejected C1 network to a shorter window, for warm start."""
    assert old.t0 == new.t0 and 0 < new.dt <= old.dt
    ratio = new.dt / old.dt
    new.correction.load_state_dict(old.correction.state_dict())
    with torch.no_grad():
        first, last = new.correction.time[0], new.correction.time[-1]
        # The network takes x=2*s-1, so x_old=ratio*x_new+(ratio-1).
        first.bias.add_(first.weight[:, 0] * (ratio-1))
        first.weight.mul_(ratio)
        # dt_old*s_old**2 = dt_new*s_new**2*ratio.
        last.weight.mul_(ratio)
        last.bias.mul_(ratio)


def losses(problem, x):
    r = problem.components(x)
    row = 2*r[0].square().mean(1)+.5*r[1].square().mean(1)+20*r[2].square()
    return row.mean(), row[-1], row.max()


def train(ns, model, target, quick_seconds=15., full_seconds=35., nncg_seconds=20., heartbeat=lambda **kw: None):
    started = time.perf_counter()
    raw = ResidualVector(ns, model, unit=np.unique(np.r_[np.linspace(0, 1, 33),
                          (np.polynomial.legendre.leggauss(24)[0]+1)/2]))
    check = ResidualVector(ns, model, unit=np.linspace(0, 1, 98))
    flat = nn.Parameter(raw.initial.clone())
    # Units are unchanged. A modest extra endpoint weight reduces inherited defects.
    def objective(x):
        mean, end, _ = losses(raw, x)
        return (mean+.25*end)*1e6
    def score(x):
        with torch.no_grad():
            a = losses(raw, x); b = losses(check, x)
            return max(float(a[0]),float(b[0]),float(b[1]),float(b[2])/10)
    best_x, best = flat.detach().clone(), score(flat)
    initial = best
    if not math.isfinite(best):
        return dict(loss=best, initial_loss=best, seconds=time.perf_counter()-started,
                    calls=0, stop='nonfinite_initial', nncg=None)
    goal = min(.8*target, max(1e-14, .95*best))
    opt = torch.optim.LBFGS([flat], lr=1., max_iter=20, max_eval=28, history_size=40,
                           tolerance_grad=1e-11, tolerance_change=1e-15, line_search_fn='strong_wolfe')
    calls, stop, extra = 0, 'quick_budget', None
    deadline = time.perf_counter()+quick_seconds
    def closure():
        nonlocal calls
        if time.perf_counter()>deadline:
            raise Deadline()
        calls += 1
        opt.zero_grad(set_to_none=True)
        loss = objective(flat)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError()
        loss.backward()
        return loss
    def stage(chunks, label):
        nonlocal best, best_x, stop
        previous, plateau = best, 0
        try:
            for _ in range(chunks):
                opt.step(closure)
                value = score(flat)
                if math.isfinite(value) and value<best:
                    best, best_x = value, flat.detach().clone()
                heartbeat(stage=label, calls=calls, loss=best, target=target,
                          seconds=time.perf_counter()-started)
                if best<=goal:
                    stop='target'; break
                plateau = plateau+1 if best>=previous*.999 else 0
                previous=best
                if plateau>=3:
                    stop='plateau'; break
        except Deadline:
            stop='wall_budget'
        except (FloatingPointError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and 'out of memory' not in str(error).lower():
                raise
            stop='nonfinite_trial'
        with torch.no_grad():
            flat.copy_(best_x)
    stage(10, 'quick_lbfgs')
    promising = best<.95*initial or best<2*target
    if best>goal and promising:
        deadline=time.perf_counter()+full_seconds
        stage(30, 'full_lbfgs')
    if best>goal and promising and nncg_seconds>0:
        deadline=time.perf_counter()+nncg_seconds
        class Oracle:
            def check(self):
                if time.perf_counter()>deadline: raise Deadline()
            def value(self,x):
                self.check()
                with torch.no_grad(): return objective(x).detach()
            def value_grad(self,x):
                self.check();xx=x.detach().requires_grad_(True);l=objective(xx)
                return l.detach(),torch.autograd.grad(l,xx)[0].detach()
            def hvp(self,x,v):
                self.check();xx=x.detach().requires_grad_(True)
                g=torch.autograd.grad(objective(xx),xx,create_graph=True)[0]
                return torch.autograd.grad((g*v).sum(),xx)[0].detach()
        optn=NysNewtonCG(Oracle(),best_x,NNCGConfig(rank=12,refresh=5,cg_max=40,
                          line_search_max=10,damping_retries=2))
        current=best_x.clone();steps=0
        try:
            for steps in range(40):
                current, extra=optn.step(current)
                value=score(current)
                if math.isfinite(value) and value<best: best,best_x=value,current.clone()
                heartbeat(stage='nncg',steps=steps+1,loss=best,target=target,
                          seconds=time.perf_counter()-started)
                if best<=goal: break
        except Deadline:
            stop='nncg_budget'
        except (FloatingPointError, torch.linalg.LinAlgError):
            stop='nncg_numerical_trial'
        extra=dict(steps=steps+1,last=extra)
    raw.install(best_x)
    return dict(loss=best,initial_loss=initial,seconds=time.perf_counter()-started,
                calls=calls,stop=stop,nncg=extra,promising=promising,goal=goal)


def audit(ns, model, seed=9173, n=257):
    rng=np.random.default_rng(seed)
    unit=np.unique(np.r_[np.linspace(0,1,n),rng.random(n//2)])
    p=ResidualVector(ns,model,unit=unit)
    with torch.no_grad():
        rr=p.components(p.initial);y,_=p.fields(p.initial);c=ns['case_fv']
        g,h=c.G0_star*y[:,:,0],ns['h_in']+c.nspc*y[:,:,1]
        gf,_=ns['transport_face_fluxes'](g[:,1:],h[:,1:],g[:,:1],ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],ns['UPWIND'])
        v=2*rr[0].square().mean(1)+.5*rr[1].square().mean(1)+20*rr[2].square()
        finite=all(bool(torch.isfinite(a).all()) for a in [v,g,h,gf])
        low,high=float(h[:,1:].min()),float(h[:,1:].max())
        forward=bool(g.min()>0 and gf.min()>0)
        result=dict(finite=finite,loss=float(v.mean()) if finite else None,
            endpoint_loss=float(v[-1]) if finite else None,peak=float(v.max()) if finite else None,
            inside_tabulated_EOS=ns['tab'].h_lo<=low<=high<=ns['tab'].h_hi,
            forward_flow=forward,min_flow_kg_s=float(torch.minimum(g.min(),gf.min()))*ns['K_FLOW'],
            hstar_min=low,hstar_max=high,times=len(unit),
            parts=[float(a.square().mean()) for a in rr],maximum=[float(a.abs().max()) for a in rr])
        if 'kirillov74' in ns:
            result['wall_closure']=ns['kirillov74'].audit(c.rho_pc*c.w0*torch.sqrt(g[:,1:]**2+1e-12),h[:,1:],p.power)
    return result


def verify(ns, profile, model):
    z=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
    t=torch.full_like(z,model.t0)
    y,dy=torch.func.jvp(lambda tt:torch.cat(model(z,tt)[:2],1),(t,),(torch.ones_like(t),))
    base,slope=profile.pair(z)
    c0=float((y-base).abs().max());c1=float((dy-slope).abs().max())
    assert c0<1e-12 and c1<1e-8,(c0,c1)
    p=ResidualVector(ns,model,nt=9)
    original=ns['lsfvp_residuals'](model,model.t0+model.dt*p.s)[:3]
    actual=p.components(p.initial)
    parity=max(float((a-b).detach().abs().max()) for a,b in zip(original,actual))
    scale=max(1.,max(float(a.detach().abs().max()) for a in original))
    assert parity<2e-9*scale,parity
    return dict(value_join=c0,derivative_join=c1,residual_parity=parity)
