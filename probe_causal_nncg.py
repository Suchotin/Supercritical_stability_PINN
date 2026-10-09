"""Paired, bounded L-BFGS/NNCG polish of the same rejected neural window.

Does not modify accepted histories. All trainable neural weights participate.
Fixed training points and fixed weights make a deterministic smooth objective.
Full validation chooses the best iterate; a new audit is used only at the end.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import torch
from torch import nn
from torch.func import functional_call, grad_and_value, grad
import v13_parametric_verified as core
from v13_churkin_domain import Physics, Domain
from v13_training_v2 import unique_parameters
from run_causal_stable_transfer import construct
from run_resumed_robust import batch
from v13_nncg import NysNewtonCG, NNCGConfig


class NeuralResidual(nn.Module):
    def __init__(self, ph, net):
        super().__init__()
        self.net = net
        self.ph = ph
        # The inherited base is identically zero and frozen in this cold branch.
        # Omitting its evaluation is algebraically exact, not a model change.
        assert not any(p.requires_grad for p in net.base.parameters())
        assert bool((net.base.space[-1].weight == 0).all() and
                    (net.base.space[-1].bias == 0).all())

    def forward(self, p, pn, base, context, q, dp, rho_in, s, ds, exponent):
        delta, derivative = self.net.correction_grid(self.ph.zg, s, pn, context)
        ss = s[None, :, None, None]
        # This oracle polishes continuation windows (both exponents are 1).
        # Use the explicit, equivalent products for the continuation ansatz.
        y = base[:, None]+ds*ss*delta
        yt = delta+ss*derivative
        return core.case_loss(self.ph.residual(y, yt, p, q, dp, rho_in))


class WindowOracle:
    def __init__(self, ph, net, batches, weights, compile=True, power=1):
        assert all(bool((b.exponent == 1).all()) for b in batches), 'Continuation windows only'
        self.net = net
        self.module = NeuralResidual(ph, net)
        self.names, self.params = zip(*[(n, p) for n, p in self.module.named_parameters() if p.requires_grad])
        self.sizes = [p.numel() for p in self.params]
        self.x0 = torch.cat([p.detach().flatten() for p in self.params])
        self.data = [tuple(getattr(b, key) for key in
                           ('p','pn','base','context','q','dp','rho_in','s','ds','exponent'))
                     for b in batches]
        self.weights = weights
        def loss(x, data, weight):
            replacements = {n: v.view_as(p) for n, p, v in
                            zip(self.names, self.params, x.split(self.sizes))}
            values = functional_call(self.module, replacements, data, strict=False)
            return ((values/1e-7)**power*weight).sum()
        vg = grad_and_value(loss)
        def hv(x, v, data, weight):
            return grad(lambda xx: (vg(xx, data, weight)[0]*v).sum())(x)
        self._value = torch.compile(loss, fullgraph=True) if compile else loss
        self._vg = torch.compile(vg, fullgraph=True) if compile else vg
        self._hvp = torch.compile(hv, fullgraph=True) if compile else hv

    def value(self, x):
        with torch.no_grad():
            return sum(self._value(x, data, w) for data, w in zip(self.data, self.weights)).detach()

    def value_grad(self, x):
        value, gradient = x.new_zeros(()), torch.zeros_like(x)
        for data, weight in zip(self.data, self.weights):
            g, v = self._vg(x, data, weight)
            gradient += g.detach()
            value += v.detach()
        return value, gradient

    def hvp(self, x, v):
        result = torch.zeros_like(x)
        for data, weight in zip(self.data, self.weights):
            result += self._hvp(x, v, data, weight).detach()
        return result

    def install(self, x):
        with torch.no_grad():
            for param, value in zip(self.params, x.split(self.sizes)):
                param.copy_(value.reshape_as(param))


def load_problem(source, device):
    ph, domain = Physics(device=device), Domain()
    ck = json.loads((source/'family.json').read_text())
    assert ck['physics_hash'] == ph.fingerprint and ck['domain_hash'] == domain.digest
    family = core.NeuralFamily(ph)
    for name, arch in zip(ck['network_files'], ck['architectures']):
        net = construct(ph, arch)
        net.load_state_dict(torch.load(source/name, map_location=device, weights_only=True))
        family.nets.append(net.requires_grad_(False))
    family.dts, family.elapsed = ck['dts'], ck['elapsed']
    row = json.loads((source/'result.json').read_text())['last']
    assert abs(row['t0']-family.elapsed) < 1e-10 and not row['accepted']
    net = construct(ph, ck['architectures'][-1])
    net.load_state_dict(torch.load(source/'rejected.pt', map_location=device, weights_only=True))
    net.requires_grad_(True)
    net.base.requires_grad_(False)
    dt = row['t1']-row['t0']
    assert abs(float(net.dt_star)*ph.c['K_TIME']-dt) < 1e-12
    return ph, domain, family, net, dt


def evaluate(ph, net, batches):
    values = []
    inside = True
    with torch.no_grad():
        for b in batches:
            parts = b.parts(ph, net)
            values.append(core.case_loss(parts))
            h = parts[3]
            inside &= bool(torch.isfinite(h).all() and
                           ((h >= ph.c['h_lo']) & (h <= ph.c['h_hi'])).all())
    losses = torch.cat(values)
    return dict(mean=float(losses.mean()), maximum=float(losses.max()),
                inside_EOS=inside, finite=bool(torch.isfinite(losses).all())), losses


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='results_causal_stable_transfer_20260915')
    ap.add_argument('--output', default='results_causal_nncg_20260915')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--chunk', type=int, default=128)
    ap.add_argument('--seconds', type=float, default=180)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--cg', type=int, default=80)
    ap.add_argument('--mu', type=float, default=.1)
    ap.add_argument('--objective', choices=['fixed_tail','power4'], default='fixed_tail')
    ap.add_argument('--no-compile', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(150926)
    out, source = Path(args.output), Path(args.source)
    out.mkdir(exist_ok=False)
    source_hash = hashlib.sha256((source/'family.json').read_bytes()).hexdigest()
    ph, domain, family, net, dt = load_problem(source, args.device)
    tp = unique_parameters(torch.cat([domain.sample(ph,2472,1815311,8),
                torch.load('results_parametric_churkin_hull_20260914/counterexamples.pt',
                           map_location=args.device, weights_only=True)]))
    assert bool(domain.contains(tp).all())
    s = torch.linspace(0, 1, 33, device=args.device)
    if args.smoke:
        tp = tp[::max(1,len(tp)//args.chunk)][:args.chunk]
    fulltr = [batch(family,p,family.elapsed,dt,s) for p in tp.split(args.chunk)]
    _, train_losses = evaluate(ph,net,fulltr)
    # Exactly the current tail objective with its active set frozen at the
    # common initial iterate. The other regimes retain a positive 2% weight.
    weights = torch.full_like(train_losses, .02/len(tp))
    weights[train_losses.topk(min(64,len(tp))).indices] += 1/min(64,len(tp))
    if args.objective == 'power4':
        weights.fill_(1/len(tp))
    weights /= weights.sum()
    packed, ws = [], []
    for pp, ww in zip(tp.split(args.chunk), weights.split(args.chunk)):
        missing = args.chunk-len(pp)
        if missing:
            pp = torch.cat([pp,pp[-1:].expand(missing,-1)])
            ww = torch.cat([ww,ww.new_zeros(missing)])
        packed.append(batch(family,pp,family.elapsed,dt,s))
        ws.append(ww)
    print(json.dumps(dict(stage='loaded',t0=family.elapsed,dt=dt,cases=len(tp),
                          effective_cases=float(1/weights.square().sum()))),flush=True)
    oracle = WindowOracle(ph, net, packed, ws, not args.no_compile,
                          power=4 if args.objective=='power4' else 1)
    x0 = oracle.x0
    start = time.perf_counter()
    v0,g0 = oracle.value_grad(x0)
    print(json.dumps(dict(stage='gradient_ready',seconds=time.perf_counter()-start,
                          value=float(v0),parameters=x0.numel())),flush=True)
    gen = torch.Generator(device=args.device).manual_seed(715)
    direction = torch.randn(x0.shape,device=args.device,dtype=x0.dtype,generator=gen)
    direction /= direction.norm()
    hv = oracle.hvp(x0,direction)
    eps = 1e-6
    fd = (oracle.value_grad(x0+eps*direction)[1]-oracle.value_grad(x0-eps*direction)[1])/(2*eps)
    hcheck = float((hv-fd).norm()/hv.norm().clamp_min(1e-30))
    direction2 = torch.roll(direction,17)
    hv2 = oracle.hvp(x0,direction2)
    symmetry = float(abs(direction2@hv-direction@hv2)/
                     torch.maximum(abs(direction2@hv),abs(direction@hv2)).clamp_min(1e-30))
    prepare = time.perf_counter()-start
    check = dict(stage='derivatives_checked',seconds=prepare,hvp_fd_relative=hcheck,
                 hessian_symmetry_relative=symmetry,objective=float(oracle.value(x0)))
    print(json.dumps(check),flush=True)
    write_json(out/'derivative_check.json',check)
    # EOS interpolation is piecewise polynomial; finite differences can cross
    # a knot. A large discrepancy is investigated rather than ignored.
    if not (hcheck<5e-3 and symmetry<1e-7):
        raise RuntimeError('Hessian verification failed')
    if args.smoke:
        return
    vp = domain.sample(ph,5427,1815312,10)
    sv = torch.cat([s[:1],(torch.arange(31,device=args.device)+.419)/31,s[-1:]])
    vb = [batch(family,p,family.elapsed,dt,sv) for p in vp.split(256)]
    all_checks = [*fulltr,*vb]
    initial,_ = evaluate(ph,net,all_checks)
    print(json.dumps(dict(stage='initial',**initial)),flush=True)
    results = {}
    for method in ('nncg','lbfgs'):
        oracle.install(x0)
        x = x0.clone()
        best, metric = x.clone(), initial.copy()
        best_max = metric['maximum']
        records = []
        if method == 'nncg':
            opt = NysNewtonCG(oracle,x,NNCGConfig(rank=args.rank,damping=args.mu,cg_max=args.cg))
        else:
            x = nn.Parameter(x)
            opt = torch.optim.LBFGS([x],max_iter=25,history_size=60,tolerance_grad=1e-11,
                                   tolerance_change=1e-15,line_search_fn='strong_wolfe')
        torch.cuda.reset_peak_memory_stats() if args.device.startswith('cuda') else None
        began = time.perf_counter()
        for i in range(args.steps if method=='nncg' else 1000):
            if method == 'nncg':
                x,row = opt.step(x)
            else:
                calls = [0]
                def closure():
                    opt.zero_grad(set_to_none=True)
                    value,gradient = oracle.value_grad(x.detach())
                    x.grad = gradient
                    calls[0] += 1
                    return value
                before=float(oracle.value(x.detach()))
                opt.step(closure)
                row=dict(iteration=i+1,loss=before,next_loss=float(oracle.value(x.detach())),
                         closures=calls[0])
            oracle.install(x.detach())
            current,_ = evaluate(ph,net,all_checks)
            if current['finite'] and current['inside_EOS'] and current['maximum']<best_max:
                best_max=current['maximum'];best=x.detach().clone();metric=current
            row.update(method=method,current_max=current['maximum'],best_max=best_max,
                       elapsed=time.perf_counter()-began)
            records.append(row)
            print(json.dumps(row),flush=True)
            write_json(out/(method+'_progress.json'),records)
            if best_max<=.95e-7 or time.perf_counter()-began>=args.seconds:
                break
            if method=='nncg' and not row['accepted']:
                break
        elapsed = time.perf_counter()-began
        oracle.install(best)
        # Shared held-out set for paired comparison, never used in optimization.
        fp=domain.sample(ph,13105,19151501,18)
        sf=torch.cat([s[:1],(torch.arange(63,device=args.device)+.317)/63,s[-1:]])
        fresh,_=evaluate(ph,net,[batch(family,p,family.elapsed,dt,sf) for p in fp.split(256)])
        passed=max(metric['maximum'],fresh['maximum'])<=1e-7 and metric['inside_EOS'] and fresh['inside_EOS'] and fresh['finite']
        result=dict(method=method,initial=initial,validation=metric,fresh=fresh,
                    passed=passed,seconds=elapsed,iterations=len(records),
                    final_objective=float(oracle.value(best)),
                    peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30 if args.device.startswith('cuda') else None)
        results[method]=result
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/(method+'_candidate.pt'))
        write_json(out/(method+'_result.json'),result)
        print('RESULT',json.dumps(result),flush=True)
    assert hashlib.sha256((source/'family.json').read_bytes()).hexdigest()==source_hash
    report=dict(source=str(source),source_manifest_sha256=source_hash,t0=family.elapsed,dt=dt,
                training_cases=len(tp),validation_cases=len(vp),fresh_cases=13105,
                times=dict(train=33,validation=33,fresh=65),fresh_seed=19151501,
                objective=('mean of fourth powers of normalized per-case physical losses'
                           if args.objective=='power4' else
                           'fixed initial top64 mean + 0.02 whole-training mean, normalized'),
                initial_weights_sha256=hashlib.sha256(x0.cpu().numpy().tobytes()).hexdigest(),
                config=vars(args),preparation_seconds=prepare,derivative_check=check,results=results,
                note='No candidate automatically appended to accepted history; finite sampled audit only.')
    write_json(out/'comparison.json',report)


if __name__=='__main__':
    main()
