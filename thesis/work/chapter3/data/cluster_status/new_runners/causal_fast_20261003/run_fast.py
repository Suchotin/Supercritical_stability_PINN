"""Versioned, resumable C1 PINN continuation from an immutable legacy prefix."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib
import json
import math
import os
import signal
import sys
import time
import numpy as np
import torch

from c1_network import FORMAT, Window, ResidualVector
from fast_core import ExactPrefix, audit, train, verify, reuse_trial
from adaptive_gate import AdaptiveAcceptance, physical_failure

VERSION='causal-fast-c1-archive-v1'


def json_safe(value):
    if isinstance(value, dict):
        return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(p, data):
    p=Path(p);q=p.with_name(p.name+'.writing')
    q.write_text(json.dumps(json_safe(data),indent=2,allow_nan=False)+'\n');os.replace(q,p)


def atomic_torch(p, data):
    p=Path(p);q=p.with_name(p.name+'.writing')
    with q.open('wb') as f:
        torch.save(data,f);f.flush();os.fsync(f.fileno())
    os.replace(q,p)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--duration',type=float,required=True)
    parser.add_argument('--window',type=float,default=.25)
    parser.add_argument('--max-window',type=float,default=1.)
    parser.add_argument('--min-window',type=float,default=.0078125)
    parser.add_argument('--quick-seconds',type=float,default=15.)
    parser.add_argument('--full-seconds',type=float,default=35.)
    parser.add_argument('--nncg-seconds',type=float,default=20.)
    parser.add_argument('--max-new-windows',type=int,default=1000000)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if args.device.startswith('cuda') and visible not in ('0','1','3'):
        raise RuntimeError('Specify exactly one authorized physical GPU: 0, 1 or 3')
    torch.set_num_threads(2);torch.manual_seed(742)
    bundle=args.bundle.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(bundle));core=importlib.import_module('run_cold')
    source=out/'source.pt';policy_file=out/'source_acceptance_policy.json'
    if not source.exists():
        raw=args.source.read_bytes();q=source.with_suffix('.writing');q.write_bytes(raw);q.replace(source)
        policy=json.loads(args.source.with_name('acceptance_policy.json').read_text())
        atomic_json(policy_file,policy)
    ck=torch.load(source,map_location='cpu',weights_only=True)
    core.assert_checkpoint_physics(ck)
    assert ck['source_signature']==core.physics_signature()
    assert ck['network_kind']=='separable' and not ck.get('window_modes')
    source_hash=digest(source);future=[];records=[];trace=ck['trace'].numpy().copy()
    checkpoint=out/'continuous_networks.pt';proposed=args.window
    saved=json.loads(policy_file.read_text());t=float(trace[-1,0])
    if checkpoint.exists():
        current=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert current['network_format']==VERSION and current['source_sha256']==source_hash
        assert current['base_physics_id']==ck['physics_id']
        future=current['future'];records=current['diagnostics'];trace=current['trace'].numpy()
        saved=current['acceptance_policy'];t=current['accepted_tau_s'];proposed=current['next_window']
    ns=core.load_physics(args.device);ns['physics'].forcing=ns['forcing']
    gate=AdaptiveAcceptance(saved=saved,require_wall='kirillov74' in ns)
    gate.persist=lambda:atomic_json(out/'acceptance_policy.json',gate.snapshot())
    gate.emit=lambda row:print(json.dumps(row),flush=True)
    gate.persist()
    manifest=dict(version=VERSION,base_physics_id=ck['physics_id'],physics_id=ck['physics_id']+'::'+VERSION,
        source_signature=ck['source_signature'],source_sha256=source_hash,source_path=str(args.source),
        base_windows=len(ck['windows']),n_control_volumes=ns['N_P'],source_end_churkin_s=float(ck['trace'][-1,0])+2,
        gpu=visible,pid=os.getpid(),duration=args.duration,window=args.window,max_window=args.max_window,
        min_window=args.min_window,eos_table_sha256=ns['eos25_ext'].fingerprint,
        architecture='C1 continuous space/time neural correction; exact cached terminal value and slope',
        prefix='immutable original networks, no interpolation or fitted replacement',
        optimizer='bounded quick L-BFGS, conditional full L-BFGS and NNCG',
        budgets=[args.quick_seconds,args.full_seconds,args.nncg_seconds],
        code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    atomic_json(out/'manifest.json',manifest)
    def status(name,**extra):
        atomic_json(out/'state.json',dict(status=name,pid=os.getpid(),updated_unix=time.time(),
            accepted_tau_s=t,accepted_churkin_s=t+2,target_tau_s=args.duration,
            windows=len(ck['windows'])+len(future),new_windows=len(future),
            acceptance_target=gate.current,physical_failure=gate.stop_reason,**extra))
    status('restoring_prefix')
    start=time.perf_counter();profile=ExactPrefix(ns,ck,future);profile.warm()
    if checkpoint.exists() and 'terminal_z' in current:
        z=current['terminal_z'].to(device=ns['device'],dtype=ns['dtype'])
        value,slope=profile.pair(z.reshape(-1,1))
        value_error=float((value.cpu()-current['terminal_value']).abs().max())
        slope_error=float((slope.cpu()-current['terminal_slope']).abs().max())
        assert value_error<1e-10 and slope_error<1e-7,(value_error,slope_error)
        atomic_json(out/'restart_verification.json',dict(passed=True,
            value_error=value_error,slope_error=slope_error,accepted_tau_s=t))
    print(json.dumps(dict(event='prefix_ready',seconds=time.perf_counter()-start,windows=len(profile.archived),
        accepted_churkin_s=t+2,physical_gpu=visible)),flush=True)
    # Exact C1 compatibility with the accepted last legacy network, plus FV parity.
    model=Window(profile,t/ns['K_TIME'],args.window/ns['K_TIME'],profile.last)
    verification=verify(ns,profile,model)
    short=Window(profile,model.t0,model.dt/2,profile.last)
    reuse_trial(model,short)
    zz=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
    tt=model.t0+short.dt*zz
    with torch.no_grad():
        reuse_error=max(float((a-b).abs().max()) for a,b in zip(model(zz,tt),short(zz,tt)))
    assert reuse_error<1e-11,reuse_error
    verification['shortened_window_error']=reuse_error
    p=ResidualVector(ns,model,nt=9);x=p.initial.detach().requires_grad_(True)
    g=torch.autograd.grad(p(x).square().sum(),x,create_graph=True)[0]
    v=torch.randn_like(x);v/=v.norm();hv=torch.autograd.grad((g*v).sum(),x)[0]
    def gradient(q):
        q=q.detach().requires_grad_(True)
        return torch.autograd.grad(p(q).square().sum(),q)[0].detach()
    eps=1e-5;fd=(gradient(x+eps*v)-gradient(x-eps*v))/(2*eps)
    error=float((hv-fd).norm()/fd.norm().clamp_min(1e-12))
    assert error<.02,error
    # Compare computational costs using the same C1 model, samples and weights.
    def timed(kind):
        if args.device=='cuda':torch.cuda.synchronize()
        started=time.perf_counter()
        for _ in range(3):
            if kind=='factorized':
                xx=p.initial.clone().requires_grad_(True);l=p(xx).square().sum();torch.autograd.grad(l,xx)
            else:
                model.correction.zero_grad(set_to_none=True)
                l=ns['residual_stats'](ns,model,model.t0+model.dt*p.s)[0];l.backward()
        if args.device=='cuda':torch.cuda.synchronize()
        return (time.perf_counter()-started)/3
    verification.update(hvp_fd_relative=error,direct_call_seconds=timed('direct'),
                        factorized_call_seconds=timed('factorized'),passed=True)
    atomic_json(out/'verification.json',verification)
    print(json.dumps(dict(event='verification',**verification)),flush=True)
    if args.validate_only:
        status('validated');return
    halt=False
    def stopping(sig,frame):
        nonlocal halt
        halt=True
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    def save():
        payload=dict(network_format=VERSION,physics_id=manifest['physics_id'],base_physics_id=ck['physics_id'],
            source_file='source.pt',source_sha256=source_hash,source_signature=ck['source_signature'],
            momentum_flux_coefficient=1.,future=future,trace=torch.from_numpy(trace),diagnostics=records,
            accepted_tau_s=t,next_window=proposed,acceptance_policy=gate.snapshot(),n_particles=ns['N_P'])
        payload.update(zip(['terminal_z','terminal_value','terminal_slope'],
                           [v.detach().cpu() for v in profile.cache]))
        atomic_torch(checkpoint,payload)
        with (out/'trace.npz.writing').open('wb') as f:np.savez(f,trace=trace,physics_id=manifest['physics_id'])
        os.replace(out/'trace.npz.writing',out/'trace.npz')
        atomic_json(out/'diagnostics.json',records)
    save();status('starting')
    try:
        new_this_run=0
        while t<args.duration-1e-9 and not halt and new_this_run<args.max_new_windows:
            ds=min(proposed,args.max_window,args.duration-t)
            for kink in [10.,float(ns['forcing'].tau[-1])]:
                if t+1e-9<kink<t+ds:ds=kink-t
            attempt=0;guess=None
            while not halt:
                torch.manual_seed(742+len(profile.archived))
                model=Window(profile,t/ns['K_TIME'],ds/ns['K_TIME'],profile.last)
                if guess is not None:
                    reuse_trial(guess,model)
                start_verify=verify(ns,profile,model) if len(future)==0 else None
                status('optimizing',window_s=ds,attempt=attempt)
                last_beat=[0.]
                def beat(**row):
                    if time.time()-last_beat[0]>5:
                        atomic_json(out/'optimizer_status.json',dict(updated_unix=time.time(),t0=t,dt=ds,**row))
                        last_beat[0]=time.time()
                metrics=train(ns,model,gate.current,args.quick_seconds,args.full_seconds,args.nncg_seconds,beat)
                checked=audit(ns,model,seed=9173+len(profile.archived)*17+attempt)
                valid=physical_failure(checked,'kirillov74' in ns) is None
                loss=max(metrics['loss'],checked['loss'],checked['endpoint_loss'],checked['peak']/10) if valid else metrics['loss']
                gate.consider(dict(loss=loss),checked,t,ds)
                accepted=bool(valid and math.isfinite(loss) and loss<=gate.current)
                row=dict(t0=t,t1=t+ds,loss=loss if math.isfinite(loss) else None,metrics=metrics,
                    fresh_audit=checked,accepted=accepted,acceptance_target=gate.current,
                    seconds=metrics['seconds'],window_s=ds,initial_join=start_verify)
                row=json_safe(row)
                records.append(row);print(json.dumps(row,allow_nan=False),flush=True)
                if accepted:break
                atomic_json(out/'diagnostics.json',records)
                guess=model
                attempt+=1
                smallest=min(args.min_window,args.duration-t)
                if ds>smallest+1e-12:
                    ds=max(smallest,ds/2)
                elif not valid:
                    save();status('physical_failure',last_audit=checked);return
                # Residual-only failures at minimum retain the approved five-attempt ladder.
            if halt:break
            # Compare exact value/time derivative at unseen-in-training spatial positions.
            z=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
            te=torch.full_like(z,model.t0+model.dt)
            end,slope=torch.func.jvp(lambda tt:torch.cat(model(z,tt)[:2],1),(te,),(torch.ones_like(te),))
            p=ResidualVector(ns,model,unit=np.linspace(0,1,max(11,math.ceil(ds/.05)+1)))
            with torch.no_grad():
                y,_=p.fields(p.initial);g=y[:,:,0]*ns['case_fv'].G0_star;h=ns['h_in']+ns['case_fv'].nspc*y[:,:,1]
                gf,_=ns['transport_face_fluxes'](g[:,1:],h[:,1:],g[:,:1],ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],ns['UPWIND'])
                part=np.c_[t+ds*p.s.cpu().numpy().ravel(),g[:,0].cpu().numpy()*ns['K_FLOW'],gf[:,-1].cpu().numpy()*ns['K_FLOW']]
            weights=profile.append(model)
            a,b=profile.pair(z);c0=float((a-end).abs().max());c1=float((b-slope).abs().max())
            assert c0<1e-10 and c1<1e-7,(c0,c1)
            row.update(value_replay_error=c0,slope_replay_error=c1)
            future.append(dict(weights=weights,factor=model.dt,t0=t,t1=t+ds,format=FORMAT))
            trace=np.concatenate([trace,part[1:]]);t+=ds;new_this_run+=1
            # Every successful window gets a larger next trial, with audited bisection fallback.
            proposed=min(args.max_window,ds*1.5)
            gate.accepted();save();status('accepted',last_window=row,next_window_s=proposed)
        status('complete' if t>=args.duration-1e-9 else 'paused' if halt else 'probe_complete')
    except BaseException as error:
        status('stopped',error=f'{type(error).__name__}: {error}')
        raise


if __name__=='__main__':main()
