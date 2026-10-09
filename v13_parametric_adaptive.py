"""Residual-adaptive parameter collocation for the unchanged continuous v13 NN.
No reference-flow labels, time integrator or relaxed residual gate.
"""
from dataclasses import dataclass, asdict
import copy, json, math, time
from pathlib import Path
import numpy as np
import torch
from v13_parametric_neural import (Physics, TrainConfig, ConditionalNet, NeuralFamily,
    WindowBatch, parameters, case_loss, load_family, save_checkpoint, sync, read_benchmarks)

@dataclass
class AdaptiveConfig(TrainConfig):
    duration: float = 1.
    window: float = .25
    min_window: float = .0625
    n_sobol: int = 512
    n_validation: int = 256
    adam: int = 0
    lbfgs: int = 6000
    chunk: int = 250
    validation_margin: float = .2
    compile: bool = True
    active_size: int = 128
    global_size: int = 64
    verification_size: int = 2048
    engine_revision: str = 'adaptive_parameters_v1'


def pool_parameters(ph, rows, cfg):
    p=parameters(ph,rows,cfg.n_sobol,cfg.seed,True)
    # Keep the EOS extension unchanged; resolve its parameter-space transition.
    u=torch.quasirandom.SobolEngine(3,scramble=True,seed=cfg.seed+40).draw(128).to(ph.z)
    near=ph.bounds[:,0]+u*(ph.bounds[:,1]-ph.bounds[:,0])
    near[:,0]=(-ph.c['h_lo']+.16*(u[:,0]-.5)).clamp(*[float(x) for x in ph.bounds[0]])
    return torch.cat([p,near])


class CachedPool:
    def __init__(self,family,p):
        self.ph=family.physics;self.p=p;self.pn=self.ph.normalize(p)
        with torch.no_grad():
            self.base=family.profile(self.ph.zg,p).detach()
            self.ctx=self.ph.context(self.base,p).detach()
            _,self.dp,self.rin=self.ph.cold(p)
    def batch(self,t0,dt,s,hold_time=None,indices=None):
        b=object.__new__(WindowBatch)
        ix=slice(None) if indices is None else indices
        b.p=self.p[ix];b.pn=self.pn[ix];b.base=self.base[ix];b.context=self.ctx[ix]
        b.dp=self.dp[ix];b.rho_in=self.rin[ix];b.s=s
        b.ds=self.ph.z.new_tensor(dt/self.ph.c['K_TIME'])
        b.exponent=self.ph.z.new_tensor([1.,2. if t0==0 else 1.])
        b.q=self.ph.power(t0+dt*s,b.p,hold_time)*self.ph.c['beta_pc']/self.ph.c['Cp_pc']/self.ph.c['K_FLOW']
        return b
    def append(self,net,ds):
        with torch.no_grad():
            self.base=self.base+ds*net.terminal(self.ph.zg,self.pn,self.ctx)
            self.ctx=self.ph.context(self.base,self.p)


def loss_kernel(ph,net,base,ctx,p,pn,s,ds,exponent,q,dp,rin):
    delta,dd=net.grid(ph.zg,s,pn,ctx)
    ss=s[None,:,None,None]
    y=base[:,None]+ds*ss**exponent*delta
    yt=exponent*ss**(exponent-1)*delta+ss**exponent*dd
    rm,re,rp,h=ph.residual(y,yt,p,q,dp,rin)
    rh=re-h*ph.c['mass_scale']/ph.c['energy_scale']*rm
    # Original conservative energy retains explicit weight during optimization.
    l=2*rm.square().mean((1,2))+.25*(rh.square()+re.square()).mean((1,2))+20*rp.square().mean(1)
    return 1e6*(l.mean()+torch.sqrt(l.square().mean()+1e-30))


def batch_loss(fn,ph,net,b):
    return fn(ph,net,b.base,b.context,b.p,b.pn,b.s,b.ds,b.exponent,b.q,b.dp,b.rho_in)


def scan(pool,net,t0,dt,s,hold_time=None,chunk=128):
    values=[]
    with torch.no_grad():
        for i in range(0,len(pool.p),chunk):
            ids=torch.arange(i,min(i+chunk,len(pool.p)),device=pool.p.device)
            b=pool.batch(t0,dt,s,hold_time,ids)
            values.append(case_loss(b.parts(pool.ph,net)))
    return torch.cat(values)


def verify_history(family,p,nt=19,hold_time=None):
    # Independent, chunked whole-history audit, with worst parameter coordinates.
    from v13_parametric_neural import audit_family
    reports=[]
    for begin in range(0,len(p),128):
        part=audit_family(family,p[begin:begin+128],nt,hold_time)
        if not reports:reports=part
        else:
            for r,a in zip(reports,part):
                r['max_case_loss']=max(r['max_case_loss'],a['max_case_loss'])
                r['maximum_residuals']=[max(x,y) for x,y in zip(r['maximum_residuals'],a['maximum_residuals'])]
    return reports


def _run(ph,rows,cfg,output,resume,warm_start):
    out=Path(output);checkpoint=out/'family.pt'
    torch.manual_seed(cfg.seed)
    family=NeuralFamily(ph,cfg.width,cfg.depth,cfg.rank);records=[]
    if checkpoint.exists():
        if not resume:raise FileExistsError('Output already contains accepted history')
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if ck['config'].get('engine_revision')!=cfg.engine_revision:raise ValueError('Different training engine; choose a separate result directory')
        requested_duration=cfg.duration
        saved=AdaptiveConfig(**ck['config'])
        for key in ['architecture_revision','width','depth','rank','target','seed','hold_time','n_sobol','n_validation']:
            if getattr(saved,key)!=getattr(cfg,key):raise ValueError('Resume mismatch: '+key)
        family=load_family(ph,checkpoint);records=ck['records']
        cfg.duration=requested_duration
    pp=pool_parameters(ph,rows,cfg)
    vp=parameters(ph,rows,cfg.n_validation,cfg.seed+1,False)
    train=CachedPool(family,pp);validation=CachedPool(family,vp)
    s=ph.z.new_tensor(np.r_[0,(np.polynomial.legendre.leggauss(cfg.nt-2)[0]+1)/2,1])
    sv=ph.z.new_tensor(np.r_[0,(np.arange(2*cfg.nt)+.371)/(2*cfg.nt),1])
    fn=torch.compile(loss_kernel,fullgraph=True) if cfg.compile and ph.z.is_cuda else loss_kernel
    net=ConditionalNet(**family.arch).to(ph.z)
    start_weights=None
    if warm_start is not None and not family.nets:
        start_weights=torch.load(warm_start,map_location='cpu',weights_only=True)
    while family.elapsed<cfg.duration-1e-10:
        dt=min(cfg.window,cfg.duration-family.elapsed)
        for kink in [10.,cfg.hold_time]:
            if kink is not None and family.elapsed<kink<family.elapsed+dt:dt=kink-family.elapsed
        retry_weights=None
        while True:
            if family.nets:net.load_state_dict(family.nets[-1].state_dict())
            elif start_weights is not None:
                net.load_state_dict(start_weights)
                # Initialization from an earlier neural fit only; all weights train.
                with torch.no_grad():
                    net.space[-1].weight[cfg.rank:].mul_(dt/.05)
                    net.space[-1].bias[cfg.rank:].mul_(dt/.05)
            elif retry_weights is None:
                net=ConditionalNet(**family.arch).to(ph.z)
            if retry_weights is not None:net.load_state_dict(retry_weights)
            sync(ph);started=time.perf_counter()
            pool_losses=scan(train,net,family.elapsed,dt,sv,cfg.hold_time)
            independent=None;ok=False
            for stage in range(math.ceil(cfg.lbfgs/cfg.chunk)):
                # Always retain global coverage; rotate it and prioritize worst
                # residuals. Only training pool labels (physics) affect gradients.
                worst=pool_losses.topk(min(cfg.active_size-cfg.global_size,len(pp))).indices
                generator=torch.Generator(device=ph.z.device).manual_seed(cfg.seed+100*len(family.nets)+stage)
                uniform=torch.randperm(len(pp),generator=generator,device=ph.z.device)[:cfg.global_size]
                ids=torch.cat([worst,uniform])
                b=train.batch(family.elapsed,dt,s,cfg.hold_time,ids)
                opt=torch.optim.LBFGS(net.parameters(),lr=1.,max_iter=cfg.chunk,history_size=80,
                                     tolerance_grad=1e-10,tolerance_change=1e-15,line_search_fn='strong_wolfe')
                def closure():
                    opt.zero_grad(set_to_none=True)
                    value=batch_loss(fn,ph,net,b)
                    value.backward();return value
                opt.step(closure)
                pool_losses=scan(train,net,family.elapsed,dt,sv,cfg.hold_time)
                val_losses=scan(validation,net,family.elapsed,dt,sv,cfg.hold_time)
                maximum=max(float(pool_losses.max()),float(val_losses.max()))
                if stage%4==0:
                    print(json.dumps(dict(event='polish',t0=family.elapsed,t1=family.elapsed+dt,stage=stage,
                                          pool=float(pool_losses.max()),validation=float(val_losses.max()))),flush=True)
                if maximum<=cfg.target*cfg.validation_margin:
                    # A new independent draw every window; never put it in loss.
                    ap=parameters(ph,rows,cfg.verification_size,cfg.seed+30000+len(family.nets),False)
                    audit=CachedPool(family,ap)
                    independent=float(scan(audit,net,family.elapsed,dt,sv,cfg.hold_time).max())
                    if independent<=cfg.target:
                        ok=True;break
                if not math.isfinite(maximum):break
            sync(ph)
            record=dict(t0=family.elapsed,t1=family.elapsed+dt,training_max=float(pool_losses.max()),
                        unseen_parameter_max=float(val_losses.max()),independent_max=independent,
                        max_case_loss=max(maximum,independent or 0),seconds=time.perf_counter()-started,accepted=ok,
                        training_pool=len(pp),validation_cases=len(vp),iterations_budget_used=(stage+1)*cfg.chunk)
            records.append(record)
            print(json.dumps(record),flush=True)
            (out/'progress.tmp').write_text(json.dumps(records,indent=2));(out/'progress.tmp').replace(out/'progress.json')
            if ok:break
            torch.save(dict(weights={k:v.detach().cpu() for k,v in net.state_dict().items()},metrics=record,config=asdict(cfg)),out/'rejected_window.pt')
            if dt/2<cfg.min_window-1e-10:
                save_checkpoint(checkpoint,family,cfg,records,rows)
                raise RuntimeError('Adaptive collocation did not meet the unchanged residual gate; rejected window is saved separately')
            retry_weights=copy.deepcopy(net.state_dict());dt/=2
        frozen=copy.deepcopy(net).eval().requires_grad_(False)
        ds=dt/ph.c['K_TIME']
        train.append(frozen,ds);validation.append(frozen,ds)
        orphan=out/'networks'/f'window_{len(family.nets):06d}.pt'
        if orphan.exists():orphan.unlink()
        family.nets.append(frozen);family.dts.append(ds);family.elapsed+=dt
        save_checkpoint(checkpoint,family,cfg,records,rows)
    return family,records


def train_adaptive(ph,rows,cfg=None,output='results_v13_parametric_adaptive',resume=True,warm_start=None):
    import fcntl
    cfg=AdaptiveConfig() if cfg is None else cfg
    if cfg.active_size<=cfg.global_size or cfg.chunk<1 or cfg.duration<=0:raise ValueError('Invalid adaptive config')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:return _run(ph,rows,cfg,out,resume,warm_start)
        finally:fcntl.flock(lock,fcntl.LOCK_UN)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_v13_parametric_adaptive_probe');ap.add_argument('--duration',type=float,default=1.);ap.add_argument('--window',type=float,default=.25);ap.add_argument('--warm-start');args=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    ph=Physics(device='cuda' if torch.cuda.is_available() else 'cpu');rows,_=read_benchmarks()
    cfg=AdaptiveConfig(duration=args.duration,window=args.window)
    family,records=train_adaptive(ph,rows,cfg,args.output,True,args.warm_start)
    p=parameters(ph,rows,4096,982711,False)
    result=verify_history(family,p,23,cfg.hold_time)
    (Path(args.output)/'independent_final_audit.json').write_text(json.dumps(result,indent=2))
    print('FINAL_AUDIT',json.dumps(result),flush=True)
