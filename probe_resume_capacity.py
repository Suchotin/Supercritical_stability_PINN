"""Controlled neural-capacity probe from the immutable 1.9555 s cold history."""
import argparse,copy,hashlib,itertools,json,math,time
from pathlib import Path
import torch
import v13_parametric_verified as c


def widen(old,width):
    """Add trainable hidden units without changing the initial neural function."""
    new=c.ConditionalNet(width=width,depth=2,rank=old.rank).to(next(old.parameters()))
    with torch.no_grad():
        for name in ['space','time']:
            src=getattr(old,name);dst=getattr(new,name)
            for sl,dl in zip(src,dst):
                if not isinstance(sl,torch.nn.Linear):continue
                no,ni=sl.weight.shape
                # Extra hidden rows retain Xavier initialization. Existing rows
                # cannot see extra inputs until trained; new output columns zero.
                dl.weight[:no].zero_();dl.weight[:no,:ni].copy_(sl.weight)
                dl.bias[:no].copy_(sl.bias)
    return new


def checked(ph,net,batches):
    maximum=0.;eos=True
    with torch.no_grad():
        for b in batches:
            parts=b.parts(ph,net);value=float(c.case_loss(parts).max())
            if not math.isfinite(value):return math.inf,False
            maximum=max(maximum,value)
            eos=eos and bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
    return maximum,eos


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=int,default=96);ap.add_argument('--window',type=float,default=.19073486328125);ap.add_argument('--steps',type=int,default=4000);ap.add_argument('--output',required=True);a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    out=Path(a.output);out.mkdir(exist_ok=False)
    ph=c.Physics(device='cuda');src=Path('results_parametric_cold_to1850_tol1e-7')
    ck=torch.load(src/'family.pt',map_location='cpu',weights_only=True)
    cfg=c.TrainConfig(**ck['config']);f=c.load_family(ph,src/'family.pt');rows,_=c.read_benchmarks()
    assert abs(f.elapsed-1.955511474609375)<1e-10 and cfg.target==1e-7
    torch.manual_seed(cfg.seed+len(f.nets))
    start=time.perf_counter();t0=f.elapsed;dt=a.window
    s=torch.linspace(0,1,26,device='cuda');sv=torch.cat([ph.z.new_zeros(1),(torch.arange(29,device='cuda')+.371)/29,ph.z.new_ones(1)])
    vp=c.parameters(ph,rows,cfg.n_validation,cfg.seed+1,False)
    vp=torch.cat([vp,torch.cartesian_prod(*[torch.linspace(*lim,cfg.validation_grid,device='cuda') for lim in c.BOUNDS])])
    vb=[c.WindowBatch(f,p,t0,dt,sv) for p in vp.split(128)]
    p=c.parameters(ph,rows,cfg.n_sobol,cfg.seed);b=c.WindowBatch(f,p,t0,dt,s)
    old=f.nets[-1];net=widen(old,a.width)
    with torch.no_grad():
        xx=tuple(old.grid(ph.zg,s,b.pn,b.context));yy=tuple(net.grid(ph.zg,s,b.pn,b.context))
        parity=max(float((x-y).abs().max()) for x,y in zip(xx,yy))
    assert parity<1e-12
    print(json.dumps(dict(stage='initial',width=a.width,t0=t0,t1=t0+dt,preservation_error=parity,parameters=sum(x.numel() for x in net.parameters()))),flush=True)
    best=math.inf;best_weights=None;records=[]
    for stage,budget in [('rms',500),('worst',a.steps-500)]:
        if stage=='worst':
            with torch.no_grad():
                losses=torch.cat([c.case_loss(v.parts(ph,net)) for v in vb])
                hard=vp[losses.topk(256).indices]
            b=c.WindowBatch(f,torch.cat([p,hard]),t0,dt,s)
        fn=(lambda:c.objective(ph,net,b)) if stage=='rms' else (lambda:torch.logsumexp(c.case_loss(b.parts(ph,net))*(10/cfg.target),dim=0))
        fn=torch.compile(fn,fullgraph=True)
        opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
        for step in range(0,budget,100):
            opt.step(closure)
            if (step+100)%500==0 or step+100>=budget:
                maximum,eos=checked(ph,net,[b,*vb]);r=dict(stage=stage,steps=step+100,maximum=maximum,inside_EOS=eos,seconds=time.perf_counter()-start)
                records.append(r);print(json.dumps(r),flush=True)
                if maximum<best:
                    best=maximum;best_weights={k:v.detach().clone() for k,v in net.state_dict().items()}
                if best<=cfg.target*.75 and eos:break
        if best<=cfg.target*.75:break
    net.load_state_dict(best_weights);optimization_seconds=time.perf_counter()-start
    fresh=c.parameters(ph,rows,8192,198441,False)
    fresh=torch.cat([fresh,torch.cartesian_prod(*[torch.linspace(*lim,17,device='cuda') for lim in c.BOUNDS])])
    fresh_max=0.;inside=True
    for pp in fresh.split(64):
        audit=c.WindowBatch(f,pp,t0,dt,torch.linspace(0,1,33,device='cuda'))
        m,ok=checked(ph,net,[audit]);fresh_max=max(fresh_max,m);inside=inside and ok
    result=dict(source=str(src),source_manifest_sha256=hashlib.sha256((src/'family.pt').read_bytes()).hexdigest(),
                t0=t0,t1=t0+dt,width=a.width,depth=2,rank=old.rank,target=cfg.target,
                validation_max=best,fresh_max=fresh_max,fresh_cases=len(fresh),inside_EOS=inside,
                optimization_seconds=optimization_seconds,total_seconds=time.perf_counter()-start,
                passed=best<=cfg.target and fresh_max<=cfg.target and inside,preservation_error=parity,optimizer_records=records)
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt')
    (out/'report.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
