"""Read-only residual and EOS-domain audit; samples do not prove a continuum bound."""
import argparse,importlib,itertools,json
from pathlib import Path
import torch

def audit_domain(core,ph,family,rows,count=4096,seed=982711,grid=11,nt=23):
    random=core.parameters(ph,rows,count,seed,False)
    axes=[torch.linspace(*limits,grid,dtype=ph.z.dtype,device=ph.z.device) for limits in core.BOUNDS]
    lattice=torch.cartesian_prod(*axes)
    known=ph.z.new_tensor([[r['nspc'],r['kout'],r['q10']] for r in rows])
    points=torch.cat([random,lattice,known]);reports=[]
    s=torch.linspace(0,1,nt,device=ph.z.device,dtype=ph.z.dtype)
    with torch.no_grad():
        for p in points.split(64):
            base=ph.initial(ph.zg,p);pn=ph.normalize(p);_,dp,rin=ph.cold(p);t0=0.
            for i,(net,ds) in enumerate(zip(family.nets,family.dts)):
                ctx=ph.context(base,p);delta,der=net.grid(ph.zg,s,pn,ctx)
                exp=ph.z.new_tensor([1.,2. if i==0 else 1.]);ss=s[None,:,None,None]
                y=base[:,None]+ds*ss**exp*delta;yt=exp*ss**(exp-1)*delta+ss**exp*der
                q=ph.power(t0+ds*ph.c['K_TIME']*s,p)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
                parts=ph.residual(y,yt,p,q,dp,rin);loss=core.case_loss(parts);idx=int(loss.argmax())
                h=parts[3];lo=min(float(h.min()),float((-p[:,0]).min()));hi=max(float(h.max()),float((-p[:,0]).max()))
                peak=[float(a.abs().max()) for a in parts[:3]]
                if len(reports)<=i:reports.append(dict(window=i,t0=t0,t1=t0+ds*ph.c['K_TIME'],max_case_loss=-1.,maximum_residuals=[0.]*3,hstar_min=lo,hstar_max=hi))
                r=reports[i]
                if float(loss[idx])>r['max_case_loss']:r.update(max_case_loss=float(loss[idx]),worst_parameters=p[idx].tolist())
                r['maximum_residuals']=[max(x,y) for x,y in zip(r['maximum_residuals'],peak)]
                r['hstar_min']=min(r['hstar_min'],lo);r['hstar_max']=max(r['hstar_max'],hi)
                base=base+ds*net.terminal(ph.zg,pn,ctx);t0+=ds*ph.c['K_TIME']
    eos_ok=all(r['hstar_min']>=ph.c['h_lo'] and r['hstar_max']<=ph.c['h_hi'] for r in reports)
    return dict(physics_hash=ph.fingerprint,elapsed=family.elapsed,parameter_count=len(points),random_seed=seed,grid_per_axis=grid,time_points_per_window=nt,windows=reports,passed_sampled_residual_gate=bool(reports) and all(r['max_case_loss']<=1e-8 for r in reports),inside_tabulated_EOS=eos_ok,limitations='Finite parameter/time sample; fixed v13 spatial residual grid; no proof over the continuum and no DWO validation at a short horizon.')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder');a.add_argument('--module',default='v13_parametric_physical_gain');a.add_argument('--device',default='cuda');a.add_argument('--count',type=int,default=4096);a.add_argument('--grid',type=int,default=11);a.add_argument('--nt',type=int,default=23);a.add_argument('--seed',type=int,default=982711);args=a.parse_args()
    core=importlib.import_module(args.module);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    ph=core.Physics('v13_parametric_physics_iapws_cold.npz',device=args.device);family=core.load_family(ph,Path(args.folder)/'family.pt');rows,_=core.read_benchmarks()
    result=audit_domain(core,ph,family,rows,count=args.count,grid=args.grid,nt=args.nt,seed=args.seed)
    (Path(args.folder)/'domain_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
