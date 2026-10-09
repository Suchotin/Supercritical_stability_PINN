import torch,json,time,numpy as np
from pathlib import Path
import v13_parametric_verified as c
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=c.Physics(device='cuda');src=Path('results_parametric_cold_to1850_tol1e-7');ck=torch.load(src/'family.pt',map_location='cpu',weights_only=True);cfg=c.TrainConfig(**ck['config']);f=c.load_family(ph,src/'family.pt')
t0=1.86014404296875;duration=1.955511474609375-t0
ends=np.cumsum(f.dts)*ph.c['K_TIME'];k=int(np.argmin(abs(ends-t0)))+1;assert abs(ends[k-1]-t0)<1e-9
f.nets=f.nets[:k];f.dts=f.dts[:k];f.elapsed=t0
rows,_=c.read_benchmarks();s=ph.z.new_tensor(np.r_[0,(np.arange(2*cfg.nt)+.5)/(2*cfg.nt),1]);vp=c.parameters(ph,rows,cfg.n_validation,cfg.seed+1,False);vp=torch.cat([vp,torch.cartesian_prod(*[torch.linspace(*lim,cfg.validation_grid,device='cuda') for lim in c.BOUNDS])]);vb=c.WindowBatch(f,vp,t0,duration,s)
net=c.ConditionalNet(**f.arch).to(ph.z);net.load_state_dict(f.nets[-1].state_dict());initial={k:v.detach().clone() for k,v in net.state_dict().items()}
with torch.no_grad():hard=vp[c.case_loss(vb.parts(ph,net)).topk(128).indices]
p=torch.cat([c.parameters(ph,rows,cfg.n_sobol,cfg.seed),hard]);b=c.WindowBatch(f,p,t0,duration,s)
out=Path('results_speed_probe_20260914');out.mkdir(exist_ok=False);reports=[]
for mode in ['direct_worst','warm_rms']:
 net.load_state_dict(initial)
 fn=(lambda:torch.logsumexp(c.case_loss(b.parts(ph,net))*(10/cfg.target),dim=0)) if mode=='direct_worst' else (lambda:c.objective(ph,net,b))
 fn=torch.compile(fn,fullgraph=True);opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad(set_to_none=True);v=fn();v.backward();return v
 best=float('inf');weights=None;start=time.perf_counter()
 for step in range(0,4000,100):
  opt.step(closure)
  with torch.no_grad():worst=float(c.case_loss(vb.parts(ph,net)).max())
  if worst<best:best=worst;weights={k:v.detach().clone() for k,v in net.state_dict().items()}
  if step%500==0:print(mode,step+100,worst,flush=True)
  if best<=cfg.target*.8:break
 net.load_state_dict(weights);seconds=time.perf_counter()-start
 fresh=c.parameters(ph,rows,8192,893811,False);fresh=torch.cat([fresh,torch.cartesian_prod(*[torch.linspace(*lim,17,device='cuda') for lim in c.BOUNDS])]);fm=0.;eos=True
 with torch.no_grad():
  for pp in fresh.split(64):
   fb=c.WindowBatch(f,pp,t0,duration,torch.linspace(0,1,31,device='cuda'));parts=fb.parts(ph,net);fm=max(fm,float(c.case_loss(parts).max()));eos=eos and bool(((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
 r=dict(mode=mode,t0=t0,t1=t0+duration,steps=step+100,optimization_seconds=seconds,total_seconds=time.perf_counter()-start,validation_max=best,fresh_max=fm,fresh_cases=len(fresh),EOS_inside=eos,passes=best<=cfg.target and fm<=cfg.target and eos,baseline_seconds=166.60671823704615)
 reports.append(r);torch.save(weights,out/(mode+'.pt'));(out/'report.json').write_text(json.dumps(reports,indent=2));print('RESULT',json.dumps(r),flush=True)
