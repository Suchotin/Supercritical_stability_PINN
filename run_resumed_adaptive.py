"""Continue only validated v13 windows, refining failed parameter samples."""
import argparse,fcntl,json,math,time
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from probe_resume_capacity import checked


def base_bulk(f,p):
 with torch.no_grad():return torch.cat([f.profile(f.physics.zg,pp) for pp in p.split(1024)])


def batch(f,p,t0,dt,s,base=None):
 ph=f.physics;b=object.__new__(c.WindowBatch)
 b.p=p;b.s=s;b.pn=ph.normalize(p);b.ds=ph.z.new_tensor(dt/ph.c['K_TIME']);b.exponent=ph.z.new_ones(2)
 with torch.no_grad():
  b.base=base_bulk(f,p) if base is None else base;b.context=ph.context(b.base,p)
  _,b.dp,b.rho_in=ph.cold(p)
  b.q=ph.power(t0+dt*s,p)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
 return b


def run(a):
 torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
 ph=c.Physics(device='cuda');out=Path(a.output);f,ck=mixed.load_family(ph,out/'family.pt')
 cfg=c.TrainConfig(**ck['config']);rows,_=c.read_benchmarks()
 if cfg.target!=1e-7:raise ValueError('Runner requires the approved 1e-7 acceptance policy')
 basep=c.parameters(ph,rows,cfg.n_sobol,cfg.seed)
 vp=c.parameters(ph,rows,cfg.n_validation,cfg.seed+1,False)
 vp=torch.cat([vp,torch.cartesian_prod(*[torch.linspace(*b,cfg.validation_grid,device='cuda') for b in c.BOUNDS])])
 valbase=base_bulk(f,vp)
 pool=torch.load(out/'counterexamples.pt',map_location='cuda',weights_only=True) if (out/'counterexamples.pt').exists() else basep[:0]
 s=torch.linspace(0,1,33,device='cuda');sv=torch.cat([ph.z.new_zeros(1),(torch.arange(29,device='cuda')+.371)/29,ph.z.new_ones(1)])
 proposed=min(a.max_window,f.dts[-1]*ph.c['K_TIME'])
 failed=[r for r in ck['records'] if not r.get('accepted',False) and abs(r.get('t0',-1)-f.elapsed)<1e-10]
 if failed:
  previous=failed[-1]['t1']-failed[-1]['t0']
  proposed=min(proposed,max(.025,previous/2))
 while f.elapsed<a.duration-1e-10:
  dt=min(proposed,a.duration-f.elapsed)
  if f.elapsed<10<f.elapsed+dt:dt=10-f.elapsed
  while True:
   began=time.perf_counter();net=c.ConditionalNet(**f.arch).to(ph.z);net.load_state_dict(f.nets[-1].state_dict())
   # A rejected fit is useful initialization, never an accepted future state.
   # Retain its optimization work when retrying a shorter window at SAME t0.
   if (out/'rejected_window.pt').exists():
    rejected=torch.load(out/'rejected_window.pt',map_location=ph.z.device,weights_only=True)
    if abs(rejected['t0']-f.elapsed)<1e-10 and rejected['dt']>=dt-1e-12:
     net.load_state_dict(rejected['weights'])
     print(json.dumps(dict(stage='reuse_rejected_initialization',t0=f.elapsed,old_dt=rejected['dt'],new_dt=dt)),flush=True)
   vb=[batch(f,pp,f.elapsed,dt,sv,bb) for pp,bb in zip(vp.split(512),valbase.split(512))]
   with torch.no_grad(): vl=torch.cat([c.case_loss(b.parts(ph,net)) for b in vb]);vh=vp[vl.topk(128).indices]
   accepted=False;audits=[];used_steps=0
   for rnd in range(3):
    # Carry the difficult regimes forward; no reference trajectory targets.
    if len(pool)>1536:
     with torch.no_grad():
      pl=torch.cat([c.case_loss(batch(f,pp,f.elapsed,dt,sv).parts(ph,net)) for pp in pool.split(512)])
      pool=pool[pl.topk(1536).indices]
    tr=batch(f,torch.cat([basep,vh,pool]),f.elapsed,dt,s)
    fn=torch.compile(lambda:torch.logsumexp(c.case_loss(tr.parts(ph,net))*(10/cfg.target),dim=0),fullgraph=True)
    opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    def closure():
     opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
    best=math.inf;weights=None
    for step in range(0,a.steps,100):
     opt.step(closure);used_steps+=100
     if (step+100)%500==0 or step+100>=a.steps:
      vm,eos=checked(ph,net,[tr,*vb])
      if vm<best:best=vm;weights={k:v.detach().clone() for k,v in net.state_dict().items()}
      print(json.dumps(dict(stage='optimizer',t0=f.elapsed,dt=dt,round=rnd,steps=step+100,training_validation_max=vm)),flush=True)
      if vm<cfg.target*.75 and eos:break
    net.load_state_dict(weights)
    # A rejected attempt may donate audit points to the training pool.
    # Include attempt history so halving a window or resuming never reuses
    # that Sobol set as an allegedly unseen audit.
    seed=1000000+100000*len(f.nets)+1000*len(ck['records'])+rnd
    fp=c.parameters(ph,rows,8192,seed,False)
    fp=torch.cat([fp,torch.cartesian_prod(*[torch.linspace(*lim,17,device='cuda') for lim in c.BOUNDS])])
    values=[];inside=True
    with torch.no_grad():
     for pp in fp.split(1024):
      fb=batch(f,pp,f.elapsed,dt,s);parts=fb.parts(ph,net);values.append(c.case_loss(parts))
      inside=inside and bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
    losses=torch.cat(values);fm=float(losses.max());vm,ve=checked(ph,net,[tr,*vb]);inside=inside and ve
    item=dict(round=rnd,seed=seed,fresh_max=fm,training_validation_max=vm,inside_EOS=inside,cases=len(fp),audit_batch_size=1024)
    audits.append(item);print(json.dumps(dict(stage='independent',t0=f.elapsed,t1=f.elapsed+dt,**item)),flush=True)
    if math.isfinite(fm) and max(vm,fm)<=cfg.target and inside:accepted=True;break
    if not math.isfinite(fm):break
    hard=fp[losses.topk(128).indices]
    unit=torch.quasirandom.SobolEngine(3,scramble=True,seed=seed+990000).draw(len(hard)).to(ph.z)
    near=(hard+(unit-.5)*.02*(ph.bounds[:,1]-ph.bounds[:,0])).maximum(ph.bounds[:,0]).minimum(ph.bounds[:,1])
    pool=torch.cat([pool,hard,near])
   rec=dict(t0=f.elapsed,t1=f.elapsed+dt,max_case_loss=max(vm,fm),accepted=accepted,seconds=time.perf_counter()-began,optimizer_steps=used_steps,inside_EOS=inside,audits=audits,collocation_counterexamples=len(pool))
   ck['records'].append(rec);print(json.dumps(rec),flush=True)
   (out/'progress.tmp').write_text(json.dumps(ck['records'],indent=2));(out/'progress.tmp').replace(out/'progress.json')
   torch.save(pool.cpu(),out/'counterexamples.tmp');(out/'counterexamples.tmp').replace(out/'counterexamples.pt')
   if accepted:break
   torch.save(dict(t0=f.elapsed,dt=dt,weights=net.state_dict(),record=rec),out/'rejected_window.pt')
   mixed.save_family(f,ck,out)
   if dt<=.025+1e-12:raise RuntimeError('Residual gate failed after adaptive sampling; frozen accepted history preserved')
   dt=max(.025,dt/2)
  net.requires_grad_(False)
  with torch.no_grad():valbase=valbase+(dt/ph.c['K_TIME'])*net.terminal(ph.zg,ph.normalize(vp),ph.context(valbase,vp))
  f.nets.append(net);f.network_arches.append(dict(f.arch));f.dts.append(dt/ph.c['K_TIME']);f.elapsed+=dt
  mixed.save_family(f,ck,out)
  proposed=min(a.max_window,dt*1.25 if used_steps<=1000 and rec['max_case_loss']<=cfg.target*.75 else dt)
 return f.elapsed


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--duration',type=float,default=20.);p.add_argument('--max-window',type=float,default=.4);p.add_argument('--steps',type=int,default=2500);a=p.parse_args()
 out=Path(a.output)
 with (out/'.training.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  (out/'resume_config.json').write_text(json.dumps(vars(a),indent=2))
  try:elapsed=run(a)
  except Exception as exc:
   (out/'run_result.json').write_text(json.dumps(dict(completed=False,error=str(exc)),indent=2));raise
  (out/'run_result.json').write_text(json.dumps(dict(completed=True,elapsed=elapsed),indent=2))

if __name__=='__main__':main()
