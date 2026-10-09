"""Continue only validated v13 windows, refining failed parameter samples."""
import argparse,fcntl,json,math,time,os
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from probe_resume_capacity import checked, widen
from v13_window_policy import next_window, fallback, time_counts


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


def choose_window(start, proposed, final):
 dt=min(proposed,final-start)
 cut=start<10.<start+dt
 return (10.-start if cut else dt),cut


def run(a):
 torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
 if a.gpus>torch.cuda.device_count():raise ValueError('Requested training GPUs are unavailable')
 print(json.dumps(dict(stage='training_devices',count=a.gpus,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))),flush=True)
 out=Path(a.output)
 domain=None
 if a.churkin_hull:
  from v13_churkin_domain import Domain,Physics
  domain=Domain();ph=Physics(device='cuda',domain=domain)
  audit=json.loads((out/'hull_history_audit.json').read_text())
  if not audit['passed'] or audit['domain_sha256']!=domain.digest:raise ValueError('New domain history audit required')
 else:ph=c.Physics(device='cuda')
 f,ck=mixed.load_family(ph,out/'family.pt')
 if (ck.get('parameter_domain') or {}).get('sha256')!=(domain.digest if domain else None):raise ValueError('Checkpoint parameter domain mismatch')
 cfg=c.TrainConfig(**ck['config']);rows,_=c.read_benchmarks()
 if not math.isfinite(cfg.target) or cfg.target<=0:raise ValueError('Checkpoint acceptance target must be positive and finite')
 expected=getattr(a,'expected_target',None)
 if expected is not None and not math.isclose(cfg.target,expected,rel_tol=1e-12,abs_tol=0.):
  raise ValueError(f'Checkpoint target {cfg.target} differs from requested acceptance target {expected}')
 local_target=getattr(a,'local_target',None);local_t0=getattr(a,'local_target_t0',None)
 if (local_target is None)!=(local_t0 is None):raise ValueError('Local target and its t0 must be provided together')
 if local_target is not None and (not math.isfinite(local_target) or local_target<cfg.target):
  raise ValueError('Local target must be finite and no stricter than the checkpoint target')
 # A relaxed acceptance gate need not change the optimizer's loss weighting.
 loss_scale=float(ck.get('optimizer_loss_scale',cfg.target))
 if not math.isfinite(loss_scale) or loss_scale<=0:raise ValueError('Invalid optimizer loss scale')
 print(json.dumps(dict(stage='acceptance_policy',elapsed=f.elapsed,acceptance_target=cfg.target,optimizer_loss_scale=loss_scale)),flush=True)
 if domain:
  basep=domain.sample(ph,a.base_count,cfg.seed,5);vp=domain.sample(ph,5427,cfg.seed+1,10)
 else:
  basep=c.parameters(ph,rows,cfg.n_sobol,cfg.seed)
  vp=c.parameters(ph,rows,cfg.n_validation,cfg.seed+1,False)
  vp=torch.cat([vp,torch.cartesian_prod(*[torch.linspace(*b,cfg.validation_grid,device='cuda') for b in c.BOUNDS])])
 valbase=base_bulk(f,vp)
 pool=torch.load(out/'counterexamples.pt',map_location='cuda',weights_only=True) if (out/'counterexamples.pt').exists() else basep[:0]
 if domain:pool=pool[domain.contains(pool)]
 s=torch.linspace(0,1,a.time_points,device='cuda');sv=torch.cat([ph.z.new_zeros(1),(torch.arange(29,device='cuda')+.371)/29,ph.z.new_ones(1)])
 proposed=min(a.max_window,a.initial_window if domain and abs(f.elapsed-ck['domain_start_elapsed'])<1e-10 else f.dts[-1]*ph.c['K_TIME'])
 failed=[r for r in ck['records'] if not r.get('accepted',False) and abs(r.get('t0',-1)-f.elapsed)<1e-10]
 if failed:
  previous=failed[-1]['t1']-failed[-1]['t0']
  proposed=min(proposed,max(.025,previous/2))
 if a.start_window is not None:proposed=min(a.max_window,a.start_window)
 f.arch['width']=max(f.arch['width'],a.width_min)
 expanded=(out/'window_policy.json').exists() and json.loads((out/'window_policy.json').read_text()).get('expanded',False)
 if expanded and not failed:proposed=next_window(f.elapsed,f.dts[-1]*ph.c['K_TIME'],ck['records'])
 attempts=0
 while f.elapsed<a.duration-1e-10:
  window_target=local_target if local_t0 is not None and math.isclose(f.elapsed,local_t0,rel_tol=0.,abs_tol=1e-9) else cfg.target
  local_relaxation=window_target>cfg.target
  if local_relaxation:
   print(json.dumps(dict(stage='local_acceptance_policy',t0=f.elapsed,base_target=cfg.target,window_target=window_target)),flush=True)
  dt,cut_at_ramp=choose_window(f.elapsed,proposed,a.duration)
  while True:
   if expanded:
    nt,nv=time_counts(dt,a.time_points)
    s=torch.linspace(0,1,nt,device='cuda');sv=torch.cat([ph.z.new_zeros(1),(torch.arange(nv,device='cuda')+.371)/nv,ph.z.new_ones(1)])
   began=time.perf_counter();net=widen(f.nets[-1],f.arch['width'])
   # A rejected fit is useful initialization, never an accepted future state.
   # Retain its optimization work when retrying a shorter window at SAME t0.
   if (out/'rejected_window.pt').exists():
    rejected=torch.load(out/'rejected_window.pt',map_location=ph.z.device,weights_only=True)
    if abs(rejected['t0']-f.elapsed)<1e-10 and rejected['dt']>=dt-1e-12:
     rw=int(rejected['weights']['space.0.weight'].shape[0])
     old=c.ConditionalNet(width=rw,depth=f.arch['depth'],rank=f.arch['rank']).to(ph.z)
     old.load_state_dict(rejected['weights'])
     f.arch['width']=max(f.arch['width'],rw)
     net=widen(old,f.arch['width'])
     print(json.dumps(dict(stage='reuse_rejected_initialization',t0=f.elapsed,old_dt=rejected['dt'],new_dt=dt)),flush=True)
   vb=[batch(f,pp,f.elapsed,dt,sv,bb) for pp,bb in zip(vp.split(512),valbase.split(512))]
   with torch.no_grad(): vl=torch.cat([c.case_loss(b.parts(ph,net)) for b in vb]);vh=vp[vl.topk(128).indices]
   accepted=False;audits=[];used_steps=0
   for rnd in range(a.rounds):
    # Carry the difficult regimes forward; no reference trajectory targets.
    if len(pool)>a.pool_limit:
     with torch.no_grad():
      pl=torch.cat([c.case_loss(batch(f,pp,f.elapsed,dt,sv).parts(ph,net)) for pp in pool.split(512)])
      pool=pool[pl.topk(a.pool_limit).indices]
    tr=batch(f,torch.cat([basep,vh,pool]),f.elapsed,dt,s)
    sharpness=ph.z.new_tensor(100. if rnd==0 else 1000.)
    opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    if a.gpus==1:
     fn=torch.compile(lambda:torch.logsumexp(c.case_loss(tr.parts(ph,net))*(sharpness/loss_scale),dim=0)/sharpness,fullgraph=True)
     def closure():
      opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
    else:
     from v13_multi_gpu import ParallelLoss
     closure=ParallelLoss(ph,net,tr,sharpness,loss_scale,count=a.gpus)
    best,best_eos=checked(ph,net,[tr,*vb]);weights={k:v.detach().clone() for k,v in net.state_dict().items()}
    # A previously trained candidate may already meet the new gate. It must
    # still pass the fresh audit below before entering the accepted history.
    budget=0 if best_eos and best<=window_target*.9 else a.steps
    for step in range(0,budget,100):
     opt.step(closure);used_steps+=100
     if (step+100)%500==0 or step+100>=a.steps:
      vm,eos=checked(ph,net,[tr,*vb])
      if vm<best:best=vm;weights={k:v.detach().clone() for k,v in net.state_dict().items()}
      # Atomic provisional weights permit recovery after interruption. They
      # never enter the accepted manifest without the independent audit.
      provisional=dict(t0=f.elapsed,dt=dt,weights={k:v.detach().cpu() for k,v in weights.items()},accepted=False,stage='optimizer',validation_max=best)
      torch.save(provisional,out/'rejected_window.tmp');(out/'rejected_window.tmp').replace(out/'rejected_window.pt')
      print(json.dumps(dict(stage='optimizer',t0=f.elapsed,dt=dt,round=rnd,steps=step+100,training_validation_max=vm)),flush=True)
      if vm<window_target*.9 and eos:break
    net.load_state_dict(weights)
    # A rejected attempt may donate audit points to the training pool.
    # Include attempt history so halving a window or resuming never reuses
    # that Sobol set as an allegedly unseen audit.
    seed=1000000+100000*len(f.nets)+1000*len(ck['records'])+rnd
    if domain:fp=domain.sample(ph,13105,seed,18)
    else:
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
    if math.isfinite(fm) and max(vm,fm)<=window_target and inside:accepted=True;break
    if not math.isfinite(fm):break
    hard=fp[losses.topk(128).indices]
    unit=torch.quasirandom.SobolEngine(3,scramble=True,seed=seed+990000).draw(len(hard)).to(ph.z)
    near=(hard+(unit-.5)*.02*(ph.bounds[:,1]-ph.bounds[:,0])).maximum(ph.bounds[:,0]).minimum(ph.bounds[:,1])
    if domain:near=near[domain.contains(near)]
    pool=torch.cat([pool,hard,near])
   rec=dict(t0=f.elapsed,t1=f.elapsed+dt,max_case_loss=max(vm,fm),accepted=accepted,seconds=time.perf_counter()-began,optimizer_steps=used_steps,inside_EOS=inside,audits=audits,collocation_counterexamples=len(pool),width=f.arch['width'],loss_sharpness=float(sharpness),acceptance_target=window_target,base_acceptance_target=cfg.target,local_relaxation=local_relaxation,optimizer_loss_scale=loss_scale,training_gpus=a.gpus)
   attempts+=1
   ck['records'].append(rec);print(json.dumps(rec),flush=True)
   (out/'progress.tmp').write_text(json.dumps(ck['records'],indent=2));(out/'progress.tmp').replace(out/'progress.json')
   torch.save(pool.cpu(),out/'counterexamples.tmp');(out/'counterexamples.tmp').replace(out/'counterexamples.pt')
   if accepted:break
   torch.save(dict(t0=f.elapsed,dt=dt,weights=net.state_dict(),record=rec),out/'rejected_window.pt')
   mixed.save_family(f,ck,out)
   if a.attempt_limit and attempts>=a.attempt_limit:return dict(completed=False,elapsed=f.elapsed,status='probe_rejected',last_attempt=rec)
   if dt<=.025+1e-12:
    if f.arch['width']<a.max_width:
     f.arch['width']=min(a.max_width,f.arch['width']+48)
     print(json.dumps(dict(stage='increase_neural_capacity',t0=f.elapsed,width=f.arch['width'])),flush=True)
     continue
    return dict(completed=False,elapsed=f.elapsed,status='needs_model_refinement',
                reason='All configured refinement levels exhausted; no unvalidated future accepted',last_attempt=rec)
   dt=fallback(dt);cut_at_ramp=False
  net.requires_grad_(False)
  with torch.no_grad():valbase=valbase+(dt/ph.c['K_TIME'])*net.terminal(ph.zg,ph.normalize(vp),ph.context(valbase,vp))
  f.nets.append(net);f.network_arches.append(dict(f.arch));f.dts.append(dt/ph.c['K_TIME']);f.elapsed+=dt
  mixed.save_family(f,ck,out)
  if a.attempt_limit and attempts>=a.attempt_limit:return dict(completed=f.elapsed>=a.duration-1e-10,elapsed=f.elapsed,status='probe_accepted',last_attempt=rec)
  if expanded:proposed=next_window(f.elapsed,dt,ck['records'])
  elif not cut_at_ramp:
   proposed=min(a.max_window,dt*1.25 if used_steps<=2500 and rec['max_case_loss']<=cfg.target*.9 else dt)
  (out/'run_state.tmp').write_text(json.dumps(dict(state='training',pid=os.getpid(),elapsed=f.elapsed,target=a.duration,last=rec),indent=2));(out/'run_state.tmp').replace(out/'run_state.json')
 return dict(completed=True,elapsed=f.elapsed,status='complete')


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--duration',type=float,default=1848.);p.add_argument('--max-window',type=float,default=.4);p.add_argument('--steps',type=int,default=2500);p.add_argument('--churkin-hull',action='store_true');p.add_argument('--initial-window',type=float,default=.25);p.add_argument('--start-window',type=float);p.add_argument('--width-min',type=int,default=0);p.add_argument('--time-points',type=int,default=33);p.add_argument('--attempt-limit',type=int,default=0);p.add_argument('--base-count',type=int,default=684);p.add_argument('--pool-limit',type=int,default=1536);p.add_argument('--rounds',type=int,default=3);p.add_argument('--max-width',type=int,default=192);p.add_argument('--expected-target',type=float);p.add_argument('--local-target',type=float);p.add_argument('--local-target-t0',type=float);p.add_argument('--gpus',type=int,choices=(1,2),default=1);a=p.parse_args()
 out=Path(a.output)
 with (out/'.training.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'run_result.json').exists():
   (out/'run_result.json').rename(out/f'previous_result_{int(time.time())}.json')
  (out/'run_state.json').write_text(json.dumps(dict(state='training',pid=os.getpid(),target=a.duration,started=time.time()),indent=2))
  (out/'resume_config.json').write_text(json.dumps(vars(a),indent=2))
  try:result=run(a)
  except Exception as exc:
   (out/'run_result.json').write_text(json.dumps(dict(completed=False,error=str(exc)),indent=2));raise
  (out/'run_result.json').write_text(json.dumps(result,indent=2))
  (out/'run_state.json').write_text(json.dumps(dict(result,state=result['status'],pid=os.getpid()),indent=2))

if __name__=='__main__':main()
