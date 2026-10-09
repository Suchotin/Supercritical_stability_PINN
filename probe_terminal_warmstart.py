import json,time,hashlib,shutil
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from run_resumed_adaptive import batch
from probe_resume_capacity import checked

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=c.Physics(device='cuda');src=Path('results_parametric_resumed_adaptive_20260914');out=Path('results_terminal_warmstart_20260914');out.mkdir(exist_ok=False)
manifest=(src/'family.pt').read_bytes();ck=torch.load(src/'family.pt',map_location='cpu',weights_only=True)
assert ck['elapsed']==2.146246337890625
snapshot=out/'source';snapshot.mkdir();(snapshot/'networks').mkdir();(snapshot/'family.pt').write_bytes(manifest)
for name in ck['network_files']:shutil.copy2(src/name,snapshot/name)
f,ck=mixed.load_family(ph,snapshot/'family.pt');rows,_=c.read_benchmarks();cfg=c.TrainConfig(**ck['config'])
dt=.19073486328125;net=c.ConditionalNet(**f.arch).to(ph.z);net.load_state_dict(f.nets[-1].state_dict());start=time.perf_counter()
p0=c.parameters(ph,rows,512,1301);pool=torch.load(src/'counterexamples.pt',map_location='cuda',weights_only=True);p=torch.cat([p0,pool]);pn=ph.normalize(p)
ss=torch.linspace(0,1,8,device='cuda');x=torch.cat([(2*ss-1)[None,:,None].expand(len(p),-1,-1),pn[:,None,:].expand(-1,len(ss),-1)],-1)
with torch.no_grad():
 bv,bd=c.time_dual(f.nets[-1].time,torch.cat([torch.ones_like(pn[:,:1]),pn],-1));target=(bv+bd)[:,None,:].expand(-1,len(ss),-1)
 # First collapse the previous temporal branch exactly to its endpoint.
 net.time[0].bias.add_(net.time[0].weight[:,0]);net.time[0].weight[:,0].zero_()
fn=torch.compile(lambda:(net.time(x)-target).square().mean(),fullgraph=True)
opt=torch.optim.LBFGS(net.time.parameters(),max_iter=500,history_size=50,tolerance_grad=1e-12,tolerance_change=1e-16,line_search_fn='strong_wolfe')
def closure():
 opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
opt.step(closure)
with torch.no_grad():print(json.dumps(dict(stage='past_derivative_initialization',mse=float(fn()),seconds=time.perf_counter()-start)),flush=True)
s=torch.linspace(0,1,33,device='cuda');vp=c.parameters(ph,rows,4096,1302,False);vp=torch.cat([vp,torch.cartesian_prod(*[torch.linspace(*b,11,device='cuda') for b in c.BOUNDS])]);vb=[batch(f,pp,f.elapsed,dt,s) for pp in vp.split(512)]
with torch.no_grad():ls=torch.cat([c.case_loss(b.parts(ph,net)) for b in vb]);p=torch.cat([p,vp[ls.topk(128).indices]])
b=batch(f,p,f.elapsed,dt,s);best=float('inf');weights=None
for mode,budget in [('rms',500),('worst',3000)]:
 fn=torch.compile((lambda:c.objective(ph,net,b)) if mode=='rms' else (lambda:torch.logsumexp(c.case_loss(b.parts(ph,net))*1e8,dim=0)),fullgraph=True)
 opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
 for step in range(0,budget,100):
  opt.step(closure)
  if (step+100)%500==0:
   vm,inside=checked(ph,net,[b,*vb]);print(json.dumps(dict(mode=mode,steps=step+100,maximum=vm,seconds=time.perf_counter()-start)),flush=True)
   if vm<best:best=vm;weights={k:v.detach().clone() for k,v in net.state_dict().items()}
   if best<7.5e-8 and inside:break
 if best<7.5e-8:break
net.load_state_dict(weights)
fp=c.parameters(ph,rows,8192,744833,False);fp=torch.cat([fp,torch.cartesian_prod(*[torch.linspace(*bb,17,device='cuda') for bb in c.BOUNDS])])
fm=0.;eos=True
for pp in fp.split(1024):
 m,ok=checked(ph,net,[batch(f,pp,f.elapsed,dt,s)]);fm=max(fm,m);eos=eos and ok
report=dict(source=str(snapshot),source_manifest_sha256=hashlib.sha256(manifest).hexdigest(),t0=f.elapsed,t1=f.elapsed+dt,**f.arch,target=1e-7,validation_max=best,fresh_max=fm,fresh_cases=len(fp),inside_EOS=eos,passed=best<=1e-7 and fm<=1e-7 and eos,total_seconds=time.perf_counter()-start)
torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(report),flush=True)
