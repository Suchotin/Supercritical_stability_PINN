"""Bounded diagnostic fits on copies; no checkpoint promotion."""
import os,json,time,copy,math
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics
from run_resumed_robust import batch,base_bulk

torch.set_default_dtype(torch.float64);torch.set_num_threads(1);root=Path(__file__).resolve().parent;os.chdir(root)
ph=Physics(device='cuda');dom=Domain();src=root/'results_parametric_churkin_hull_20260914';f,ck=mixed.load_family(ph,src/'family.pt');r=torch.load(src/'rejected_window.pt',map_location='cuda',weights_only=True)
net=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z);net.load_state_dict(r['weights']);initial=copy.deepcopy(net.state_dict());dt=r['dt'];s=torch.linspace(0,1,33,device='cuda')
pool=torch.load(src/'counterexamples.pt',map_location='cuda',weights_only=True)
train=torch.unique(torch.cat([dom.sample(ph,684,1301,5),pool]),dim=0);tr=batch(f,train,f.elapsed,dt,s)
vp=dom.sample(ph,5427,911988,10);vb=[batch(f,p,f.elapsed,dt,s) for p in vp.split(512)]
def metrics():
 with torch.no_grad():
  l=torch.cat([c.case_loss(b.parts(ph,net)) for b in vb]);lt=c.case_loss(tr.parts(ph,net))
 return dict(validation_max=float(l.max()),validation_mean=float(l.mean()),validation_p95=float(l.quantile(.95)),training_max=float(lt.max()))
report=dict(t0=f.elapsed,dt=dt,training_cases=len(train),validation_cases=len(vp),initial=metrics(),trials=[])
# How much of the residual is removable by changing h_t alone at fixed state?
with torch.no_grad():
 rm,re,rp,h=tr.parts(ph,net);rho,chi=ph.rho_chi(h)
 a=math.sqrt(2)*chi*train[:,None,None,0]/ph.c['mass_scale'];b=math.sqrt(.5)*(rho+h*chi)*train[:,None,None,0]/ph.c['energy_scale'];den=(a*a+b*b).sqrt()
 rc=(b*math.sqrt(2)*rm-a*math.sqrt(.5)*re)/den;rd=(a*math.sqrt(2)*rm+b*math.sqrt(.5)*re)/den
 report['orthogonal_decomposition']=dict(constraint_mean=float(rc.square().mean()),derivative_mean=float(rd.square().mean()),momentum_mean=float(20*rp.square().mean()),identity_error=float((rc.square()+rd.square()-2*rm.square()-.5*re.square()).abs().max()))
 # Exact latent rescaling symmetry (a times 2, b divided by 2).
 before=tuple(net.grid(ph.zg,s,tr.pn[:2],tr.context[:2]))
 net.space[-1].weight.mul_(2);net.space[-1].bias.mul_(2);net.time[-1].weight.div_(2);net.time[-1].bias.div_(2)
 after=tuple(net.grid(ph.zg,s,tr.pn[:2],tr.context[:2]));report['factorization_rescale_error']=max(float((a-b).abs().max()) for a,b in zip(before,after));net.load_state_dict(initial)

def objective(kind):
 parts=tr.parts(ph,net);raw=c.case_loss(parts)
 if kind=='hard1000':return torch.logsumexp(raw*1000/1e-7,0)/1000
 if kind=='soft10':return torch.logsumexp(raw*10/1e-7,0)/10
 if kind=='mean_rms':return (raw.mean()+raw.square().mean().sqrt())/1e-7
 if kind=='primitive_rms':return c.objective(ph,net,tr)*10
 # Orthogonal mass-energy residuals: same zero set, emphasize state constraint.
 rm,re,rp,h=parts;rho,chi=ph.rho_chi(h)
 a=math.sqrt(2)*chi*train[:,None,None,0]/ph.c['mass_scale'];b=math.sqrt(.5)*(rho+h*chi)*train[:,None,None,0]/ph.c['energy_scale'];den=(a*a+b*b).sqrt()
 rc=(b*math.sqrt(2)*rm-a*math.sqrt(.5)*re)/den;rd=(a*math.sqrt(2)*rm+b*math.sqrt(.5)*re)/den
 loss=(10*rc.square()+rd.square()).mean((1,2))+20*rp.square().mean(1)
 return (loss.mean()+loss.square().mean().sqrt())/1e-7

for kind in ['hard1000','soft10','mean_rms','primitive_rms','constraint10_rms']:
 net.load_state_dict(initial);fn=torch.compile(lambda:objective(kind),fullgraph=True)
 opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe');count=[0]
 def closure():
  count[0]+=1;opt.zero_grad(set_to_none=True);l=fn();l.backward();return l
 start=time.perf_counter();closure();torch.cuda.synchronize();compile_seconds=time.perf_counter()-start
 trajectory=[];start=time.perf_counter()
 for i in range(6):
  opt.step(closure)
  if i in [1,5]:trajectory.append(dict(budget=(i+1)*100,**metrics()))
 torch.cuda.synchronize();item=dict(kind=kind,compile_seconds=compile_seconds,optimization_seconds=time.perf_counter()-start,closures=count[0],actual_iterations=opt.state[next(net.parameters())].get('n_iter'),trajectory=trajectory)
 report['trials'].append(item);(root/'architecture_audit_20260914/loss_ablation.json').write_text(json.dumps(report,indent=2));print(json.dumps(item),flush=True)
