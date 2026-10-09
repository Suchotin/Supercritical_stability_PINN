"""Read-only architecture diagnostics plus bounded optimizer probes; never accept states."""
import os,json,time,math,copy
from pathlib import Path
import numpy as np
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics
from run_resumed_robust import batch,base_bulk

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'architecture_audit_20260914';out.mkdir(exist_ok=True)
ph=Physics(device='cuda');dom=Domain();src=root/'results_parametric_churkin_hull_20260914';f,ck=mixed.load_family(ph,src/'family.pt');rej=torch.load(src/'rejected_window.pt',map_location='cuda',weights_only=True)
net=c.ConditionalNet(width=rej['weights']['space.0.weight'].shape[0],depth=2,rank=16).to(ph.z);net.load_state_dict(rej['weights']);dt=rej['dt'];t0=rej['t0']
report=dict(elapsed=f.elapsed,networks=len(f.nets),arch=f.arch,rejected_dt=dt,parameters=sum(p.numel() for p in net.parameters()),history_parameters=sum(p.numel() for n in f.nets for p in n.parameters()),results={})
def save(): (out/'diagnostics.json').write_text(json.dumps(report,indent=2));
def sync():torch.cuda.synchronize()
def timed(fn,n=3):
 fn();sync();start=time.perf_counter()
 for _ in range(n):fn()
 sync();return (time.perf_counter()-start)/n

def seam(base,p,t):
 # Best possible h derivative at fixed y; momentum can be satisfied by g derivative.
 _,dp,rhoin=ph.cold(p);q=ph.power(ph.z.new_tensor([t]),p)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
 parts=ph.residual(base[:,None],torch.zeros_like(base[:,None]),p,q,dp,rhoin)
 h=parts[3][:,0];rho,chi=ph.rho_chi(h);aa=chi*p[:,0,None]/ph.c['mass_scale'];cc=(rho+h*chi)*p[:,0,None]/ph.c['energy_scale']
 b=parts[0][:,0];d=parts[1][:,0];v=-(2*aa*b+.5*cc*d)/(2*aa**2+.5*cc**2)
 loss=(2*(aa*v+b)**2+.5*(cc*v+d)**2).mean(-1)
 return loss,v

start=time.perf_counter();p=dom.sample(ph,5427,901731,10);pool=torch.load(src/'counterexamples.pt',map_location='cuda',weights_only=True);p=torch.cat([p,pool]);p=torch.unique(p,dim=0)
values=[];components=[];floors=[];bases=[];s=torch.linspace(0,1,33,device='cuda')
with torch.no_grad():
 for pp in p.split(256):
  bb=base_bulk(f,pp);b=batch(f,pp,t0,dt,s,bb);parts=b.parts(ph,net)
  comp=torch.stack([2*parts[0].square().mean((1,2)),.5*parts[1].square().mean((1,2)),20*parts[2].square().mean(1)],-1)
  components.append(comp);values.append(comp.sum(-1));floors.append(seam(bb,pp,t0)[0]);bases.append(bb)
loss=torch.cat(values);comp=torch.cat(components);floor=torch.cat(floors);base=torch.cat(bases);order=loss.argsort(descending=True);worst=order[0];top=order[:128]
report['results']['domain']=dict(cases=len(p),max_loss=float(loss.max()),median=float(loss.median()),worst_parameters=p[worst].tolist(),worst_components=comp[worst].tolist(),seam_lower_bound_max=float(floor.max()),worst_seam_lower_bound=float(floor[worst]),seam_floor_contribution_33points=float(floor.max()/33),seconds=time.perf_counter()-start)
print('DOMAIN',report['results']['domain'],flush=True);save()
with torch.no_grad():
 ss=torch.linspace(0,1,129,device='cuda');wb=batch(f,p[worst:worst+1],t0,dt,ss,base[worst:worst+1]);parts=wb.parts(ph,net)
 tc=torch.stack([2*parts[0].square().mean(-1),.5*parts[1].square().mean(-1),20*parts[2].square()],-1)[0]
 report['results']['worst_time_curve']=dict(s=ss.tolist(),components=tc.tolist())
 rm,re,rp,h=parts;rh=re-h*ph.c['mass_scale']/ph.c['energy_scale']*rm
 report['results']['physical_ranges']=dict(h_min=float(h.min()),h_max=float(h.max()),flow_min=float(base[...,0].min()*ph.c['G0_star']*ph.c['K_FLOW']),rm_max=float(rm.abs().max()),re_max=float(re.abs().max()),rp_max=float(rp.abs().max()),rh_max=float(rh.abs().max()))
 # Frozen-history consistency, on same independently selected parameters.
 hp=p[top[:64]];b0=ph.initial(ph.zg,hp);pn=ph.normalize(hp);elapsed=0.;history=[]
 for i,(old,ds) in enumerate(zip(f.nets,f.dts)):
  ctx=ph.context(b0,hp);b0=b0+ds*old.terminal(ph.zg,pn,ctx);elapsed+=ds*ph.c['K_TIME']
  floor_i,_=seam(b0,hp,elapsed);history.append(dict(index=i,elapsed=elapsed,floor_max=float(floor_i.max()),floor_mean=float(floor_i.mean())))
 report['results']['seam_history']=history
 # Basis saturation and numerical rank, evaluated at worst profiles.
 b=batch(f,hp,t0,dt,s);pn=b.pn;ctx=b.context;zz=(2*torch.log1p(64*ph.zg)/math.log(65)-1)[None,:,None].expand(len(hp),-1,-1)
 xx=torch.cat([zz,pn[:,None,:].expand(-1,len(ph.zg),-1),ctx],-1);acts=[]
 for layer in net.space:
  xx=layer(xx)
  if isinstance(layer,torch.nn.Tanh):acts.append(dict(saturated_fraction=float((xx.abs()>.99).double().mean()),mean_abs=float(xx.abs().mean())))
 feat=net.features(ph.zg,pn,ctx)[0].reshape(-1,16);ts=torch.cat([(2*s-1)[:,None],pn[0:1].expand(len(s),-1)],-1);tb,tbd=c.time_dual(net.time,ts)
 report['results']['basis']=dict(space_tanh=acts,space_singular_values=torch.linalg.svdvals(feat).tolist(),time_singular_values=torch.linalg.svdvals(tb).tolist(),time_derivative_singular_values=torch.linalg.svdvals(tbd).tolist())
 report['results']['softmax']={str(k):dict(effective_cases=float(1/torch.softmax(loss*(k/1e-7),0).square().sum()),max_weight=float(torch.softmax(loss*(k/1e-7),0).max())) for k in [1,10,100,1000]}
save();print('SEAM',report['results']['seam_history'][-1],flush=True)
# Gradient decomposition on worst parameter batch, same weights for three equations.
gb=batch(f,p[top],t0,dt,s,base[top]);pars=list(net.parameters());parts=gb.parts(ph,net)
ls=[2*parts[0].square().mean((1,2)),.5*parts[1].square().mean((1,2)),20*parts[2].square().mean(1)];weights=torch.softmax(sum(ls).detach()*1000/1e-7,0)
grads=[]
for l in ls:
 gg=torch.autograd.grad((l*weights).sum(),pars,retain_graph=True,allow_unused=True);grads.append(torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(v).reshape(-1) for g,v in zip(gg,pars)]))
G=torch.stack(grads);norm=G.norm(dim=1);report['results']['gradients']=dict(norms=norm.tolist(),cosines=(G@G.T/(norm[:,None]*norm[None,:])).tolist());save()
# Timings on representative full training set, no optimisation of saved weights.
trainp=dom.sample(ph,684,1301,5);trainp=torch.cat([trainp,p[top],pool[:1536]])
tr=batch(f,trainp,t0,dt,s)
report['results']['timings']=dict(training_cases=len(trainp),profile_512_seconds=timed(lambda:base_bulk(f,p[:512])),cold_512_seconds=timed(lambda:ph.cold(p[:512])),sample_13105_seconds=timed(lambda:dom.sample(ph,13105,901721,18),n=1))
fn=torch.compile(lambda:torch.logsumexp(c.case_loss(tr.parts(ph,net))*(1000/1e-7),0)/1000,fullgraph=True)
def closure():net.zero_grad(set_to_none=True);v=fn();v.backward();return v
compile_start=time.perf_counter();closure();sync();report['results']['timings']['compile_first_forward_backward_seconds']=time.perf_counter()-compile_start
report['results']['timings']['forward_backward_seconds']=timed(closure,n=5)
# Real L-BFGS iterations/evaluations: max_iter is only a budget, not actual steps.
opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe');nclosure=0
original_closure=closure
def count_closure():
 global nclosure
 nclosure+=1;return original_closure()
steps=[]
for _ in range(3):
 n0=nclosure;it0=opt.state[pars[0]].get('n_iter',0);start=time.perf_counter();v=opt.step(count_closure);sync()
 steps.append(dict(seconds=time.perf_counter()-start,closures=nclosure-n0,actual_iterations=opt.state[pars[0]].get('n_iter',0)-it0,objective_returned=float(v)))
report['results']['lbfgs_actual_steps']=steps
report['results']['timings']['peak_gpu_GiB']=torch.cuda.max_memory_allocated()/2**30
save();print('DONE',json.dumps({k:report['results'][k] for k in ['softmax','gradients','timings','lbfgs_actual_steps']}),flush=True)
