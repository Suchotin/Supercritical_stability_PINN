"""Fixed-regime minimax Gauss-Newton over a neural head; no state integration."""
import os,time,json,math,copy,hashlib
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics
from v13_training_v2 import FixedTimeNet,unique_parameters
from v13_causal_enriched import CausalEnrichedNet
from run_resumed_robust import batch

def main():
 root=Path(__file__).resolve().parent;os.chdir(root);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
 out=root/'results_causal_head_minimax_20260915';out.mkdir(exist_ok=False);source=root/'results_parametric_churkin_hull_20260914';ph=Physics(device='cuda');d=Domain();f,ck=mixed.load_family(ph,source/'family.pt')
 torch.manual_seed(99173);old=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z);old.load_state_dict(torch.load(source/'rejected_window.pt',map_location='cuda',weights_only=True)['weights']);net=CausalEnrichedNet(old,ph.normalize(ph.z.new_tensor(d.spec['benchmarks'])),width=32).to(ph.z)
 t0=f.elapsed;dt=.025;s=torch.linspace(0,1,17,device='cuda');sv=torch.linspace(0,1,33,device='cuda');pool=unique_parameters(torch.load(source/'counterexamples.pt',map_location='cuda',weights_only=True));vp=unique_parameters(torch.cat([d.sample(ph,5427,971903,10),pool]));vbs=[batch(f,p,t0,dt,sv) for p in vp.split(512)]
 def evaluate():
  values=[];inside=True
  with torch.no_grad():
   for b in vbs:
    parts=b.parts(ph,net);values.append(c.case_loss(parts));inside &= bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
  l=torch.cat(values);return dict(mean=float(l.mean()),p95=float(l.quantile(.95)),maximum=float(l.max()),inside_EOS=inside),l
 def pack():return torch.cat([net.space[-1].weight.detach(),net.space[-1].bias.detach()[:,None]],1).flatten()
 def unpack(x):
  with torch.no_grad():w=x.reshape(64,33);net.space[-1].weight.copy_(w[:,:32]);net.space[-1].bias.copy_(w[:,32])
 def prepare(p):
  b=batch(f,p,t0,dt,s)
  with torch.no_grad():
   zz=(2*torch.log1p(64*ph.zg)/math.log(65)-1)[None,:,None].expand(len(p),-1,-1);a=torch.cat([(2*ph.zg-1)[None,:,None].expand(len(p),-1,-1),zz,b.pn[:,None,:].expand(-1,len(ph.zg),-1),b.context],-1);h=net.space[:-1](a);h=torch.cat([h,torch.ones_like(h[...,:1])],-1)
   qscale=1+(2/3)*b.pn[:,2];nspc=b.pn[:,0]+1.5;rho=2*b.context[...,1]
   gain=torch.stack([qscale[:,None]*(-2*b.context[...,2]/rho)/.2571,qscale[:,None]/(nspc[:,None]*rho)],-1)
   tb,tbd=net.basis(s);delta0,derivative0=net.base.grid(ph.zg,s,b.pn,b.context);gates=torch.softmax(-(b.pn[:,None,:]-net.centers[None,:,:]).square().sum(-1)/(2*net.bandwidth**2),-1)
  return (h,gain,b.base,p,b.dp,b.rho_in,b.q,tb,tbd,b.ds,delta0,derivative0,gates)
 def parts_head(x,H,gain,base,p,dp,rho,q,tb,tbd,ds,delta0,derivative0,gates):
  a=(H@x.reshape(64,33).T).reshape(len(p),len(ph.zg),8,2,4);a=(a*gates[:,None,:,None,None]).sum(2)*gain[...,None]
  delta=delta0+torch.einsum('bzcr,tr->btzc',a,tb)/2;derivative=derivative0+torch.einsum('bzcr,tr->btzc',a,tbd)/2;ss=s[None,:,None,None]
  y=base[:,None]+ds*ss*delta;yt=delta+ss*derivative
  return ph.residual(y,yt,p,q,dp,rho)
 def residual(x,H,gain,base,p,dp,rho,q,tb,tbd,ds,delta0,derivative0,gates,weights):
  rm,re,rp,_=parts_head(x,H,gain,base,p,dp,rho,q,tb,tbd,ds,delta0,derivative0,gates);wm=weights[:,None,None];wp=weights[:,None]
  # Per-case sums match original case_loss, apart from common scale.
  return torch.cat([(rm*wm*math.sqrt(2/(len(s)*len(ph.z)))).flatten(1),(re*wm*math.sqrt(.5/(len(s)*len(ph.z)))).flatten(1),rp*wp*math.sqrt(20/len(s))],1).flatten()/math.sqrt(1e-7)
 def directions_jvp(x,V,*args):return torch.vmap(lambda v:torch.func.jvp(lambda xx:residual(xx,*args),(x,),(v,))[1])(V)
 jv=torch.compile(directions_jvp,fullgraph=True)
 initial,loss=evaluate();x=pack();best=x.clone();score=(max(0,initial['maximum']/1e-7-1),initial['mean']);damping=.01
 report=dict(t0=t0,t1=t0+dt,source=str(source),source_manifest_sha256=hashlib.sha256((source/'family.pt').read_bytes()).hexdigest(),initial=initial,head_parameters=len(x),records=[])
 # Check cached-head implementation against the original neural forward/derivative.
 pp=vp[:3];args=prepare(pp)
 with torch.no_grad():
  a=parts_head(x,*args);b=batch(f,pp,t0,dt,s).parts(ph,net);report['residual_parity']=max(float((aa-bb).abs().max()) for aa,bb in zip(a,b))
 assert report['residual_parity']<1e-10
 start=time.perf_counter();eye=torch.cat([torch.eye(len(x),device='cuda'),torch.zeros((-len(x))%32,len(x),device='cuda')])
 # Fixed regime set, including all previous diagnostic points. This set is
 # optimization data; a distinct fresh set is used once after optimization.
 tp=unique_parameters(torch.cat([d.sample(ph,2048,1153210,8),vp]))
 chunks=list(tp.split(16));sizes=[len(p) for p in chunks]
 cached=[prepare(torch.cat([p,p[:1].expand(16-len(p),-1)])) if len(p)<16 else prepare(p) for p in chunks]
 report['training_cases']=len(tp);report['fresh_seed']=5153229
 def training_losses(x):
  ls=[];inside=True
  for args,nvalid in zip(cached,sizes):
   parts=parts_head(x,*args);ls.append(c.case_loss(parts)[:nvalid]/1e-7);h=parts[3][:nvalid]
   inside &= bool(torch.isfinite(h).all() and ((h>=ph.c['h_lo'])&(h<=ph.c['h_hi'])).all())
  return torch.cat(ls),inside
 def simplex(v):
  u=torch.sort(v,descending=True).values;css=u.cumsum(0)-1;ids=torch.arange(1,len(u)+1,device=v.device)
  valid=u-css/ids>0;rho=valid.sum()-1;theta=css[rho]/(rho+1)
  return (v-theta).clamp_min(0)
 damping=.01;stale=0
 for iteration in range(12):
  gram=torch.zeros(len(x),len(x),device='cuda');grads=[];losses=[];ts=time.perf_counter()
  with torch.no_grad():
   for args,nvalid in zip(cached,sizes):
    weights=torch.ones(16,device='cuda');weights[nvalid:]=0;rr=residual(x,*args,weights).reshape(16,-1)
    J=torch.cat([jv(x,V,*args,weights) for V in eye.split(32)],0)[:len(x)].reshape(len(x),16,-1).permute(1,2,0).contiguous()
    jf=J.flatten(0,1);gram.add_(jf.T@jf)
    grads.append(2*torch.einsum('bm,bmn->bn',rr,J)[:nvalid]);losses.append(rr.square().sum(1)[:nvalid]);del J,jf
   G=torch.cat(grads);losses=torch.cat(losses);H=2*gram/len(tp)
   diag=H.diag().clamp_min(H.diag().mean()*1e-10);scale=diag.sqrt();Hs=H/(scale[:,None]*scale[None,:]);Gs=G/scale[None,:]
   jac_seconds=time.perf_counter()-ts;oldmax=float(losses.max());accepted=False
   for attempt in range(4):
    inverse=torch.linalg.solve(Hs+damping*torch.eye(len(x),device='cuda'),Gs.T)
    # Dual of min_d max_i(loss_i + grad_i*d) + 1/2*d^T*H*d.
    K=Gs@inverse;K=(K+K.T)/2
    # PSD upper bound avoids an expensive full eigendecomposition.
    lip=K.abs().sum(1).max().clamp_min(1e-12)
    lam=torch.softmax(20*(losses-losses.max()),0);y=lam.clone();acc=1.
    for k in range(800):
     next_lam=simplex(y-(K@y-losses)/lip);next_acc=(1+math.sqrt(1+4*acc*acc))/2
     y=next_lam+(acc-1)/next_acc*(next_lam-lam);lam=next_lam;acc=next_acc
    step=-(inverse@lam)/scale;linear_max=float((losses+G@step).max());chosen_alpha=0.
    for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
     candidate=x+alpha*step;newloss,inside=training_losses(candidate);newmax=float(newloss.max())
     if math.isfinite(newmax) and newmax<oldmax-1e-8 and inside:
      x=candidate;accepted=True;chosen_alpha=alpha;break
    if accepted:damping=max(damping/2,1e-7);break
    damping*=10
   unpack(x)
  metric,_=evaluate();newscore=(max(0,metric['maximum']/1e-7-1),metric['mean'])
  if metric['inside_EOS'] and math.isfinite(metric['maximum']) and newscore<score:score=newscore;best=x.clone();stale=0
  else:stale+=1
  row=dict(iteration=iteration,seconds=time.perf_counter()-start,jacobian_seconds=jac_seconds,training_max_before=oldmax*1e-7,training_max_after=newmax*1e-7,predicted_max=linear_max*1e-7,step_accepted=accepted,alpha=chosen_alpha,damping=damping,validation=metric)
  report['records'].append(row);print(json.dumps(row),flush=True);(out/'progress.json').write_text(json.dumps(report,indent=2))
  torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'latest.pt')
  if metric['maximum']<=.97e-7 or time.perf_counter()-start>600 or stale>=4:break
 unpack(best);final,_=evaluate();fp=d.sample(ph,13105,5153229,18);mx=0.;ok=True
 with torch.no_grad():
  for p in fp.split(1024):
   parts=batch(f,p,t0,dt,sv).parts(ph,net);v=float(c.case_loss(parts).max());mx=max(mx,v) if math.isfinite(v) else float('inf');ok &= bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
 with torch.no_grad():training_final,training_inside=training_losses(best)
 report.update(final=final,training_final_max=float(training_final.max())*1e-7,fresh_max=mx,passed=final['maximum']<=1e-7 and mx<=1e-7 and float(training_final.max())<=1 and final['inside_EOS'] and ok and training_inside,seconds=time.perf_counter()-start)
 report['architecture']=net.architecture();torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:report[k] for k in ['initial','final','fresh_max','passed','seconds','residual_parity']}),flush=True)
if __name__=='__main__':main()
