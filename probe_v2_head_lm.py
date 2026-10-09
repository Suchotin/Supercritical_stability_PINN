"""Joint dense LM over the NN output head. Diagnostic only; no state integration."""
import os,time,json,math,copy,hashlib
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics
from v13_training_v2 import FixedTimeNet,unique_parameters
from run_resumed_robust import batch

def main():
 root=Path(__file__).resolve().parent;os.chdir(root);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
 out=root/'results_v2_head_lm_retry_20260914';out.mkdir(exist_ok=False);source=root/'results_parametric_churkin_hull_20260914';ph=Physics(device='cuda');d=Domain();f,ck=mixed.load_family(ph,source/'family.pt')
 net=FixedTimeNet(width=288,rank=4).to(ph.z);net.load_state_dict(torch.load(root/'results_v2_gn_fixed_20260914/candidate.pt',map_location='cuda',weights_only=True))
 t0=f.elapsed;dt=.025;s=torch.linspace(0,1,9,device='cuda');sv=torch.linspace(0,1,33,device='cuda');pool=unique_parameters(torch.load(source/'counterexamples.pt',map_location='cuda',weights_only=True));vp=unique_parameters(torch.cat([d.sample(ph,5427,971903,10),pool]));vbs=[batch(f,p,t0,dt,sv) for p in vp.split(512)]
 def evaluate():
  values=[];inside=True
  with torch.no_grad():
   for b in vbs:
    parts=b.parts(ph,net);values.append(c.case_loss(parts));inside &= bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
  l=torch.cat(values);return dict(mean=float(l.mean()),p95=float(l.quantile(.95)),maximum=float(l.max()),inside_EOS=inside),l
 def pack():return torch.cat([net.space[-1].weight.detach(),net.space[-1].bias.detach()[:,None]],1).flatten()
 def unpack(x):
  with torch.no_grad():w=x.reshape(8,289);net.space[-1].weight.copy_(w[:,:288]);net.space[-1].bias.copy_(w[:,288])
 def prepare(p):
  b=batch(f,p,t0,dt,s)
  with torch.no_grad():
   zz=(2*torch.log1p(64*ph.zg)/math.log(65)-1)[None,:,None].expand(len(p),-1,-1);a=torch.cat([zz,b.pn[:,None,:].expand(-1,len(ph.zg),-1),b.context],-1);h=net.space[:-1](a);h=torch.cat([h,torch.ones_like(h[...,:1])],-1)
   qscale=1+(2/3)*b.pn[:,2];nspc=b.pn[:,0]+1.5;rho=2*b.context[...,1]
   gain=torch.stack([qscale[:,None]*(-2*b.context[...,2]/rho)/.2571,qscale[:,None]/(nspc[:,None]*rho)],-1)
   tb,tbd=net.basis(s)
  return (h,gain,b.base,p,b.dp,b.rho_in,b.q,tb,tbd,b.ds)
 def parts_head(x,H,gain,base,p,dp,rho,q,tb,tbd,ds):
  a=(H@x.reshape(8,289).T).reshape(len(p),len(ph.zg),2,4)*gain[...,None]
  delta=torch.einsum('bzcr,tr->btzc',a,tb)/2;derivative=torch.einsum('bzcr,tr->btzc',a,tbd)/2;ss=s[None,:,None,None]
  y=base[:,None]+ds*ss*delta;yt=delta+ss*derivative
  return ph.residual(y,yt,p,q,dp,rho)
 def residual(x,H,gain,base,p,dp,rho,q,tb,tbd,ds,weights):
  rm,re,rp,_=parts_head(x,H,gain,base,p,dp,rho,q,tb,tbd,ds);wm=weights[:,None,None];wp=weights[:,None]
  # Per-case sums match original case_loss, apart from common scale.
  return torch.cat([(rm*wm*math.sqrt(2/(len(s)*len(ph.z)))).flatten(),(re*wm*math.sqrt(.5/(len(s)*len(ph.z)))).flatten(),(rp*wp*math.sqrt(20/len(s))).flatten()])/math.sqrt(1e-7)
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
 for iteration in range(6):
  _,loss=evaluate();tp=unique_parameters(torch.cat([d.sample(ph,256,892131,5),vp[loss.topk(128).indices]]));chunks=list(tp.split(16));sizes=[len(p) for p in chunks];cached=[prepare(torch.cat([p,p[:1].expand(16-len(p),-1)])) if len(p)<16 else prepare(p) for p in chunks]
  gram=torch.zeros(len(x),len(x),device='cuda');rhs=torch.zeros_like(x);cost=0.;weights_list=[];ts=time.perf_counter()
  with torch.no_grad():
   all_loss=torch.cat([c.case_loss(parts_head(x,*args)) for args in cached]);mean=all_loss.mean()
   for args,nvalid in zip(cached,sizes):
    l=c.case_loss(parts_head(x,*args));weights=(1+10*(l/mean-1).clamp_min(0)).sqrt();weights[nvalid:]=0;weights_list.append(weights)
    args=(*args,weights);r=residual(x,*args);J=torch.cat([jv(x,V,*args) for V in eye.split(32)],0)[:len(x)].T.contiguous();gram.add_(J.T@J);rhs.add_(J.T@r);cost+=float(r.square().sum());del J
   torch.cuda.synchronize();jac_seconds=time.perf_counter()-ts
   diag=gram.diag().clamp_min(gram.diag().mean()*1e-10);scale=diag.sqrt();normal=gram/(scale[:,None]*scale[None,:]);g=rhs/scale;accepted=False
   for retry in range(5):
    matrix=normal+damping*torch.eye(len(x),device='cuda');step=torch.linalg.solve(matrix,-g)/scale;candidate=x+step;newcost=0.;inside=True
    for args,w in zip(cached,weights_list):
     r=residual(candidate,*args,w);newcost+=float(r.square().sum());h=parts_head(candidate,*args)[3];inside &= bool(torch.isfinite(h).all() and ((h>=ph.c['h_lo'])&(h<=ph.c['h_hi'])).all())
    if math.isfinite(newcost) and newcost<cost and inside:x=candidate;damping=max(damping/3,1e-8);accepted=True;break
    damping*=10
   unpack(x)
  metric,_=evaluate();newscore=(max(0,metric['maximum']/1e-7-1),metric['mean'])
  if metric['inside_EOS'] and math.isfinite(metric['maximum']) and newscore<score:score=newscore;best=x.clone()
  row=dict(iteration=iteration,seconds=time.perf_counter()-start,jacobian_seconds=jac_seconds,cost=cost,newcost=newcost,accepted=accepted,damping=damping,training_cases=len(tp),validation=metric);report['records'].append(row);print(json.dumps(row),flush=True);(out/'progress.json').write_text(json.dumps(report,indent=2))
  if metric['maximum']<=.98e-7 or time.perf_counter()-start>480:break
 unpack(best);final,_=evaluate();fp=d.sample(ph,13105,2287113,18);mx=0.;ok=True
 with torch.no_grad():
  for p in fp.split(1024):
   parts=batch(f,p,t0,dt,sv).parts(ph,net);v=float(c.case_loss(parts).max());mx=max(mx,v) if math.isfinite(v) else float('inf');ok &= bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
 report.update(final=final,fresh_max=mx,passed=final['maximum']<=1e-7 and mx<=1e-7 and final['inside_EOS'] and ok,seconds=time.perf_counter()-start)
 torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:report[k] for k in ['initial','final','fresh_max','passed','seconds','residual_parity']}),flush=True)
if __name__=='__main__':main()
