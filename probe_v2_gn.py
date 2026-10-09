import os,json,time,math,copy,argparse,hashlib
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Physics,Domain
from v13_training_v2 import FixedTimeNet,unique_parameters
from run_resumed_robust import batch
from v13_neural_gn_v2 import gn_polish

def main():
 a=argparse.ArgumentParser();a.add_argument('--kind',required=True);a.add_argument('--output',required=True);args=a.parse_args()
 torch.set_default_dtype(torch.float64);torch.set_num_threads(1);root=Path(__file__).resolve().parent;os.chdir(root);out=Path(args.output);out.mkdir(exist_ok=False)
 ph=Physics(device='cuda');d=Domain();source=root/'results_parametric_churkin_hull_20260914';f,ck=mixed.load_family(ph,source/'family.pt')
 if args.kind=='fixed':net=FixedTimeNet(width=288,rank=4).to(ph.z);weights=root/'results_v2_fixed_20260914/candidate.pt'
 else:net=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z);weights=root/'results_v2_original_20260914/candidate.pt'
 net.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True));s=torch.linspace(0,1,17,device='cuda');sv=torch.linspace(0,1,33,device='cuda')
 vp=d.sample(ph,5427,971903,10);pool=unique_parameters(torch.load(source/'counterexamples.pt',weights_only=True,map_location='cuda'));vp=unique_parameters(torch.cat([vp,pool]));vbs=[batch(f,p,f.elapsed,.025,sv) for p in vp.split(512)]
 def evaluate():
  with torch.no_grad():
   values=[];ok=True
   for b in vbs:
    parts=b.parts(ph,net);values.append(c.case_loss(parts));ok=ok and bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
   ls=torch.cat(values)
  return dict(mean=float(ls.mean()),maximum=float(ls.max()),p95=float(ls.quantile(.95)),inside_EOS=ok),ls
 first,ls=evaluate();best=copy.deepcopy(net.state_dict());score=(max(0.,first['maximum']/1e-7-1),first['mean']);report=dict(kind=args.kind,initial=first,records=[],source=str(source),source_manifest_sha256=hashlib.sha256((source/'family.pt').read_bytes()).hexdigest(),t0=f.elapsed,t1=f.elapsed+.025,target=1e-7)
 start=time.perf_counter()
 for phase in range(3):
  metric,ls=evaluate();tp=unique_parameters(torch.cat([d.sample(ph,256,817710+phase,5),vp[ls.topk(128).indices]]));tr=batch(f,tp,f.elapsed,.025,s)
  def callback(x,named,sizes,shapes):
   nonlocal best,score
   with torch.no_grad():
    for (_,w),part,shape in zip(named,x.split(sizes),shapes):w.copy_(part.reshape(shape))
   m,_=evaluate();row=dict(phase=phase,seconds=time.perf_counter()-start,**m);report['records'].append(row);print(json.dumps(row),flush=True)
   ns=(max(0.,m['maximum']/1e-7-1),m['mean'])
   if m['inside_EOS'] and math.isfinite(m['maximum']) and ns<score:score=ns;best=copy.deepcopy(net.state_dict())
   return m['maximum']<=.98e-7 and m['inside_EOS']
  gn_polish(ph,net,tr,iterations=12,cg_steps=100,damping=.01,compiled=True,weighted=True,callback=callback)
  m,_=evaluate()
  if m['maximum']<=1e-7:break
 net.load_state_dict(best);final,_=evaluate();freshp=d.sample(ph,13105,1927713+(args.kind=='fixed'),18);mx=0.;ok=True
 with torch.no_grad():
  for p in freshp.split(1024):
   parts=batch(f,p,f.elapsed,.025,sv).parts(ph,net);value=float(c.case_loss(parts).max());mx=max(mx,value) if math.isfinite(value) else float('inf');ok=ok and bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
 report.update(final=final,fresh_max=mx,passed=final['maximum']<=1e-7 and mx<=1e-7 and ok and final['inside_EOS'],seconds=time.perf_counter()-start)
 torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:report[k] for k in ['kind','initial','final','fresh_max','passed','seconds']}),flush=True)
if __name__=='__main__':main()
