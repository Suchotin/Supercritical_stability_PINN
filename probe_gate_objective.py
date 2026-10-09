import argparse,json,time,hashlib
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as m
from run_resumed_adaptive import batch
from probe_resume_capacity import checked
p=argparse.ArgumentParser();p.add_argument('--sharpness',type=float,required=True);p.add_argument('--output',required=True);a=p.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=c.Physics(device='cuda');src=Path('results_parametric_resumed_adaptive_20260914');f,ck=m.load_family(ph,src/'family.pt');r=torch.load(src/'rejected_window.pt',map_location='cuda',weights_only=True)
assert f.elapsed==r['t0'] and abs(r['dt']-.025)<1e-9
out=Path(a.output);out.mkdir(exist_ok=False);net=c.ConditionalNet(**f.arch).to(ph.z);net.load_state_dict(r['weights']);rows,_=c.read_benchmarks()
ps=c.parameters(ph,rows,512,1301);pool=torch.load(src/'counterexamples.pt',map_location='cuda',weights_only=True);ps=torch.cat([ps,pool]);s=torch.linspace(0,1,33,device='cuda')
tr=batch(f,ps,f.elapsed,r['dt'],s)
vp=c.parameters(ph,rows,4096,1302,False);vp=torch.cat([vp,torch.cartesian_prod(*[torch.linspace(*b,11,device='cuda') for b in c.BOUNDS])]);vb=[batch(f,pp,f.elapsed,r['dt'],s) for pp in vp.split(1024)]
# Normalization keeps optimizer gradient scale comparable as temperature changes.
fn=torch.compile(lambda:torch.logsumexp(c.case_loss(tr.parts(ph,net))*(a.sharpness/1e-7),dim=0)/a.sharpness,fullgraph=True)
opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-11,tolerance_change=1e-15,line_search_fn='strong_wolfe')
def closure():
 opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
start=time.perf_counter();best=float('inf');weights=None
for step in range(0,2000,100):
 opt.step(closure)
 if (step+100)%250==0 or (step+100)%500==0:
  value,inside=checked(ph,net,[tr,*vb]);print(json.dumps(dict(steps=step+100,maximum=value,seconds=time.perf_counter()-start)),flush=True)
  if value<best:best=value;weights={k:v.detach().clone() for k,v in net.state_dict().items()}
  if best<8e-8 and inside:break
net.load_state_dict(weights)
fp=c.parameters(ph,rows,8192,898187,False);fp=torch.cat([fp,torch.cartesian_prod(*[torch.linspace(*b,17,device='cuda') for b in c.BOUNDS])]);fm=0.;eos=True
for pp in fp.split(1024):
 value,inside=checked(ph,net,[batch(f,pp,f.elapsed,r['dt'],s)]);fm=max(fm,value);eos=eos and inside
result=dict(t0=f.elapsed,t1=f.elapsed+r['dt'],sharpness=a.sharpness,validation_max=best,fresh_max=fm,inside_EOS=eos,passed=best<=1e-7 and fm<=1e-7 and eos,seconds=time.perf_counter()-start,source_hash=hashlib.sha256((src/'family.pt').read_bytes()).hexdigest())
torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
