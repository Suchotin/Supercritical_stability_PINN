import os,json,math
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics
from run_resumed_robust import batch,base_bulk
root=Path(__file__).resolve().parent;os.chdir(root);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=Physics(device='cuda');f,ck=mixed.load_family(ph,root/'results_parametric_churkin_hull_20260914/family.pt');r=torch.load(root/'results_parametric_churkin_hull_20260914/rejected_window.pt',weights_only=True,map_location='cuda');net=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z);net.load_state_dict(r['weights']);p=ph.z.new_tensor(Domain().spec['benchmarks']);base=base_bulk(f,p);s=torch.linspace(0,1,9,device='cuda');torch.manual_seed(921);probe=torch.randn(8,9,128,device='cuda');res=[]
for dt in [.25,.025,.0025]:
 b=batch(f,p,f.elapsed,dt,s,base);rm,re,rp,h=b.parts(ph,net);rho,chi=ph.rho_chi(h);a=math.sqrt(2)*chi*p[:,None,None,0]/ph.c['mass_scale'];bb=math.sqrt(.5)*(rho+h*chi)*p[:,None,None,0]/ph.c['energy_scale'];den=(a*a+bb*bb).sqrt();rc=(bb*math.sqrt(2)*rm-a*math.sqrt(.5)*re)/den;rd=(a*math.sqrt(2)*rm+bb*math.sqrt(.5)*re)/den
 gc=torch.autograd.grad((rc*probe).mean(),net.space[-1].bias,retain_graph=True)[0];gd=torch.autograd.grad((rd*probe).mean(),net.space[-1].bias)[0]
 res.append(dict(dt=dt,constraint_flow_head_sensitivity=float(gc[:16].norm()),dynamic_enthalpy_head_sensitivity=float(gd[16:].norm())))
(root/'architecture_audit_20260914/dt_sensitivity.json').write_text(json.dumps(res,indent=2));print(res)
