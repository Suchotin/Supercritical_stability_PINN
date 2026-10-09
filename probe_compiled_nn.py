"""Bounded experiment: compile neural physical objective and its exact gradient."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from v13_exact_profile_cache import install_exact_profile_cache
base=Path('/home/suchotin/pinn/Supercritical_stability_PINN');os.chdir(base)
n=json.loads((base/'pinn_v13_cold_ramp.ipynb').read_text());__import__('sys').modules['compile_probe']=__import__('types').ModuleType('compile_probe');ns=__import__('sys').modules['compile_probe'].__dict__
for c in n['cells'][:21]:
 if c['cell_type']=='code':exec(''.join(c['source']),ns)
install_exact_profile_cache(ns['NeuralProfile'])
ck=torch.load(base/'results_v13_cold_accelerated_isolated_at_1750/continuous_networks.pt',map_location='cpu',weights_only=True)
p=ns['NeuralProfile'](ns['cold_profile'](ns));p.ns=ns
for w,dt in zip(ck['windows'],ck['factors']):
 net=ns['SeparableMLP'](16,2).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(w);p.append_window(net,dt)
t=sum(ck['factors']);model=ns['WindowPINN'](p,t,1/ns['K_TIME'],16,2,net,ns,'separable')
problem=ns['NeuralResidualVector'](ns,model,nt=32)
# No reference trajectories or prescribed temporal frequencies.
def objective(flat):return problem(flat).square().sum()*1e6
vg=torch.func.grad_and_value(objective)
x=problem.initial
start=time.perf_counter();g0,v0=vg(x);torch.cuda.synchronize();print('EAGER_VALUE',float(v0),flush=True)
compiled=torch.compile(vg,fullgraph=True,mode='reduce-overhead')
g1,v1=compiled(x);torch.cuda.synchronize()
print('COMPILE_SECONDS',time.perf_counter()-start,flush=True)
torch.testing.assert_close(g0,g1,rtol=1e-7,atol=1e-7);torch.testing.assert_close(v0,v1,rtol=1e-8,atol=1e-8)
start=time.perf_counter()
for _ in range(100):compiled(x)
torch.cuda.synchronize();print('COMPILED_100_EVAL_SECONDS',time.perf_counter()-start,flush=True)
def fun(xx):
 flat=torch.as_tensor(xx,device=x.device,dtype=x.dtype)
 g,v=compiled(flat)
 return float(v.detach()),g.detach().cpu().numpy().copy()
start=time.perf_counter();r=minimize(fun,x.cpu().numpy(),jac=True,method='L-BFGS-B',options=dict(maxiter=1500,ftol=1e-14,gtol=1e-8,maxls=40))
problem.install(r.x)
checks=t+model.dt*torch.linspace(0,1,101,device=x.device,dtype=x.dtype).reshape(-1,1)
l,parts,rr,_=ns['residual_stats'](ns,model,checks)
report=dict(seconds=time.perf_counter()-start,iterations=r.nit,evals=r.nfev,heldout_loss=float(l.detach()),message=str(r.message))
print('COMPILED_OPTIMIZER',report,flush=True)
(base/'acceleration_probe/compiled_probe.json').write_text(json.dumps(report,indent=2))
