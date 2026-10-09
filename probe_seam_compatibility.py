import torch,json
from pathlib import Path
from v13_parametric_neural import *
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=Physics('v13_parametric_physics_iapws_cold.npz',device='cuda');rows,_=read_benchmarks();p=parameters(ph,rows,512,1301)
f=load_family(ph,Path('results_expanded_eos_dense/family.pt'));y=f.profile(ph.zg,p)[:,None];yt=torch.zeros_like(y)
_,dp,rin=ph.cold(p);q=ph.power(ph.z.new_tensor([f.elapsed]),p)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
b,d,rp,h=ph.residual(y,yt,p,q,dp,rin);rho,chi=ph.rho_chi(h)
a=chi/ph.c['mass_scale'];c=(rho+h*chi)/ph.c['energy_scale']
ht=-(2*a*b+.5*c*d)/(2*a*a+.5*c*c)
floor=2*(a*ht+b).square().mean((1,2))+.5*(c*ht+d).square().mean((1,2))
top=torch.topk(floor,8)
print(json.dumps({'time':f.elapsed,'pointwise_minimum_case_loss':top.values.tolist(),'parameters':p[top.indices].tolist(),'minimum_window_loss_with_17_uniform_times':float(floor.max()/17)},indent=2))
