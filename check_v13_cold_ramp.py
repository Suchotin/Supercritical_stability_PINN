"""Cold IC, original ramp, and saved-scenario regression checks."""
import json
import numpy as np
import torch
from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import cold_profile,ContinuousSolution,march_pinn
ns=load_v13();ic=cold_profile(ns)
z=torch.linspace(0,1,193).reshape(-1,1)
y=ic(z)
assert torch.equal(y[:,1],torch.zeros_like(y[:,1]))
assert torch.equal(y[:,0],torch.full_like(y[:,0],ic.g/ns['case_fv'].G0_star))
class Cold(torch.nn.Module):
 def forward(self,z,t):
  a=ic(z)+0*t
  return a[:,:1],a[:,1:],0*t
rm,re,rp,_=ns['lsfvp_residuals'](Cold(),torch.zeros(1,1))
assert rm.abs().max()<5e-10 and rp.abs().max()<1e-10
# The original first recorded power is small but nonzero; do not erase it.
f=ns['forcing'];tau=np.r_[0.,.25,1.,10.,1000.,1797.,2098.]
actual=ns['physics'].forcing.power_torch(torch.tensor(tau)).numpy()
np.testing.assert_allclose(actual,np.interp(tau,f.tau,f.power),rtol=0,atol=0)
print('PASS: uniform cold IC, cold momentum balance, exact original power interpolation and final hold')
p=BASE/'results_v13_continuous_cold_check_cold_ramp/continuous_networks.pt'
if p.exists():
 ck=torch.load(p,weights_only=True)
 assert ck['scenario']=='cold_ramp' and ck['pulse']==0 and ck['initial_q']==0
 sol=ContinuousSolution.load(p,ns);g,h=sol(z,torch.zeros_like(z))
 torch.testing.assert_close(torch.cat([g,h],1),ic(z),rtol=0,atol=0)
 try:
  march_pinn(ns,scenario='hot_pulse',resume=True,output=p.parent)
 except ValueError as e:
  assert 'different physical scenario' in str(e)
 else:raise AssertionError('Cross-scenario resume was accepted')
 print('PASS: saved cold solution and rejection of hot/cold checkpoint mixing')
