"""Compare exact cache to original fields, derivatives and residual gradients."""
import copy,time,json
import numpy as np
import torch
from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import NeuralProfile,cold_profile,SeparableMLP,WindowPINN,residual_stats
from v13_exact_profile_cache import install_exact_profile_cache
ns=load_v13();torch.manual_seed(2026)
class CachedProfile(NeuralProfile):pass
install_exact_profile_cache(CachedProfile)
a=NeuralProfile(cold_profile(ns));a.ns=ns
b=CachedProfile(cold_profile(ns));b.ns=ns
z=ns['zp_t'].repeat(32,1)
net=SeparableMLP(16,2)
# Small corrections retain a physical cold profile in this synthetic benchmark.
with torch.no_grad():net.space[-1].weight.mul_(.01)
start=time.perf_counter()
for k in range(100):
 a(z);a.append_window(net,.01);a(z)
baseline=time.perf_counter()-start
start=time.perf_counter()
for k in range(100):
 b(z);b.append_window(net,.01);b(z)
optimized=time.perf_counter()-start
err=float((a(z)-b(z)).abs().max())
assert err<1e-12,err
for coords in [torch.rand(193,1),ns['zp_t'].repeat(7,1),z]:
 torch.testing.assert_close(a(coords),b(coords),rtol=1e-12,atol=1e-12)
za=torch.rand(73,1,requires_grad=True);zb=za.detach().clone().requires_grad_()
da=torch.autograd.grad(a(za).sum(),za)[0];db=torch.autograd.grad(b(zb).sum(),zb)[0]
torch.testing.assert_close(da,db,rtol=1e-12,atol=1e-12)
ma=WindowPINN(a,0,.5/ns['K_TIME'],16,2,net,ns,'separable')
mb=WindowPINN(b,0,.5/ns['K_TIME'],16,2,net,ns,'separable')
times=torch.linspace(0,ma.dt,5).reshape(-1,1)
la=residual_stats(ns,ma,times)[0];lb=residual_stats(ns,mb,times)[0]
la.backward();lb.backward()
for pa,pb in zip(ma.correction.parameters(),mb.correction.parameters()):
 torch.testing.assert_close(pa.grad,pb.grad,rtol=1e-10,atol=1e-12)
r=dict(synthetic_prefix_windows=100,time_nodes=32,baseline_seconds=baseline,cached_seconds=optimized,
       prefix_benchmark_speedup=baseline/optimized,max_field_error=err,
       checks='fields, arbitrary coordinates, spatial AD, physical loss gradients: PASS',
       scope='Prefix evaluation only on CPU; not an end-to-end speedup for the live run')
print(r);(BASE/'exact_cache_check.json').write_text(json.dumps(r,indent=2))
