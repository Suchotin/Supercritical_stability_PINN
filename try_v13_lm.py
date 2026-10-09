from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import *
from v13_nn_lm import *
import json
ns=load_v13();torch.manual_seed(42)
initial,power=steady_profile(ns,1760);ns['physics'].forcing=PulseForcing(power,.005)
profile=NeuralProfile(initial);profile.ns=ns
model=WindowPINN(profile,0,.5/ns['K_TIME'],width=16,depth=3,ns=ns)
print(train_window(ns,model,adam=200,lbfgs=1000,rounds=1),flush=True)
p=NeuralResidualVector(ns,model,12)
l,_,_,_=residual_stats(ns,model,model.t0+model.dt*p.s)
err=abs(float(l.detach())-float(p(p.initial).square().sum().detach()))
print('Manual time derivative vs original autograd loss:',err,flush=True);assert err<1e-12
print(lm_polish(ns,model,max_nfev=80),flush=True)
l,parts,rr,aux=residual_stats(ns,model,model.dt*torch.linspace(0,1,33).reshape(-1,1))
result=dict(loss=float(l.detach()),parts=parts.detach().tolist(),maximum=[float(x.detach().abs().max()) for x in rr])
print('FINAL',result,flush=True)
(BASE/'continuous_lm_result.json').write_text(json.dumps(result,indent=2))
torch.save(model.correction.state_dict(),BASE/'continuous_lm_weights.pt')
