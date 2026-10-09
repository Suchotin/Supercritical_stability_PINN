from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import *
from v13_nn_lm import *
import json,time
ns=load_v13();torch.manual_seed(42)
initial,power=steady_profile(ns,1760);ns['physics'].forcing=PulseForcing(power,.005)
profile=NeuralProfile(initial);profile.ns=ns
model=WindowPINN(profile,0,.5/ns['K_TIME'],width=16,depth=2,ns=ns,network_kind='separable')
ck=torch.load(BASE/'results_v13_continuous_separable_1760/failed_window.pt',weights_only=True)
model.correction.load_state_dict(ck['correction'])
p=NeuralResidualVector(ns,model,16)
l,_,_,_=residual_stats(ns,model,model.t0+model.dt*p.s)
err=abs(float(l.detach())-float(p(p.initial).square().sum().detach()))
print('Forward time AD vs original reverse AD loss:',err,flush=True);assert err<1e-12
print('Parameters',len(p.initial),flush=True)
t=time.time();meta=lm_polish(ns,model,nt=16,max_nfev=160);print(meta,flush=True)
l,parts,rr,aux=residual_stats(ns,model,model.dt*torch.linspace(0,1,65).reshape(-1,1))
result=dict(loss=float(l.detach()),parts=parts.detach().tolist(),maximum=[float(x.detach().abs().max()) for x in rr],seconds=time.time()-t,optimizer=meta)
print('FINAL',result,flush=True)
(BASE/'continuous_separable_lm_result.json').write_text(json.dumps(result,indent=2))
torch.save(model.correction.state_dict(),BASE/'continuous_separable_lm_weights.pt')
