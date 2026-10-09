from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import *
ns=load_v13();ic,power=steady_profile(ns,1760);ns['physics'].forcing=PulseForcing(power,.005)
p=NeuralProfile(ic);p.ns=ns
m=WindowPINN(p,0,.5/ns['K_TIME'],16,2,ns=ns,network_kind='separable')
loss,_,_,_=residual_stats(ns,m,torch.linspace(0,m.dt,9).reshape(-1,1));loss.backward()
for name,param in m.correction.named_parameters():
    assert param.requires_grad and param.grad is not None
    assert torch.isfinite(param.grad).all() and param.grad.norm()>0,name
print('PASS: physical residual trains every tensor in both nonlinear MLP branches')
model=ContinuousSolution.load(BASE/'results_v13_continuous_pilot_1760/continuous_networks.pt',ns)
z=torch.linspace(0,1,193).reshape(-1,1).requires_grad_(True)
t=torch.full_like(z,.17,requires_grad=True)
g,h=model(z,t)
for value in [g,h]:
    gz,gt=torch.autograd.grad(value.sum(),[z,t],retain_graph=True)
    assert torch.isfinite(gz).all() and torch.isfinite(gt).all()
print('PASS: loaded checkpoint evaluates differentiable fields on 193 arbitrary coordinates')
# Independent reconstruction of every full terminal profile from saved weights.
profile=NeuralProfile(model.initial);profile.ns=ns;start=0.
for net,factor in zip(model.networks,model.factors):
    win=WindowPINN(profile,start,factor,16,2,previous=net,ns=ns,network_kind='separable')
    z=torch.linspace(0,1,193).reshape(-1,1)
    end=torch.cat(win(z,torch.full_like(z,start+factor))[:2],1).detach()
    profile.append_window(net,factor)
    assert torch.max(torch.abs(profile(z)-end))<1e-12
    global_end=torch.cat(model(z,torch.full_like(z,(start+factor)*ns['K_TIME'])),1).detach()
    assert torch.max(torch.abs(global_end-end))<1e-11
    start+=factor
print('PASS: all saved neural windows reproduce their full continuous terminal functions')
