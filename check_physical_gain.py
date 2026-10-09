"""Check that physical output gains retain a fully trainable differentiable NN."""
import json
from pathlib import Path
import torch
from v13_parametric_physical_gain import Physics,ConditionalNet,NeuralFamily,WindowBatch,objective

torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1301)
ph=Physics();net=ConditionalNet(width=48,rank=16)
p=torch.tensor([[.65,3.3,29000.],[2.4,18.1,103000.]],requires_grad=True)
z=torch.tensor([0.,.02,.3,.91],requires_grad=True);s=torch.tensor([.12,.49,.83],requires_grad=True)
context=ph.context(ph.initial(z,p),p);delta,ds=net.grid(z,s,ph.normalize(p),context)
exact=torch.autograd.grad(delta.sum(),s,retain_graph=True)[0]
error=float((exact-ds.sum((0,2,3))).abs().max().detach())
assert error<1e-11
spatial=torch.autograd.grad(delta.sum(),z,retain_graph=True)[0]
params=torch.autograd.grad(delta.sum(),p,retain_graph=True)[0]
assert torch.isfinite(spatial).all() and torch.isfinite(params).all()
f=NeuralFamily(ph,width=48,rank=16);b=WindowBatch(f,p.detach(),0.,.05,torch.linspace(0,1,12))
loss=objective(ph,net,b);loss.backward()
missing=[n for n,w in net.named_parameters() if w.grad is None or not torch.isfinite(w.grad).all() or float(w.grad.norm())==0]
assert not missing
f.nets=[net];f.dts=[.05/ph.c['K_TIME']];f.elapsed=.05
out=f.evaluate(z.detach(),torch.tensor([0.]),p.detach())[:,0]
base=ph.initial(z.detach(),p.detach());hstar=p.detach()[:,None,0]*(base[...,1]-1)
initial=torch.stack([base[...,0]*ph.c['G0_star']*ph.c['K_FLOW'],ph.c['h_pc']+ph.c['Cp_pc']/ph.c['beta_pc']*hstar],-1)
assert torch.equal(out,initial)
report={'exact_time_derivative_max_error':error,'all_trainable_tensors_receive_finite_nonzero_gradient':not missing,'trainable_weights':sum(w.numel() for w in net.parameters()),'hard_initial_condition_absolute_error':float((out-initial).abs().max().detach()),'parameter_derivatives_finite':bool(torch.isfinite(params).all()),'spatial_derivatives_finite':bool(torch.isfinite(spatial).all())}
Path('physical_gain_core_checks.json').write_text(json.dumps(report,indent=2));print(report)
