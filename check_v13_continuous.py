"""Architectural checks: actual continuous MLP and exact functional stitching."""
import torch
from v13_continuous_pinn import ContinuousMLP,NeuralProfile,WindowPINN
from torch import nn
torch.set_default_dtype(torch.float64)
class Initial(nn.Module):
    def forward(self,z):return torch.cat([1+0*z,.2*z],1)
profile=NeuralProfile(Initial())
net=WindowPINN(profile,0,.25,width=32,depth=3)
z=torch.rand(137,1,requires_grad=True);t=torch.rand(137,1,requires_grad=True)*.25
assert all(p.requires_grad for p in net.correction.parameters())
y=torch.cat(net(z,t)[:2],1)
assert y.shape==(137,2)
dz=torch.autograd.grad(y.sum(),z,create_graph=True)[0]
assert torch.isfinite(dz).all()
assert torch.allclose(torch.cat(net(z,torch.zeros_like(z))[:2],1),profile(z),atol=0,rtol=0)
end=torch.cat(net(z,torch.full_like(z,.25))[:2],1).detach()
profile.append_window(net.correction,.25)
assert torch.allclose(profile(z).detach(),end,atol=1e-14,rtol=0)
nextnet=WindowPINN(profile,.25,.25,width=32,depth=3)
past=profile(z).detach().clone()
opt=torch.optim.Adam(nextnet.correction.parameters(),lr=.01)
opt.zero_grad();torch.cat(nextnet(z,torch.full_like(z,.4))[:2],1).square().mean().backward();opt.step()
assert torch.equal(past,profile(z).detach())
assert torch.equal(torch.cat(nextnet(z,torch.full_like(z,.25))[:2],1).detach(),past)
print('PASS: arbitrary continuous z,t; differentiable z; every MLP layer trains; exact IC; frozen past unchanged.')
print('Trainable weights per window:',sum(p.numel() for p in net.correction.parameters()))
