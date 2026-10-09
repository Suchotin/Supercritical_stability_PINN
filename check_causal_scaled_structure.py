"""Structural checks for the new continuous causal representation."""
import torch
import v13_parametric_verified as c
from v13_churkin_domain import Physics,Domain
from v13_causal_enriched import CausalScaledBulkShapeNet
from run_causal_scaled_pilot import construct,shifted_guess

def main():
    torch.set_default_dtype(torch.float64);torch.manual_seed(35);ph=Physics();d=Domain()
    old=c.ConditionalNet(width=288,depth=2,rank=16)
    with torch.no_grad():old.space[-1].weight.zero_();old.space[-1].bias.zero_()
    n=CausalScaledBulkShapeNet(old,ph.normalize(ph.z.new_tensor(d.spec['benchmarks'])),ph.z,ph.v,.05/ph.c['K_TIME'],physics=ph,width=12,rank=8)
    n.initialize_cold_ramp(.05)
    with torch.no_grad():
        for layer in [n.gspace[-1],n.gbulk[-1],n.hspace[-1],n.gskip]:layer.weight.add_(torch.randn_like(layer.weight)*1e-4)
    p=ph.z.new_tensor(d.spec['benchmarks'])[::2];pn=ph.normalize(p);z=ph.z.new_tensor([0.,.003,.107,.551,1.]);ctx=ph.context(ph.initial(z,p),p);s=ph.z.new_tensor([0.,.213,.711,1.])
    delta,der=n.grid(z,s,pn,ctx);independent=torch.func.jvp(lambda tt:n.grid(z,tt,pn,ctx)[0],(s,),(torch.ones_like(s),))[1]
    assert torch.allclose(der,independent,atol=1e-11,rtol=1e-11)
    y=ph.initial(z,p)[:,None]+float(n.dt_star)*s[None,:,None,None]**ph.z.new_tensor([1.,2.])*delta
    assert torch.equal(y[:,0],ph.initial(z,p))
    rho,chi=ph.rho_chi(-p[:,0]);gain=(1+(2/3)*pn[:,2])*(-chi/rho)/.2571
    mean=(n.flow_coefficients(ph.z,pn)*n.volumes[None,:,None]).sum(1)
    assert torch.allclose(mean,n.gbulk(pn)*gain[:,None],atol=1e-12)
    arbitrary=n.flow_coefficients(z,pn);individual=torch.cat([n.flow_coefficients(zz[None],pn) for zz in z],1)
    assert torch.allclose(arbitrary,individual,atol=1e-12)
    shifted=shifted_guess(n,.08/ph.c['K_TIME'],first=True)
    left,left_d=n.grid(z,s[-1:],pn,ctx);right,_=shifted.grid(z,s[:1],pn,ctx)
    assert torch.allclose(right,ph.z.new_tensor([1.,2.])[None,None,None,:]*left+left_d,atol=1e-11,rtol=1e-11)
    restored=construct(ph,n.architecture());restored.load_state_dict(n.state_dict())
    assert all(torch.equal(a,b) for a,b in zip(n.grid(z,s,pn,ctx),restored.grid(z,s,pn,ctx)))
    print('PASS: cold state, analytic derivative, flow integral, coordinate independence, derivative warm start, serialization')
if __name__=='__main__':main()
