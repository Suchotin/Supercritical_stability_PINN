"""Numerical equivalence checks, neural derivatives and independent short training."""
import json, os, time
import numpy as np
import torch
from pathlib import Path
from v13_parametric_neural import *

def checks(device='cpu'):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ph = Physics(device=device)
    rows, _ = read_benchmarks()
    from v13_physics_base import load_v13
    ns = load_v13()
    # Source loader selects CUDA0 if present; checks can copy small outputs.
    h = torch.linspace(-3, 8, 711, device=device, requires_grad=True)
    r, ch = ph.rho_chi(h)
    r0, ch0 = ns['rho_chi'](h)
    errors = dict(eos=float((r-r0).abs().max().detach()), chi=float((ch-ch0).abs().max().detach()))
    errors['eos_derivative'] = float((torch.autograd.grad(r.sum(), h)[0]-ch).abs().max().detach())
    g = 1.4+.3*torch.sin(h)
    errors['friction'] = float((ph.friction(g, h)-ns['Lambda_dyn'](g, h)).abs().max().detach())
    for name in ['A_L', 'A_R', 'A_C']:
        x = torch.randn(3, 5, len(ph.z), device=device)
        errors[name] = float((ph.op(x, name)-x@ns[name].to(x).T).abs().max())
    p = ph.z.new_tensor([[2.,20.,64008.]])
    net = ConditionalNet().to(ph.z)
    fam = NeuralFamily(ph)
    batch = WindowBatch(fam,p,0,.5,ph.z.new_tensor([0.,.137,.51,1.]))
    val, dv = net.grid(ph.zg, batch.s, batch.pn, batch.context)
    # JVP independently through a flattened evaluation (every weight trainable).
    def slow(ss):
        a = net.features(ph.zg, batch.pn, batch.context)
        x = torch.cat([(2*ss-1)[None,:,None],batch.pn[:,None,:].expand(-1,len(ss),-1)],-1)
        return torch.einsum('bzcr,btr->btzc',a,net.time(x))/net.rank**.5
    _, independent = torch.func.jvp(slow,(batch.s,),(torch.ones_like(batch.s),))
    errors['time_derivative'] = float((dv-independent).abs().max().detach())
    class Adapter(torch.nn.Module):
        def forward(self,z,t):
            b = ph.initial(z[:,0], p)[0]
            ctx = ph.context(b[None],p)[0]
            zz=2*torch.log1p(64*z)/np.log(65)-1
            a=net.features(z[:,0],batch.pn,ctx[None])[0]
            s=t[:,0]/batch.ds
            btime=net.time(torch.cat([(2*s-1)[:,None],batch.pn.expand(len(z),-1)],-1))
            y=b+batch.ds*s[:,None]**batch.exponent*(a*btime[:,None]).sum(-1)/net.rank**.5
            return y[:,:1], y[:,1:],0*t
    # Exact dimensional normalization and source forcing at these times.
    rr = batch.parts(ph, net)
    source_q = ns['physics'].NQ_prime((batch.ds*batch.s)[:,None])[:,0]
    ramp_table_roundoff = float((source_q-batch.q[0]).abs().max())
    class AnalyticRamp:
        def power_torch(self, tau):
            return ph.power(tau.reshape(-1),p).reshape_as(tau)
    ns['physics'].forcing=AnalyticRamp()
    old = ns['lsfvp_residuals'](Adapter(),(batch.ds*batch.s)[:,None])
    for i,k in enumerate(['mass','energy','momentum']):
        errors[k]=float((rr[i][0]-old[i]).abs().max().detach())
    class ReverseFlow(torch.nn.Module):
        def forward(self,z,t):
            gg=.2+torch.sin(12*z)+.03*t
            hh=-2+.1*z*t
            return gg/ph.c['G0_star'], (hh+2)/2,0*t
    zz=ph.zg[None,None,:]
    tt=ph.z.new_tensor([.13,.73])[None,:,None]
    gg=.2+torch.sin(12*zz)+.03*tt
    hh=-2+.1*zz*tt
    yy=torch.stack([gg/ph.c['G0_star'],(hh+2)/2],-1)
    ydt=torch.stack([torch.ones_like(gg)*.03/ph.c['G0_star'],.05*zz.expand_as(gg)],-1)
    qq=ph.power(tt.reshape(-1)*ph.c['K_TIME'],p)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
    rrev=ph.residual(yy,ydt,p,qq,ph.z.new_tensor([ph.c['dpi_star']]),ph.rho_chi(-p[:,0])[0])
    oldrev=ns['lsfvp_residuals'](ReverseFlow(),tt.reshape(-1,1))
    for i,k in enumerate(['reverse_mass','reverse_energy','reverse_momentum']):
        errors[k]=float((rrev[i][0]-oldrev[i]).abs().max().detach())
    assert max(errors.values()) < 1e-8, errors
    loss = objective(ph,net,batch)
    loss.backward()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
    # Full continuity in arbitrary z, parameters; no CV interpolation.
    pu = parameters(ph,rows,7,91,False).requires_grad_()
    z = torch.linspace(0,1,37,device=device,requires_grad=True)
    fam.nets=[net];fam.dts=[batch.ds];fam.elapsed=.5
    at0=fam.evaluate(z,z.new_tensor([0.]),pu)
    expected=ph.initial(z,pu)
    errors['hard_IC']=float((at0[:,0,:,0]-expected[...,0]*ph.c['G0_star']*ph.c['K_FLOW']).abs().max().detach())
    end=fam.profile(z,pu)
    actual=fam.evaluate(z,z.new_tensor([.5]),pu)
    errors['terminal']=float((actual[:,0,:,0]-end[...,0]*ph.c['G0_star']*ph.c['K_FLOW']).abs().max().detach())
    gu,gz=torch.autograd.grad(actual.sum(),(pu,z))
    assert torch.isfinite(gu).all() and torch.isfinite(gz).all()
    cases=ph.z.new_tensor([[r['nspc'],r['kout'],r['q10']] for r in rows])
    gg,dp,rho=ph.cold(cases)
    for i,row in enumerate(rows):
        row['model_cold_mdot']=float(gg[i])*ph.c['K_FLOW']
        row['model_cold_error_percent']=100*(row['model_cold_mdot']/row['cold_mdot']-1)
        row['model_dp_kPa']=float(dp[i])*ph.c['rho_pc']*ph.c['w0']**2/1000
    out=dict(errors=errors, original_table_start_roundoff_NQ=ramp_table_roundoff, cases=rows, trained_weights=sum(v.numel() for v in net.parameters()))
    Path('parametric_core_checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
    return ph,rows

if __name__=='__main__':
    checks('cuda' if torch.cuda.is_available() else 'cpu')
