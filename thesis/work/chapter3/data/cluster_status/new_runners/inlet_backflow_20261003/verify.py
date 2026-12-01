"""Physical, gradient, forward-equivalence and inherited-prefix checks."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import torch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj


def main():
    p = argparse.ArgumentParser();p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--device', default='cpu');a=p.parse_args()
    bundle=a.bundle.resolve();sys.path.insert(0,str(bundle))
    import run_cold as core
    import full_momentum as new
    old=module(bundle/'parent_checkpoint/parent_full_momentum.py','parent_momentum')
    ns=core.load_physics(a.device);c=ns['case_fv'];torch.manual_seed(20261003)
    tensor=lambda x:torch.tensor(x,device=ns['device'],dtype=ns['dtype'])
    results={};started=time.time()
    g=torch.rand((5,ns['N_P']),device=ns['device'],dtype=ns['dtype'])+0.1
    rho=torch.rand_like(g)+0.2;lam=torch.rand_like(g)*10
    gin=tensor([.00001,.2,1.,2.,3.]);gout=g[:,-1];v=ns['Vi_t'].T
    args=(g,rho,lam,v,gin,gout,ns['rho_in'],c.Fr,c.kin,c.kout)
    before=old.pressure_terms(*args);after=new.pressure_terms(*args)
    differences={k:float((after[k]-before[k]).abs().max()) for k in before}
    assert max(differences.values()) < 1e-12
    results['forward_pressure_max_difference']=max(differences.values())
    # Direct integrated Bernoulli balance for a reverse left boundary.
    g2=tensor([[1.,3.]]);r2=tensor([[2.,1.]])
    terms=new.pressure_terms(g2,r2,g2*0,tensor([[.5,.5]]),tensor([-2.]),tensor([3.]),5.,1e30,20.,20.)
    expected=dict(convection=7.,local_in=-20.,local_out=90.,reversible_in=1.,reversible_out=-4.5,total=73.5)
    for k,value in expected.items():
        assert abs(float(terms[k])-value)<1e-12,(k,terms[k],value)
    results['reverse_pressure_balance']=True
    # Signed friction and irreversible boundary terms oppose the local flow.
    assert float(terms['local_in']*tensor([-2.])) >= 0
    # No infinite derivatives at zero; finite Hessian on both sides and at zero.
    for value in [-1e-3,-1e-8,0.,1e-8,1e-3]:
        q=tensor([value]).requires_grad_()
        total=new.pressure_terms(g2,r2,g2*0,tensor([[.5,.5]]),q,tensor([3.]),5.,1e30,20.,20.)['total']
        d1,=torch.autograd.grad(total.sum(),q,create_graph=True)
        d2,=torch.autograd.grad(d1.sum(),q)
        assert bool(torch.isfinite(d1).all() and torch.isfinite(d2).all())
    results['zero_crossing_derivatives_finite']=True
    # Inlet enthalpy comes from the correct donor; the FV fluxes telescope.
    h=torch.linspace(-1.,1.,ns['N_P'],device=ns['device'],dtype=ns['dtype'])[None,:].repeat(2,1)
    gg=torch.ones_like(h);gi=tensor([[-.4],[.4]])
    gf,gh=new.transport_face_fluxes(gg,h,gi,ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],True)
    assert abs(float(gh[0,0]-gi[0,0]*h[0,0]))<1e-14
    assert abs(float(gh[1,0]-gi[1,0]*ns['h_in']))<1e-14
    for flux in [gf,gh]:
        divergence=(flux[:,1:]-flux[:,:-1])/v
        torch.testing.assert_close((divergence*v).sum(1),flux[:,-1]-flux[:,0],rtol=0,atol=1e-12)
    # Strict compatibility for arbitrary positive profiles, including those
    # where the legacy central sign reconstruction overshoots.
    for gg_forward in [gg,torch.rand_like(gg)*4+1e-6]:
        old_flux=old.transport_face_fluxes(gg_forward,h,gi.abs(),ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],True)
        new_flux=new.transport_face_fluxes(gg_forward,h,gi.abs(),ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],True)
        for aa,bb in zip(old_flux,new_flux):torch.testing.assert_close(aa,bb,rtol=0,atol=0)
    aux=dict(G=gg,Gin=gi[:,0],Gout=gf[:,-1],rho=torch.ones_like(gg))
    audit=new.boundary_audit(ns,aux)
    assert audit['boundary_flow_supported'] and audit['inlet_backflow']
    unsupported=new.boundary_audit(ns,dict(aux,Gout=tensor([-1.,1.])))
    assert not unsupported['boundary_flow_supported']
    mixed=gg.clone();mixed[:,0]=-.1
    ambiguous=new.boundary_audit(ns,dict(aux,G=mixed))
    assert ambiguous['boundary_flow_supported'] and ambiguous['internal_signed_split_faces']>0
    mg,mh=new.transport_face_fluxes(mixed,h,gi,ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],True)
    # Diverging velocities at the first internal face imply zero advective flux.
    assert float(mg[:,1].abs().max())==0 and float(mh[:,1].abs().max())==0
    for flux in [mg,mh]:
        torch.testing.assert_close(((flux[:,1:]-flux[:,:-1])/v*v).sum(1),flux[:,-1]-flux[:,0],rtol=0,atol=1e-12)
    # A zero crossing in the left donor does not create a finite jump.
    crossings=[]
    for eps in [-1e-8,0.,1e-8]:
        crossing=gg.clone();crossing[:,0]=eps
        fg,fh=new.transport_face_fluxes(crossing,h,gi,ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],True)
        crossings.append(torch.stack([fg[:,1],fh[:,1]]))
    assert float((crossings[-1]-crossings[0]).abs().max())<2e-8
    opposing=[]
    for eps in [-1e-8,0.,1e-8]:
        crossing=gg.clone();crossing[:,0]=1.;crossing[:,1]=-1.+eps
        fg,fh=new.transport_face_fluxes(crossing,h,gi,ns['h_in'],ns['A_C'],ns['A_L'],ns['A_R'],True)
        opposing.append(torch.stack([fg[:,1],fh[:,1]]))
    assert float((opposing[-1]-opposing[0]).abs().max())<3e-8
    results['donor_fluxes_conservation_and_scope_guards']=True
    # Continuous neural reverse-inlet field, with a forward outlet. Both
    # optimization residual paths and their parameter gradients must agree.
    class InletReverseProfile(torch.nn.Module):
        def forward(self,z):
            # Negative first CV as well as inlet: exercise the signed internal
            # donor branch, not only the boundary-density branch.
            return torch.cat([(-.01+z)/c.G0_star,torch.zeros_like(z)],1)
    model=ns['WindowPINN'](InletReverseProfile(),0.,.001/ns['K_TIME'],16,2,None,ns,'separable').to(device=ns['device'],dtype=ns['dtype'])
    problem=ns['NeuralResidualVector'](ns,model,nt=8)
    flat=problem.initial.clone().requires_grad_()
    vect=problem(flat)
    tt=model.t0+model.dt*problem.s
    rm,re,rp,_=ns['lsfvp_residuals'](model,tt)
    nt,n=rm.shape
    expected_vec=torch.cat([(2/(nt*n))**.5*rm.reshape(-1),(.5/(nt*n))**.5*re.reshape(-1),(20/nt)**.5*rp])
    error=float((vect-expected_vec).abs().max())
    assert error<1e-10,error
    gv,=torch.autograd.grad(vect.square().sum(),flat,create_graph=True)
    gd=torch.cat([x.reshape(-1) for x in torch.autograd.grad(expected_vec.square().sum(),model.correction.parameters())])
    grad_error=float((gv.detach()-gd).abs().max())
    assert grad_error<1e-9,grad_error
    hvp,=torch.autograd.grad((gv*torch.ones_like(gv)).sum(),flat)
    assert bool(torch.isfinite(hvp).all())
    aa=core.audit_window(ns,model,seed=1)
    assert not aa['forward_flow'] and aa['boundary_flow_supported']
    assert aa['internal_signed_split_faces']>0
    results.update(reverse_neural_residual_difference=error,reverse_neural_gradient_difference=grad_error,nncg_hvp_finite=True)
    # Recover the exact old neural prefix; only the future operator changes.
    transition=json.loads((bundle/'boundary_transition.json').read_text())
    seed=bundle/'parent_checkpoint/continuous_networks.pt'
    assert hashlib.sha256(seed.read_bytes()).hexdigest()==transition['parent_checkpoint_sha256']
    ck=torch.load(seed,map_location='cpu',weights_only=True)
    assert ck['physics_id']==transition['parent_physics_id'] and ck['source_signature']==transition['parent_source_signature']
    accepted=[d for d in ck['diagnostics'] if d.get('accepted')]
    assert len(accepted)==len(ck['windows'])==transition['inherited_windows']
    assert all(d['fresh_audit']['forward_flow'] and d['fresh_audit']['inside_tabulated_EOS'] for d in accepted)
    initial=ns['SteadyProfile'](ck['initial_g'],ck['initial_q'],ns);initial.shift=ck['initial_shift']
    profile=ns['NeuralProfile'](initial).to(device=ns['device'],dtype=ns['dtype']);profile.ns=ns
    for weights,factor in zip(ck['windows'][:-1],ck['factors'][:-1]):
        net=ns['SeparableMLP'](16,2).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(weights)
        profile.append_window(net,factor)
    last=ns['SeparableMLP'](16,2).to(device=ns['device'],dtype=ns['dtype']);last.load_state_dict(ck['windows'][-1])
    t0=sum(ck['factors'][:-1]);dt=ck['factors'][-1]
    last_model=ns['WindowPINN'](profile,t0,dt,16,2,last,ns,'separable').to(device=ns['device'],dtype=ns['dtype'])
    times=t0+dt*torch.linspace(0,1,33,device=ns['device'],dtype=ns['dtype'])[:,None]
    ns['pressure_terms']=old.pressure_terms;ns['transport_face_fluxes']=old.transport_face_fluxes
    previous=ns['lsfvp_residuals'](last_model,times)
    ns['pressure_terms']=new.pressure_terms;ns['transport_face_fluxes']=new.transport_face_fluxes
    current=ns['lsfvp_residuals'](last_model,times)
    prefix_error=max(float((a-b).abs().max()) for a,b in zip(previous[:3],current[:3]))
    assert prefix_error<1e-12,prefix_error
    prefix_audit=core.audit_window(ns,last_model,seed=771)
    assert prefix_audit['forward_flow'] and prefix_audit['boundary_flow_supported']
    z=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype'])[:,None]
    with torch.no_grad():end=torch.cat(last_model(z,torch.full_like(z,t0+dt))[:2],1)
    profile.append_window(last,dt)
    with torch.no_grad():continuity=float((profile(z)-end).abs().max())
    assert continuity<1e-12
    failed=torch.load(bundle/'parent_checkpoint/failed_window.pt',map_location='cpu',weights_only=True)
    candidate=ns['WindowPINN'](profile,sum(ck['factors']),failed['dt']/ns['K_TIME'],16,2,None,ns,'separable').to(device=ns['device'],dtype=ns['dtype'])
    candidate.correction.load_state_dict(failed['correction'])
    candidate_audit=core.audit_window(ns,candidate,seed=991)
    results.update(inherited_windows=len(ck['windows']),inherited_history_forward=True,
                   last_inherited_window_residual_difference=prefix_error,causal_continuity_max=continuity,
                   parent_failed_candidate_audit_under_new_model=candidate_audit)
    report=dict(passed=True,device=str(ns['device']),physics_id=new.PHYSICS_ID,
                source_signature=core.physics_signature(),eos_sha256=ns['eos25_ext'].fingerprint,
                seconds=time.time()-started,checks=results)
    core.atomic_json(bundle/'verification.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
