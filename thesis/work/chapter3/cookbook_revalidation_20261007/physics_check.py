"""Isolated CPU checks. Writes only into this audit directory, never trains a PINN."""
from pathlib import Path
import argparse, contextlib, io, json, sys, time
import numpy as np
import torch
import scipy.linalg

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3] / 'Supercritical_stability_PINN'
if not PROJECT.exists():
    PROJECT = Path('/Users/suchotin/pinn/Supercritical_stability_PINN')
sys.path.insert(0, str(PROJECT / 'independent_integrator_v5_20261004'))
from v5_system import BUNDLES, V5System, load_namespace, training_residuals, integrate
from stability_eigs import steady_state

p = argparse.ArgumentParser()
p.add_argument('case')
p.add_argument('--fixed', action='store_true')
a = p.parse_args()
torch.set_num_threads(2)
start = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    ns = load_namespace(BUNDLES['FK_' + a.case], 128)
torch.set_num_threads(2)
s = V5System(ns)
rng = np.random.default_rng(20261007)
u0, g = s.cold_state()
maxdiff = np.zeros(3)
for _ in range(12):
    ts = rng.uniform(20, 600)/s.kt
    G = g*(1+rng.uniform(-.2,.2,s.n)); gin=np.array([g*(1+rng.uniform(-.2,.2))])
    h=np.sort(s.h_in+rng.uniform(0,1.5,s.n)); gd=rng.normal(0,.1,s.n); hd=rng.normal(0,.1,s.n)
    rm,re,rp,_=training_residuals(ns,ts,G,h,gin,gd,hd,np.array([0.]))
    T=lambda x: torch.as_tensor(x,dtype=torch.float64).reshape(1,-1)
    vm,ve,vp=s.residual(T(G),T(h),torch.as_tensor(gin),T(gd),T(hd),np.array([ts]))
    for j,(x,y) in enumerate([(rm,vm),(re,ve),(rp,vp)]):
        maxdiff[j]=max(maxdiff[j],float((x.reshape(-1)-y.reshape(-1)).abs().max())/max(1.,float(y.abs().max())))
eg=json.load(open(HERE.parent/'verification/report_fk/data/eigs'/f'FK_{a.case}.json'))
regime=(eg.get('threshold') or {}).get('t',600.)
us,q,pw,J,r0,r1,_=steady_state(s,ns,regime)
la,vl,vr=scipy.linalg.eig(J,left=True,right=True)
k=np.argmax(np.where(la.imag>1e-6,la.real,-np.inf)); lam=la[k]/s.kt
w=vl[:,k]/np.conj(vl[:,k].conj()@vr[:,k])
direction=rng.normal(size=s.n+1);direction/=np.linalg.norm(direction)
qt=torch.tensor(q,dtype=torch.float64)
rhs=lambda x:s._rhs_torch(torch.tensor(x,dtype=torch.float64),qt,pw).detach().numpy()
fd={}
for eps in [1e-4,1e-5,1e-6]:
    estimate=(rhs(us+eps*direction)-rhs(us-eps*direction))/(2*eps)
    fd[str(eps)]=float(np.linalg.norm(estimate-J@direction)/np.linalg.norm(J@direction))
result=dict(case=a.case,random_states=12,parity_max=maxdiff.tolist(),physics_id=ns['PHYSICS_ID'],
    friction=ns['case_fv'].friction_model,cold_mdot=g*s.kflow,
    checked_t=regime,stationary_residual=r1,sigma=float(lam.real),period=float(2*np.pi/lam.imag),
    jacobian_directional_relative_error=fd,normalization_error=float(abs(w.conj()@vr[:,k]-1)))
if a.fixed:
    us,q,pw,J,r0,r1,_=steady_state(s,ns,960.)
    la,vl,vr=scipy.linalg.eig(J,left=True,right=True);k=np.argmax(np.where(la.imag>1e-6,la.real,-np.inf))
    lam=la[k]/s.kt; w=vl[:,k]/np.conj(vl[:,k].conj()@vr[:,k])
    result['fixed_eigenvalue']={'sigma':float(lam.real),'period':float(2*np.pi/lam.imag),'power_W':pw}
    result['fixed']=[]
    for amp,step in [(0.,.05),(5e-5,.05),(5e-5,.025)]:
        force=ns['PulseForcing'](pw,amp,1.)
        ns['physics'].forcing=force
        s.power_W=lambda t:force.power_torch(torch.as_tensor(np.asarray(t)*s.kt,dtype=torch.float64)).numpy()
        s.power_breakpoints_tau=lambda rel=1e-6:[0.,1.,30.]
        res=integrate(s,us.copy(),30.,method='Radau',rtol=1e-11,atol=1e-13,max_step=step,eval_tau=np.arange(0.,30.0001,.01))
        t,U=res['tau'],res['u']; modal=(U-us)@w.conj()
        G,gin,gout,h,_,I=s.flows(t/s.kt,U)
        tag=f'fixed_amp{amp:g}_step{step:g}'
        np.savez_compressed(HERE/'fresh_checks'/f'{tag}.npz',t=t,u=U,u_s=us,w=w,a=modal,mdot_in=gin*s.kflow,mdot_out=gout*s.kflow)
        kk=(t>=2)&(t<=12)
        result['fixed'].append(dict(file=tag+'.npz',amp=amp,step=step,status=res['status'],
            fitted_sigma_2_12=float(np.polyfit(t[kk],np.log(np.maximum(abs(modal[kk]),1e-30)),1)[0]),
            max_modal_amplitude=float(abs(modal).max()),seconds=res['stats']['wall_s']))
        print(json.dumps(result['fixed'][-1]),flush=True)
result['seconds']=time.time()-start
(HERE/'fresh_checks'/f'{a.case}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False),flush=True)
