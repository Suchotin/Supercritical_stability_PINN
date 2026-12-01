"""Check the moving-basis error equation with actual RHS, on saved states."""
from pathlib import Path
import contextlib,io,json,sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,'/Users/suchotin/pinn/Supercritical_stability_PINN/independent_integrator_v5_20261004')
from v5_system import BUNDLES,V5System,load_namespace
with contextlib.redirect_stdout(io.StringIO()):ns=load_namespace(BUNDLES['FK_K20_N1p5'],128)
torch.set_num_threads(2);s=V5System(ns)
p=HERE.parent/'verification/report_fk/data/ramp_modal_all/K20_N1p5.npz'
z=np.load(p);T=z['tau']+2;ET=z['eig_t'];YL=z['YL'];LM=z['lam']; kt=float(z['K_TIME'])
results=[]
for ta,tb in [(900.,940.),(960.,980.),(980.,998.)]:
    sel=np.flatnonzero((T>=ta)&(T<=tb)&np.isfinite(z['U_P'][:,0]))[::5]
    if len(z['junctions']):
        sel=np.array([i for i in sel if np.min(abs(T[i]-2-z['junctions']))>.06],int)
    e=[];f=[];der=[];basis=[];lamb=[]
    for i in sel:
        t=T[i];k=int(np.clip(np.searchsorted(ET,t,side='right')-1,0,len(ET)-2));b=(t-ET[k])/(ET[k+1]-ET[k])
        w=(1-b)*YL[k]+b*YL[k+1];dw=(YL[k+1]-YL[k])/(ET[k+1]-ET[k]);lm=(1-b)*LM[k]+b*LM[k+1]
        du=z['U_P'][i]-z['U_int'][i];ts=(t-2)/kt
        F=s._rhs_torch(torch.tensor(z['U_int'][i].copy(),dtype=torch.float64),torch.tensor(s.q(ts),dtype=torch.float64),float(s.power_W(ts))).detach().numpy()/kt
        ee=w.conj()@du;ff=w.conj()@z['R'][i]/kt;bb=dw.conj()@du
        dd=w.conj()@(z['D_P'][i]/kt-F)+bb
        e.append(ee);f.append(ff);der.append(dd);basis.append(bb);lamb.append(lm)
    e,f,der,basis,lamb=map(np.array,(e,f,der,basis,lamb));g=der-lamb*e
    kappa=np.vdot(e,f)/np.vdot(e,e)
    results.append(dict(from_s=ta,to_s=tb,samples=len(e),
        omitted_relative_norm=float(np.linalg.norm(g-f)/np.linalg.norm(g)),
        moving_basis_relative_norm=float(np.linalg.norm(basis)/np.linalg.norm(g)),
        complex_alignment=float(np.real(np.vdot(g,f))/(np.linalg.norm(g)*np.linalg.norm(f))),
        kappa_real=float(kappa.real),kappa_imag=float(kappa.imag),mean_sigma=float(lamb.real.mean())))
(HERE/'fresh_checks/modal_check.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
