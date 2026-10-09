"""Independent validation only; reference values are never passed to training."""
import json,argparse
from pathlib import Path
import numpy as np
import torch
from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import ContinuousSolution
from v13_sequential import V13System,independent_reference
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser();parser.add_argument('--tag',default='pilot');parser.add_argument('--regime',type=float,default=1760);args=parser.parse_args()
ns=load_v13();out=BASE/f'results_v13_continuous_{args.tag}_{int(args.regime)}'
model=ContinuousSolution.load(out/'continuous_networks.pt',ns)
end=sum(model.factors)*ns['K_TIME'];times=np.linspace(0,end,301)
system=V13System(ns);initial,q0=system.steady(args.regime)
q=lambda t:q0*(1+.005*np.sin(np.pi*t)**2) if 0<t<1 else q0
reference=independent_reference(system,initial,times,q,rtol=1e-10,atol=1e-12)
with torch.no_grad():
    t=torch.as_tensor(times).reshape(-1,1)
    gi,_=model(torch.zeros_like(t),t)
    zout=torch.full_like(t,float(ns['zp_t'][-1]));go,_=model(zout,t)
    gin=gi[:,0].numpy()*ns['case_fv'].G0_star*ns['K_FLOW']
    gout=go[:,0].numpy()*ns['case_fv'].G0_star*ns['K_FLOW']
refin=reference[:,-1]*ns['K_FLOW'];refout=reference[:,127]*ns['K_FLOW']
flow0=initial[-1]*ns['K_FLOW']
error=float(np.max(np.abs(gin-refin)))
signal=float(np.max(np.abs(refin-flow0)))
report=dict(accepted_seconds=end,max_inlet_error_kgs=error,reference_response_kgs=signal,
            error_over_response=error/max(signal,1e-15))
# Reconstruct complete CV samples from the continuous functions for post-hoc
# modal analysis. These samples are validation outputs, never trainable states.
rows=[]
with torch.no_grad():
    for k in range(0,len(times),16):
        tt=torch.tensor(times[k:k+16]).reshape(-1,1)
        z=ns['zp_t'].repeat(len(tt),1);t=tt.repeat_interleave(system.n,0)
        gg,hh=model(z,t)
        ii,_=model(torch.zeros_like(tt),tt)
        rows.append(np.c_[gg.reshape(len(tt),system.n).numpy()*ns['case_fv'].G0_star,
                          ns['h_in']+hh.reshape(len(tt),system.n).numpy()*ns['case_fv'].nspc,
                          ii[:,0].numpy()*ns['case_fv'].G0_star])
y_nn=np.concatenate(rows)
lam,vec,projection=system.mode(initial,q0)
a_nn=(y_nn-initial)@projection;a_ref=(reference-initial)@projection
fit_start=2.;fit_end=min(end,7.) if args.regime==1500 else end
mask=(times>=fit_start)&(times<=fit_end)
if mask.sum()>=10:
    def metrics(a):
        sigma=np.polyfit(times[mask],np.log(np.maximum(np.abs(a[mask]),1e-30)),1)[0]
        omega=np.polyfit(times[mask],np.unwrap(np.angle(a))[mask],1)[0]
        return dict(sigma=float(sigma),period=float(2*np.pi/abs(omega)))
    report.update(neural_mode=metrics(a_nn),reference_mode=metrics(a_ref),
                  linear_sigma=float(lam.real),linear_period=float(2*np.pi/lam.imag),
                  modal_fit_seconds=[fit_start,float(fit_end)],
                  modal_relative_error=float(np.max(np.abs(a_nn[mask]-a_ref[mask]))/np.max(np.abs(a_ref[mask]))))
np.savez_compressed(out/'modal_validation.npz',time=times,amplitude_nn=a_nn,amplitude_ref=a_ref,y_nn=y_nn,reference=reference)
print(report,flush=True)
(out/'independent_validation.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(out/'validation.npz',time=times,gin=gin,gout=gout,reference=reference,initial=initial)
fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for a,y,r,title in zip(ax,[gin,gout],[refin,refout],['Вход','Выход']):
    a.plot(times,(y-flow0)*1e6,label='Непрерывная PINN')
    a.plot(times,(r-flow0)*1e6,'--',label='Независимая проверка')
    a.set(title=title,xlabel='Время, с',ylabel='Отклонение расхода, мг/с');a.grid(alpha=.2);a.legend()
fig.suptitle(f'Непрерывная PINN v13 — режим {args.regime:g}, свободный отклик')
fig.savefig(out/'continuous_validation.png',dpi=160)
