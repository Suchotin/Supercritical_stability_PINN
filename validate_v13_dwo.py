from run_v13_sequential import load_v13,BASE
from v13_sequential import *
import json
s=V13System(load_v13());out=BASE/'results_v13_sequential';reports=[]
for regime in [1500,1760]:
    data=np.load(out/f'n128_t{regime}_dt0.5.npz');initial=data['y'][0];steady,q=s.steady(regime)
    reference=independent_reference(s,initial,data['t'],q,rtol=2e-11,atol=1e-13)
    err=np.max(np.abs(reference-data['y']))
    print('Radau vs neural',regime,err,flush=True)
    np.savez_compressed(out/f'reference_{regime}.npz',t=data['t'],y=reference)
    assert err<2e-7
    reports.append(dict(regime=regime,max_state_error=float(err)))
# A generic smooth spatial disturbance: no eigenvector used for initial data.
steady,q=s.steady(1760);initial=steady.copy();initial[s.n:2*s.n]+=1e-5*np.sin(np.pi*(np.arange(s.n)+.5)/s.n)
initial=s.consistent(initial,q)
run=march(s,initial,60,q,dt=.5)
lam,v,proj=s.mode(steady,q);metrics=modal_metrics(run,steady,proj,fit_start=10,fit_end=50)
print('generic initial disturbance',metrics,flush=True)
np.savez_compressed(out/'generic_1760.npz',**run,steady=steady,kflow=s.kg)
assert metrics['sigma']>0 and abs(metrics['sigma']-lam.real)<1e-3
reports.append(dict(generic_perturbation=metrics))
(out/'independent_validation.json').write_text(json.dumps(reports,indent=2))
