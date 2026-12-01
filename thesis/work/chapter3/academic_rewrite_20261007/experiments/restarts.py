"""Independent numerical continuation of saved PINN states. No network retraining."""
from pathlib import Path
import sys,json,contextlib,io,time,argparse
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'verification/report_fk/data'
sys.path.insert(0,'/Users/suchotin/pinn/Supercritical_stability_PINN/independent_integrator_v5_20261004')
from v5_system import load_namespace,BUNDLES,V5System,integrate
from stability_eigs import steady_state
p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();case=a.case
start=time.time()
with contextlib.redirect_stdout(io.StringIO()): ns=load_namespace(BUNDLES['FK_'+case],128)
torch.set_num_threads(1);s=V5System(ns)
result={'case':case,'physics_id':ns['PHYSICS_ID'],'K_TIME':s.kt,'K_FLOW':s.kflow,'restarts':[],'spectra':[]}
# Full spectra at and on either side of the former oscillatory threshold.
eg=json.loads((DATA/'eigs'/f'FK_{case}.json').read_text());th=eg.get('threshold')
tcenter=th['t'] if th else 3259.
for tc in ([tcenter-5,tcenter,tcenter+5] if th else [600.,2000.,3259.]):
    us,q,pw,J,r0,r1,g=steady_state(s,ns,float(tc));lam=np.linalg.eigvals(J)/s.kt
    order=np.argsort(-lam.real);real=lam[np.abs(lam.imag)<1e-7];osc=lam[lam.imag>1e-7];lead=lam[order[0]]
    result['spectra'].append(dict(t=float(tc),power_W=pw,ntpc=q/g,sigma=float(lead.real),omega=float(abs(lead.imag)),
         leading_real_sigma=float(np.max(real.real)) if len(real) else None,
         leading_complex_sigma=float(np.max(osc.real)) if len(osc) else None,
         leading_roots=[[float(v.real),float(v.imag)] for v in lam[order[:6]]],stationary_residual=r1))
if th:
    result['sigma_slope_per_s']=(result['spectra'][2]['sigma']-result['spectra'][0]['sigma'])/10
path=DATA/'ramp_modal_all'/f'{case}.npz'
if path.exists():
    z=np.load(path);T=z['tau']+2;UP=z['U_P'];UR=z['U_int'];valid=np.isfinite(UP).all(1);end=T[valid][-1]
    starts=[end-20,end-5]
    if case=='K20_N2p5': starts=[1400.,1420.,1430.,1440.,1444.]
    for ta in starts:
        i=int(np.argmin(abs(T-ta)));ta=float(T[i]);tb=min(ta+5,end);sel=np.flatnonzero((T>=ta-1e-8)&(T<=tb+1e-8)&valid)
        tt=T[sel]-2
        histories={}
        for label,state,step in [('from_PINN',UP[i],.05),('from_reference',UR[i],.05),('from_PINN_halfstep',UP[i],.025)]:
            rr=integrate(s,state.copy(),float(tt[-1]),tau_start=ta-2,rtol=1e-10,atol=1e-12,max_step=step,eval_tau=tt)
            n=len(rr['tau']);uu=rr['u'];GG,gin,gout,_,_,_=s.flows(rr['tau']/s.kt,uu)
            histories[label]=dict(u=uu,m=gin*s.kflow,t=rr['tau']+2,status=rr['status'],tau_stop=rr['tau_stop'],seconds=rr['stats']['wall_s'])
            print(case,ta,label,rr['status'],round(rr['stats']['wall_s'],2),flush=True)
        n=min(len(x['t']) for x in histories.values());ss=sel[:n];times=T[ss]
        redpin=s.flows((times-2)/s.kt,UP[ss])[1]*s.kflow
        redref=s.flows((times-2)/s.kt,UR[ss])[1]*s.kflow
        local=redpin-histories['from_PINN']['m'][:n]
        total=redpin-redref
        inherited=histories['from_PINN']['m'][:n]-redref
        check=histories['from_reference']['m'][:n]-redref
        stepdiff=histories['from_PINN_halfstep']['m'][:n]-histories['from_PINN']['m'][:n]
        state_local=UP[ss]-histories['from_PINN']['u'][:n]
        state_total=UP[ss]-UR[ss]
        row=dict(t0=ta,t1=float(times[-1]),samples=n,local_flow_rms_kg_s=float(np.sqrt(np.mean(local**2))),
          total_flow_rms_kg_s=float(np.sqrt(np.mean(total**2))),inherited_flow_rms_kg_s=float(np.sqrt(np.mean(inherited**2))),
          control_reference_max_kg_s=float(abs(check).max()),halfstep_max_kg_s=float(abs(stepdiff).max()),
          local_h_rms=float(np.sqrt(np.mean(state_local[:,:-1]**2))),total_h_rms=float(np.sqrt(np.mean(state_total[:,:-1]**2))),
          local_I_rms=float(np.sqrt(np.mean(state_local[:,-1]**2))),total_I_rms=float(np.sqrt(np.mean(state_total[:,-1]**2))),
          decomposition_max_kg_s=float(abs(total-local-inherited).max()),statuses={k:v['status'] for k,v in histories.items()})
        name=f'{case}_{ta:.3f}'; np.savez_compressed(HERE/(name+'.npz'),t=times,pinn_reduced=redpin,reference_reduced=redref,
          restart=histories['from_PINN']['m'][:n],reference_control=histories['from_reference']['m'][:n],restart_halfstep=histories['from_PINN_halfstep']['m'][:n],
          u_pinn=UP[ss],u_reference=UR[ss],u_restart=histories['from_PINN']['u'][:n])
        row['file']=name+'.npz'; result['restarts'].append(row)
else:result['state_unavailable']=True
result['seconds']=time.time()-start
(HERE/(case+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result),flush=True)
