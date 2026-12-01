from pathlib import Path
import numpy as np,torch,json,sys,contextlib,io
H=Path(__file__).resolve().parent;D=H.parents[1]/'verification/report_fk/data';case=sys.argv[1]
sys.path.insert(0,'/Users/suchotin/pinn/Supercritical_stability_PINN/independent_integrator_v5_20261004')
from v5_system import BUNDLES,V5System,load_namespace
with contextlib.redirect_stdout(io.StringIO()):ns=load_namespace(BUNDLES['FK_'+case],128)
torch.set_num_threads(1);s=V5System(ns);p=D/'ramp_modal_all'/f'{case}.npz'
if not p.exists():
 (H/(case+'_balance.json')).write_text(json.dumps({'case':case,'status':'PINN fields unavailable'}));sys.exit(0)
z=np.load(p);ok=np.isfinite(z['U_P']).all(1);T=z['tau'][ok]+2;U=z['U_P'][ok]
sub='results_v2_fresh' if case in ['K20_N2p0','K20_N2p5'] else 'results_v2'
tr=np.load(D/'pinn_ramp'/case/sub/'trace.npz')['trace'];order=np.argsort(tr[:,0]);tr=tr[order];_,idx=np.unique(tr[:,0],return_index=True);tr=tr[idx]
m_in=np.interp(T,tr[:,0]+2,tr[:,1]);m_out=np.interp(T,tr[:,0]+2,tr[:,2]);G_in=m_in/s.kflow;G_out=m_out/s.kflow
rho,chi=s.rho_chi(torch.as_tensor(U[:,:-1],dtype=torch.float64));rho=rho.numpy();V=s.v.numpy().reshape(-1)
M=rho@V;E=(rho*U[:,:-1])@V;q=s.q_many((T-2)/s.kt)
hpc_offset=2152539.*float(ns['case_fv'].beta_pc)/float(ns['case_fv'].Cp_pc)
redG=s.flows((T-2)/s.kt,U)[1]
rows=[]
for a in np.arange(T[0],T[-1]-1e-7,5.):
 ids=np.flatnonzero((T>=a-1e-7)&(T<=a+5+1e-7));t=(T[ids]-2)/s.kt
 for stride in [1,2]:
  ii=ids[::stride]
  if ii[-1]!=ids[-1]:ii=np.r_[ii,ids[-1]]
  tt=(T[ii]-2)/s.kt
  bm=M[ii[-1]]-M[ii[0]]+np.trapezoid(G_out[ii]-G_in[ii],tt)
  be=E[ii[-1]]-E[ii[0]]+np.trapezoid(G_out[ii]*U[ii,-2]-G_in[ii]*s.h_in-q[ii],tt)
  normm=np.trapezoid((abs(G_out[ii])+abs(G_in[ii]))/2,tt);norme=np.trapezoid(abs(q[ii]),tt)
  rows.append(dict(t0=float(T[ii[0]]),t1=float(T[ii[-1]]),stride=stride,mass_signed_pct=float(100*bm/normm),energy_shifted_signed_pct=float(100*be/norme),energy_signed_pct=float(100*(be+hpc_offset*bm)/norme)))
rr=[r for r in rows if r['stride']==1];coarse=[r for r in rows if r['stride']==2]
result=dict(case=case,hpc_offset=hpc_offset,interval=[float(T[0]),float(T[-1])],windows=len(rr),covered_interval=[rr[0]['t0'],rr[-1]['t1']],mass_max_abs_pct=max(abs(r['mass_signed_pct']) for r in rr),energy_max_abs_pct=max(abs(r['energy_signed_pct']) for r in rr),
 mass_quadrature_change_max_pct=max(abs(a['mass_signed_pct']-b['mass_signed_pct']) for a,b in zip(rr,coarse)),energy_quadrature_change_max_pct=max(abs(a['energy_signed_pct']-b['energy_signed_pct']) for a,b in zip(rr,coarse)),
 projection_flow_rms_kg_s=float(np.sqrt(np.mean((redG*s.kflow-m_in)**2))),projection_flow_max_kg_s=float(abs(redG*s.kflow-m_in).max()),rows=rows,
 limitations='Uses archived state samples dt .05s and linearly interpolated original inlet/outlet trace; trapezoid sensitivity is checked, but not a certified balance bound.')
(H/(case+'_balance.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2));print(case,result['mass_max_abs_pct'],result['energy_max_abs_pct'],result['projection_flow_max_kg_s'],flush=True)
