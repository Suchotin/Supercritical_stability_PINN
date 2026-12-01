from pathlib import Path
import json, hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path('/Users/suchotin/pinn/thesis/work/chapter3/verification/report_fk/data')
OUT=Path('/Users/suchotin/pinn/thesis/work/chapter3/academic_rewrite_20261007/spectral_literature_audit.json')
EPS=1e-6

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ranges(t,mask):
    idx=np.flatnonzero(mask)
    groups=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(idx) else []
    return [[float(t[g[0]]),float(t[g[-1]]),int(len(g))] for g in groups]

def pair(z): return [float(z.real),float(z.imag)]
result={'date':'2026-10-07','type':'new analysis of previously saved spectral data, no new eigensolves',
        'units':{'times':'s on TEMPA-SC clock, t=tau+2','sigma':'1/s','omega':'rad/s','period':'s'},
        'definition':'Leading eigenvalue is max real part over all eigenvalues (not only oscillatory eigenvalues). Saved SPEC contains eight with largest real parts from all 129 eigenvalues.',
        'real_classification_imag_tolerance':EPS,
        'limitations':['Finite sampled times only; no proof between samples.',
                       'Frozen equilibria at instantaneous ramp power; not eigenvalues along the actual nonstationary solution.',
                       'No first Lyapunov coefficient or periodic-orbit continuation; Hopf criticality and existence/stability of limit cycles are not established.',
                       'Sparse old scan begins at 200 s; early cold start is outside this spectral audit.'],
        'scan':{},'late_top8':{}}
for p in sorted((ROOT/'eigs').glob('FK_*.json')):
    if '_n' in p.stem: continue
    z=json.loads(p.read_text()); s=z['scan']; t=np.array([r['t'] for r in s]); sr=np.array([r['max_real_any'] for r in s]); om=np.abs([r['max_real_any_imag'] for r in s]); selected=np.array([r['sigma'] for r in s]); real=om<=EPS
    result['scan'][p.stem.replace('FK_','')]={'file':str(p),'sha256':digest(p),'n_cv':z['n_cv'],'points':len(s),'range_t_s':[float(t[0]),float(t[-1])],
       'real_leading_count':int(real.sum()),'real_leading_intervals':ranges(t,real),'unstable_real_leading_intervals':ranges(t,real&(sr>0)),
       'max_discrepancy_all_vs_selected_sigma':float(np.max(np.abs(sr-selected))),
       'sigma_range':[float(sr.min()),float(sr.max())],'leading_abs_omega_range':[float(om.min()),float(om.max())],
       'old_threshold':z.get('threshold'), 'all_sample_records':[{'t':float(t[i]),'sigma_max':float(sr[i]),'omega_abs':float(om[i]),'real_leading':bool(real[i])} for i in range(len(t))]}
for p in sorted((ROOT/'ramp_modal_all').glob('*.npz')):
    if 'from' in p.stem: continue
    a=np.load(p); sp=a['SPEC']; t=a['eig_t']; idx=np.argmax(sp.real,axis=1); top=sp[np.arange(len(sp)),idx]; lm=a['lam']; real=np.abs(top.imag)<=EPS
    gap=[]; maxreal=[]
    for k,row in enumerate(sp):
        other=row[(np.abs(row-top[k])>EPS)&(np.abs(row-np.conj(top[k]))>EPS)]
        gap.append(float(top[k].real-other.real.max()) if len(other) else None)
        rr=row[np.abs(row.imag)<=EPS];maxreal.append(float(rr.real.max()) if len(rr) else None)
    periods=2*np.pi/np.abs(top.imag)
    d={'file':str(p),'sha256':digest(p),'points':len(t),'range_t_s':[float(t[0]),float(t[-1])],
       'real_leading_count':int(real.sum()),'real_leading_intervals':ranges(t,real),'unstable_real_leading_intervals':ranges(t,real&(top.real>0)),
       'max_discrepancy_all_vs_selected_sigma':float(np.max(np.abs(top.real-lm.real))),
       'sigma_range':[float(top.real.min()),float(top.real.max())],'leading_abs_omega_range':[float(np.abs(top.imag).min()),float(np.abs(top.imag).max())],
       'period_range_s':[float(periods.min()),float(periods.max())],
       'minimum_gap_to_other_pair_or_real_mode':float(min(x for x in gap if x is not None)),
       'selected_mode_period_jumps_over_15pct':[[float(t[k]),float(periods[k]),float(periods[k+1])] for k in np.flatnonzero(np.abs(np.diff(periods))/periods[:-1]>.15)],
       'first':{'t':float(t[0]),'lambda':pair(top[0]),'period':float(periods[0])},
       'last':{'t':float(t[-1]),'lambda':pair(top[-1]),'period':float(periods[-1])}}
    if p.stem=='K20_N2p5':
        
        positive=[row[row.imag>EPS] for row in sp]
        tracked=[positive[0][np.argsort(positive[0].imag)]]
        for row in positive[1:]:
            cost=np.abs(tracked[-1][:,None]-row[None,:]); aidx,bidx=linear_sum_assignment(cost)
            tracked.append(row[bidx[np.argsort(aidx)]])
        tr=np.asarray(tracked); leader=np.argmax(tr.real,axis=1)
        changes=np.flatnonzero(np.diff(leader)!=0)
        d['branch_tracking']={'method':'Nearest complex eigenvalue assignment between successive 2 s samples, positive-imaginary representatives; initial branch IDs sorted by omega. Diagnostic continuity check, not proof of mode identity.',
          'leader_changes':[{'bracket_t':[float(t[k]),float(t[k+1])], 'from_branch':int(leader[k]),'to_branch':int(leader[k+1]),'before':pair(tr[k,leader[k]]),'after':pair(tr[k+1,leader[k+1]])} for k in changes],
          'times':t.tolist(),'branches':[[pair(x) for x in row] for row in tr],
          'max_complex_step_per_branch':np.max(np.abs(np.diff(tr,axis=0)),axis=0).tolist(),
          'consequence':'Selecting argmax(Re(lambda)) is discontinuous at the branch change. A derivative or fitted growth of the selected modal projection crossing 1314-1316 s is not a single-mode diagnostic. Eigenvectors of the low-frequency branch before the switch are not retained in this archive.'}
        d['all_sample_records']=[{'t':float(t[k]),'sigma_max':float(top[k].real),'omega_abs':float(abs(top[k].imag)), 'period':float(periods[k]),'spectral_gap':gap[k], 'largest_real_in_top8':maxreal[k], 'top8':[pair(x) for x in sp[k]]} for k in range(len(t))]
    result['late_top8'][p.stem]=d
result['summary']={'old_scan_points':sum(v['points'] for v in result['scan'].values()),'old_scan_cases':len(result['scan']),
                  'late_top8_points':sum(v['points'] for v in result['late_top8'].values()),'late_cases':len(result['late_top8']),
                  'real_leading_observed':any(v['real_leading_count'] for v in result['scan'].values()) or any(v['real_leading_count'] for v in result['late_top8'].values()),
                  'case_N2p5_interpretation':'Available frozen spectra show an oscillatory leading instability. Literature permits real-branch transitions at other parameters, but this is not observed here. A short large-amplitude transient cannot by itself establish a limit cycle or a Hopf criticality.'}
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result['summary'],ensure_ascii=False,indent=2))
for k,d in result['late_top8'].items(): print(k,'gap',d['minimum_gap_to_other_pair_or_real_mode'],'period',d['period_range_s'],'jump',d['selected_mode_period_jumps_over_15pct'])
