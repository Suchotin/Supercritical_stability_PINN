"""Read-only diagnostics of the actual cold neural trace; no fitted surrogate."""
import json,argparse
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
p=argparse.ArgumentParser();p.add_argument('results');a=p.parse_args();d=Path(a.results)
y=np.load(d/'trace.npz')['trace'];_,idx=np.unique(y[:,0],return_index=True);y=y[np.sort(idx)]
t,gi,go=y.T
rows=[]
for lo in [1500,1650,1700,1750,1800,1820,1840,1860,1880,1900]:
 mask=(t>=lo)&(t<lo+20)
 if mask.sum()>5:
  rows.append(dict(start=lo,end=float(t[mask][-1]),inlet_peak_to_peak=float(np.ptp(gi[mask])),outlet_peak_to_peak=float(np.ptp(go[mask]))))
report=dict(accepted_trace_seconds=float(t[-1]),intervals=rows)
if t[-1]>1830:
 mask=(t>=1810)&(t<=min(t[-1],1900))
 tx=t[mask];yy=gi[mask]
 trend=np.polyval(np.polyfit(tx-tx[0],yy,1),tx-tx[0]);osc=yy-trend
 # Peak prominence is descriptive, not a DWO acceptance criterion.
 peaks,_=find_peaks(osc,prominence=max(np.ptp(osc)*.03,1e-9))
 report['post_ramp_peaks_seconds']=tx[peaks].tolist()
 if len(peaks)>3:
  report['median_peak_spacing']=float(np.median(np.diff(tx[peaks])))
  report['note']='Candidate oscillations; window refinement and physical fields still needed'
print(json.dumps(report,indent=2))
(d/'cold_trace_diagnostic.json').write_text(json.dumps(report,indent=2))
