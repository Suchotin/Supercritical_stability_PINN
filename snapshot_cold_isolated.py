import os,json,io,time
from pathlib import Path
import torch,numpy as np
base=Path('/home/suchotin/pinn/Supercritical_stability_PINN');os.chdir(base)
nb=json.loads((base/'pinn_v13_cold_ramp.ipynb').read_text());ns={'__name__':'snapshot'}
for c in nb['cells'][:21]:
 if c['cell_type']=='code':exec(''.join(c['source']),ns)
src=base/'results_v13_continuous_my_cold_ramp';dst=base/'results_v13_cold_accelerated_isolated'
if dst.exists():raise RuntimeError('Isolated destination already exists')
for attempt in range(30):
 try:
  ck=torch.load(io.BytesIO((src/'continuous_networks.pt').read_bytes()),map_location='cpu',weights_only=True)
  trace=np.load(io.BytesIO((src/'trace.npz').read_bytes()))['trace']
  diag=json.loads((src/'diagnostics.json').read_text());break
 except (EOFError,RuntimeError,ValueError,OSError):time.sleep(.2)
else:raise RuntimeError('Could not obtain readable snapshot')
end=sum(ck['factors'])*ns['K_TIME'];trace=trace[trace[:,0]<=end+1e-8]
# Ensure trace corresponds to this exact checkpoint at its last point.
assert abs(trace[-1,0]-end)<1e-7
assert ck['scenario']=='cold_ramp' and ck['initial_q']==0 and ck['pulse']==0
p=ns['NeuralProfile'](ns['cold_profile'](ns));p.ns=ns
from v13_exact_profile_cache import install_exact_profile_cache
install_exact_profile_cache(ns['NeuralProfile'])
for w,dt in zip(ck['windows'],ck['factors']):
 net=ns['SeparableMLP'](16,2).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(w);p.append_window(net,dt)
z=torch.tensor([[0.],[float(ns['zp_t'][-1])]],device=ns['device'],dtype=ns['dtype'])
with torch.no_grad():flows=p(z)[:,0].cpu().numpy()*ns['case_fv'].G0_star*ns['K_FLOW']
# The trace may have been written by the competing run; rebuild its last sample.
trace[-1,1:3]=flows
# Earlier trace is diagnostic only; future evaluation always uses saved NN functions.
dst.mkdir();torch.save(ck,dst/'continuous_networks.pt')
np.savez_compressed(dst/'trace.npz',trace=trace,regime=None,pulse=0.)
(dst/'diagnostics.json').write_text(json.dumps([r for r in diag if r['t1']<=end+1e-8 and r.get('accepted',True)],indent=2))
(dst/'snapshot_origin.json').write_text(json.dumps(dict(source=str(src),seconds=end,windows=len(ck['windows']),prior_trace_note='Imported diagnostic trace; checkpoint is authoritative, last flow recomputed'),indent=2))
print('ISOLATED_SNAPSHOT',end,flows,flush=True)
