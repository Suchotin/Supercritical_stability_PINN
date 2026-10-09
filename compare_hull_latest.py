"""Read-only comparison at exact XLSX timestamps, no fitted flow or time shift."""
import json,hashlib,io,time
from pathlib import Path
import torch,numpy as np
import v13_parametric_verified as c
import v13_resume_family as mixed

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
root=Path(__file__).resolve().parent;out=root/'results_parametric_churkin_hull_20260914'
ph=c.Physics(root/'v13_parametric_physics_iapws_cold.npz',device='cuda')
f,ck=mixed.load_family(ph,out/'family.pt');rows,traces=c.read_benchmarks(root)
metrics,curves=c.compare_benchmarks(f,rows,traces,stride=1)
result=dict(elapsed=f.elapsed,windows=len(f.nets),created=time.time(),time_offset=2.,checkpoint_records=len(ck['records']),metrics=metrics,curves=[])
for curve in curves:
 row=curve['row'];truth=curve['truth'];pred=curve['prediction'];tau=curve['t_excel']-2.
 with torch.no_grad():cold=f.evaluate(ph.z.new_tensor([0.,float(ph.z[-1])]),ph.z.new_tensor([0.]),ph.z.new_tensor([[row['nspc'],row['kout'],row['q10']]]))[0,0,:,0].cpu().numpy()
 for j,label in enumerate(['inlet','outlet']):
  m=next(m for m in metrics if m['file']==row['file'] and m['channel']==label)
  m.update(max_abs_kg_s=float(np.max(abs(pred[:,j]-truth[:,j]))),mean_reference=float(truth[:,j].mean()),last_reference=float(truth[-1,j]),last_prediction=float(pred[-1,j]),initial_prediction=float(cold[j]),initial_reference=float(truth[0,j]),samples=len(tau))
 result['curves'].append(dict(row=row,tau=tau.tolist(),truth=truth.tolist(),prediction=pred.tolist()))
path=root/'hull_baseline_latest.json';path.write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['elapsed','windows','metrics']}),flush=True)
