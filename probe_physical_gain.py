import argparse,json
from pathlib import Path
import torch
from v13_parametric_physical_gain import *
from v13_parametric_adaptive import verify_history
parser=argparse.ArgumentParser();parser.add_argument('--duration',type=float,default=.5);parser.add_argument('--pool',type=int,default=64);parser.add_argument('--output',required=True);parser.add_argument('--window',type=float,default=.05);parser.add_argument('--width',type=int,default=48);parser.add_argument('--rank',type=int,default=16);a=parser.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=Physics('v13_parametric_physics_iapws_cold.npz',device='cuda');rows,_=read_benchmarks()
cfg=TrainConfig(duration=a.duration,window=a.window,min_window=.025,n_sobol=a.pool,width=a.width,rank=a.rank,compile=True)
try:family,records=train_family(ph,rows,cfg,a.output,False)
finally:
 ck=Path(a.output)/'family.pt'
 if ck.exists():
  family=load_family(ph,ck)
  audit=verify_history(family,parameters(ph,rows,4096,982711,False),23)
  (Path(a.output)/'expanded_independent_audit.json').write_text(json.dumps(audit,indent=2))
  print('INDEPENDENT',json.dumps(audit),flush=True)
