from v13_physics_base import load_v13,BASE
from v13_continuous_pinn import march_pinn,use_flux_coordinates,use_nodal_fields
import argparse,torch
p=argparse.ArgumentParser()
p.add_argument('--scenario',choices=['hot_pulse','cold_ramp'],default='hot_pulse')
p.add_argument('--adaptive-windows',action='store_true')
p.add_argument('--nodal',action='store_true')
p.add_argument('--lm-evals',type=int,default=0)
p.add_argument('--resume',action='store_true')
p.add_argument('--network-kind',choices=['joint','separable'],default='joint')
p.add_argument('--face-sampling',action='store_true')
p.add_argument('--tag',default='thermo')
p.add_argument('--regime',type=float,default=1760)
p.add_argument('--window',type=float,default=.5)
p.add_argument('--duration',type=float,default=1)
p.add_argument('--width',type=int,default=32)
p.add_argument('--depth',type=int,default=3)
p.add_argument('--adam',type=int,default=100)
p.add_argument('--lbfgs',type=int,default=600)
p.add_argument('--rounds',type=int,default=2)
p.add_argument('--target',type=float,default=1e-12)
a=p.parse_args();torch.manual_seed(42)
polisher=None
if a.lm_evals:
    if a.face_sampling:raise ValueError('LM uses original v13 sampling coordinates')
    from functools import partial
    from v13_nn_lm import lm_polish
    polisher=partial(lm_polish,max_nfev=a.lm_evals)
ns=load_v13()
if a.face_sampling:use_flux_coordinates(ns)
if a.nodal:use_nodal_fields(ns)
suffix='cold_ramp' if a.scenario=='cold_ramp' else str(int(a.regime))
march_pinn(ns,scenario=a.scenario,regime=a.regime,duration=a.duration,window=a.window,width=a.width,depth=a.depth,
           adam=a.adam,lbfgs=a.lbfgs,rounds=a.rounds,target=a.target,network_kind=a.network_kind,resume=a.resume,polisher=polisher,adaptive_windows=a.adaptive_windows,
           output=BASE/f'results_v13_continuous_{a.tag}_{suffix}')
