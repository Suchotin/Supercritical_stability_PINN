"""Resume the actual cold trajectory with exact prefix caching and staged windows."""
import os,json,time,argparse
from pathlib import Path
import torch
from functools import partial
from v13_exact_profile_cache import install_exact_profile_cache
p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--duration',type=float,default=2098);p.add_argument('--refine-window',type=float,default=0.);a=p.parse_args()
base=Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name=='acceleration_probe' else Path(__file__).resolve().parent
os.chdir(base)
nb=json.loads((base/'pinn_v13_cold_ramp.ipynb').read_text());ns={'__name__':'cold_accelerated'}
# Source snapshot supplied by the user's current notebook, including early stop.
for cell in nb['cells'][:21]:
 if cell['cell_type']=='code':
  code=''.join(cell['source'])
  if 'CHUNK_MARGIN' in code:
   code=code.replace('done=False','done=False; previous_check=None')
   code=code.replace('if float(loss.detach())<CHUNK_MARGIN*target:', '''current_check=float(loss.detach())
            plateau=(previous_check is not None and abs(current_check-previous_check)<max(1e-14,1e-3*current_check))
            previous_check=current_check
            if current_check<CHUNK_MARGIN*target or (plateau and current_check<target):''')
  exec(code,ns)
install_exact_profile_cache(ns['NeuralProfile'])

def stage(t):
 if a.refine_window:return a.refine_window,a.duration
 if t<1650-1e-8:return 8.,1650.
 if t<1750-1e-8:return 2.,1750.
 return 1.,a.duration

source=''.join(nb['cells'][18]['source'])
start=source.index('def march_pinn(');end=source.index('\nclass ContinuousSolution',start)
march=source[start:end]
assert 'ds=min(window,duration-t)' in march
march=march.replace('ds=min(window,duration-t)','window,boundary=stage(t)\n        ds=min(window,duration-t,boundary-t)')
# Atomic checkpoint replacement keeps the last complete set recoverable.
def atomic_torch_save(value,path):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.writing');torch.save(value,tmp);os.replace(tmp,path)
ns.update(stage=stage,atomic_torch_save=atomic_torch_save)
march=march.replace('torch.save(', 'atomic_torch_save(')
march=march.replace("map_location=ns['device']","map_location='cpu'")
march=march.replace("records=[np.load(output/'trace.npz')['trace']]","saved_trace=np.load(output/'trace.npz')['trace']; records=[saved_trace[saved_trace[:,0]<=t+1e-8]]")
exec(march,ns)
original_train=ns['train_window']
def train(ns_,model,**kw):
 # Keep an exact cold-history snapshot for window-refinement validation.
 if not a.refine_window:
  import shutil
  elapsed=model.t0*ns_['K_TIME']
  for mark in (1650,1750):
   if abs(elapsed-mark)<1e-7:
    destination=Path(a.results+f'_at_{mark}')
    if not destination.exists():
     destination.mkdir()
     for name in ('continuous_networks.pt','trace.npz','diagnostics.json'):
      shutil.copyfile(Path(a.results)/name,destination/name)
     print('VALIDATION_SNAPSHOT',mark,str(destination),flush=True)
 # Keep the existing temporal resolution: 32 training nodes per physical second.
 os.environ['V13_LBFGS_CHUNK']='25' if model.t0*ns_['K_TIME']<1650 else '100'
 kw['nt']=max(32,int(round(model.dt*ns_['K_TIME']*32)))
 return original_train(ns_,model,**kw)
ns['train_window']=train
torch.manual_seed(42)
print('Exact-cache cold resume; stages 8 s before 1650, 2 s to 1750, 1 s afterwards',flush=True)
ns['march_pinn'](ns,scenario='cold_ramp',duration=a.duration,window=8.,width=16,depth=2,
 adam=0,lbfgs=1500,rounds=2,target=1e-8,output=Path(a.results),network_kind='separable',resume=True,
 polisher=partial(ns['lm_polish'],max_nfev=80),adaptive_windows=True)
print('COLD_ACCELERATED_COMPLETED',flush=True)
