"""Start a read-only-prefix refinement comparison once the 1750 s snapshot exists."""
import os,time,json,shutil,subprocess
from pathlib import Path
base=Path('/home/suchotin/pinn/Supercritical_stability_PINN');os.chdir(base)
source=base/'results_v13_cold_accelerated_isolated_at_1750'
dest=base/'results_v13_cold_refined_from1750'
if dest.exists():raise RuntimeError('Refinement result directory already exists')
while not (source/'diagnostics.json').exists():time.sleep(2)
shutil.copytree(source,dest)
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='1';env['V13_LBFGS_MARGIN']='0.5'
log=open(base/'cold_refinement.log','w')
p=subprocess.Popen([str(base.parent/'.venv/bin/python'),str(base/'acceleration_probe/run_cold_accelerated.py'),
 '--results',str(dest),'--duration','1850','--refine-window','0.5'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(base/'acceleration_probe/refinement_started.json').write_text(json.dumps(dict(pid=p.pid,prefix_seconds=1750,window=.5,duration=1850),indent=2))
print('REFINEMENT_STARTED',p.pid,flush=True)
