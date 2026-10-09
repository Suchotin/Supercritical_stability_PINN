"""Two bounded neural-window trials from one immutable checkpoint snapshot."""
import os,json,shutil,subprocess,time,hashlib
from pathlib import Path
import torch
root=Path(__file__).resolve().parent;os.chdir(root)
src=root/'results_parametric_churkin_hull_20260914';raw=(src/'family.pt').read_bytes()
import io
ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
jobs=[]
for gpu,dt,width,nt in [(2,1.,96,65),(3,4.,144,129)]:
 out=root/f'results_hull_speed_{int(dt)}s_20260914';out.mkdir(exist_ok=False);(out/'networks').mkdir()
 for name in ck['network_files']:shutil.copy2(src/name,out/name)
 (out/'family.pt').write_bytes(raw);shutil.copy2(src/'hull_history_audit.json',out/'hull_history_audit.json')
 (out/'probe_source.json').write_text(json.dumps(dict(source=str(src),elapsed=ck['elapsed'],sha256=hashlib.sha256(raw).hexdigest(),window=dt,width=width,time_points=nt),indent=2))
 cmd=['../.venv/bin/python','run_resumed_robust.py','--output',str(out),'--churkin-hull','--start-window',str(dt),'--max-window',str(dt),'--duration',str(ck['elapsed']+dt),'--steps','2500','--attempt-limit','1','--width-min',str(width),'--time-points',str(nt)]
 log=root/f'hull_speed_{int(dt)}s.log'
 with log.open('ab',buffering=0) as f:p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1'),start_new_session=True)
 jobs.append(dict(pid=p.pid,gpu=gpu,window=dt,width=width,output=str(out),log=str(log),started=time.time(),t0=ck['elapsed']))
(root/'hull_speed_jobs.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs))
