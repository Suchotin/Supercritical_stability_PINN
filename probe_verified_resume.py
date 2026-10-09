"""Continue an immutable snapshot of a cold-start NN history in a separate folder."""
import argparse,io,json,shutil
from pathlib import Path
import torch
import v13_parametric_verified as core
from audit_parametric_domain import audit_domain
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--duration',type=float,default=1.);p.add_argument('--window',type=float,default=.25);a=p.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
src=Path(a.source);out=Path(a.output);out.mkdir(exist_ok=False)
manifest=(src/'family.pt').read_bytes();ck=torch.load(io.BytesIO(manifest),map_location='cpu',weights_only=True)
(out/'networks').mkdir()
for name in ck['network_files']:
 path=(src/name).resolve();assert path.is_relative_to(src.resolve());shutil.copy2(path,out/name)
(out/'family.pt').write_bytes(manifest)
ph=core.Physics(device='cuda');rows,_=core.read_benchmarks();cfg=core.TrainConfig(**ck['config']);cfg.duration=a.duration;cfg.window=a.window
print('Cold history continued from',ck['elapsed'],'target',cfg.duration,'window',cfg.window,flush=True)
try:core.train_family(ph,rows,cfg,out,True)
finally:
 family=core.load_family(ph,out/'family.pt');audit=audit_domain(core,ph,family,rows,count=4096,seed=812993,grid=13,nt=29)
 (out/'domain_audit.json').write_text(json.dumps(audit,indent=2));print('INDEPENDENT',json.dumps(audit),flush=True)
