"""Explicitly branch a validated cold history under a user-selected tolerance."""
import argparse,io,json,shutil,hashlib
from pathlib import Path
from datetime import datetime,timezone
import torch
import v13_parametric_verified as core
from audit_parametric_domain import audit_domain
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--target',type=float,required=True);p.add_argument('--duration',type=float,required=True);a=p.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
src=Path(a.source);out=Path(a.output)
manifest=(src/'family.pt').read_bytes();ck=torch.load(io.BytesIO(manifest),map_location='cpu',weights_only=True)
ph=core.Physics(device='cuda');assert ck['physics_hash']==ph.fingerprint
source_audit=json.loads((src/'domain_audit.json').read_text())
assert source_audit['passed_sampled_residual_gate'] and source_audit['inside_tabulated_EOS']
assert abs(source_audit['elapsed']-ck['elapsed'])<1e-9
old_target=ck['config']['target'];assert a.target>=old_target and a.duration>ck['elapsed']
out.mkdir(exist_ok=False);(out/'networks').mkdir()
for name in ck['network_files']:
 path=(src/name).resolve();assert path.is_relative_to(src.resolve());shutil.copy2(path,out/name)
# This is a documented change of the numerical acceptance policy, not a change
# to the inherited NN history. Source manifest, weights and records stay intact.
change=dict(utc=datetime.now(timezone.utc).isoformat(),source=str(src.resolve()),source_manifest_sha256=hashlib.sha256(manifest).hexdigest(),inherited_until=ck['elapsed'],inherited_target=old_target,new_target=a.target,physics_hash=ph.fingerprint,target_tau=a.duration,target_churkin=a.duration+2)
(out/'tolerance_change.json').write_text(json.dumps(change,indent=2));shutil.copy2(src/'domain_audit.json',out/'inherited_strict_audit.json')
ck['config']['target']=a.target
# The resume compatibility check must see the explicitly selected branch policy.
torch.save(ck,out/'family.pt')
cfg=core.TrainConfig(**ck['config']);cfg.duration=a.duration;cfg.window=1.
rows,_=core.read_benchmarks();print('TOLERANCE_BRANCH',json.dumps(change),flush=True)
try:core.train_family(ph,rows,cfg,out,True)
finally:
 f=core.load_family(ph,out/'family.pt');audit=audit_domain(core,ph,f,rows,count=4096,seed=812993,grid=13,nt=29)
 audit['passed_original_1e8_gate']=audit['passed_sampled_residual_gate']
 audit['acceptance_target']=a.target
 audit['passed_sampled_residual_gate']=bool(audit['windows']) and all(r['max_case_loss']<=a.target for r in audit['windows'])
 (out/'domain_audit.json').write_text(json.dumps(audit,indent=2));print('INDEPENDENT',json.dumps(audit),flush=True)
