"""Branch the unchanged 6.5452 s neural history under the user-approved gate."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    os.chdir(Path(__file__).resolve().parent)
    source=Path('results_parametric_churkin_hull_20260914')
    output=Path('results_parametric_churkin_hull_tol1e6_20260915')
    with (source/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source_hash=digest(source/'family.pt')
        ck=torch.load(source/'family.pt',map_location='cpu',weights_only=True)
        assert ck['version']==3 and ck['config']['target']==1e-7
        assert abs(ck['elapsed']-6.545199584960944)<1e-10
        assert len(ck['network_files'])==78
        output.mkdir(exist_ok=False)
        hashes={}
        for name in ck['network_files']:
            src=(source/name).resolve()
            assert src.is_relative_to(source.resolve())
            dst=output/name;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
            hashes[name]=digest(src)
            assert digest(dst)==hashes[name]
        last=torch.load(output/ck['network_files'][-1],map_location='cpu',weights_only=True)
        assert 'time.0.weight' in last and 'time.4.weight' in last
        for name in ('hull_history_audit.json','window_policy.json','counterexamples.pt','rejected_window.pt'):
            if (source/name).exists():shutil.copy2(source/name,output/name)
        event=dict(time=time.time(),elapsed=ck['elapsed'],old_target=1e-7,new_target=1e-6,
                   source=str(source.resolve()),source_manifest_sha256=source_hash,
                   reason='User requested final physical acceptance at 1e-6; frozen history and model unchanged.')
        ck['config']['target']=1e-6
        ck['optimizer_loss_scale']=1e-7
        ck.setdefault('acceptance_policy_history',[]).append(event)
        torch.save(ck,output/'family.pt')
        (output/'progress.json').write_text(json.dumps(ck['records'],indent=2))
        (output/'run_state.json').write_text(json.dumps(dict(state='ready_to_resume',elapsed=ck['elapsed'],acceptance_target=1e-6),indent=2))
        report=dict(**event,accepted_windows=len(ck['network_files']),architecture='ConditionalNet with learned space and time branches',
                    frozen_network_sha256=hashes,optimizer_loss_scale=1e-7)
        (output/'resume_provenance.json').write_text(json.dumps(report,indent=2))
        assert digest(source/'family.pt')==source_hash
        print(json.dumps({k:v for k,v in report.items() if k!='frozen_network_sha256'},indent=2))


if __name__=='__main__':main()
