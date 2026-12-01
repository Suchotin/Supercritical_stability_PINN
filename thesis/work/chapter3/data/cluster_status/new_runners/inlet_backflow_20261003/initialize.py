"""Import a proven forward-compatible prefix without changing its tensors."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);a=p.parse_args()
    bundle=a.bundle.resolve();sys.path.insert(0,str(bundle))
    import run_cold as core
    v=json.loads((bundle/'verification.json').read_text());assert v['passed']
    signature=core.physics_signature();assert v['source_signature']==signature
    seed=bundle/'parent_checkpoint';out=bundle/'results';out.mkdir(exist_ok=False)
    transition=json.loads((bundle/'boundary_transition.json').read_text())
    raw=seed/'continuous_networks.pt';assert hashlib.sha256(raw.read_bytes()).hexdigest()==transition['parent_checkpoint_sha256']
    ck=torch.load(raw,map_location='cpu',weights_only=True)
    assert ck['physics_id']==transition['parent_physics_id'] and ck['source_signature']==transition['parent_source_signature']
    gate=json.loads((seed/'acceptance_policy.json').read_text())
    gate.update(physical_failure=None,consecutive_failures=0)
    ck.update(physics_id=core.PHYSICS_ID,source_signature=signature,boundary_transition=transition,acceptance_policy=gate)
    core.save_physics_checkpoint(ck,out/'continuous_networks.pt')
    failed=torch.load(seed/'failed_window.pt',map_location='cpu',weights_only=True)
    failed.update(physics_id=core.PHYSICS_ID,source_signature=signature,boundary_transition=transition,
                  inherited_candidate_initial_guess_only=True)
    core.save_physics_checkpoint(failed,out/'failed_window.pt')
    with (out/'trace.npz').open('wb') as f:
        np.savez_compressed(f,trace=ck['trace'].numpy(),physics_id=core.PHYSICS_ID,
                            inherited_prefix_physics_id=transition['parent_physics_id'])
    core.atomic_json(out/'diagnostics.json',ck['diagnostics'])
    core.atomic_json(out/'acceptance_policy.json',gate)
    core.atomic_json(out/'state.json',dict(status='branched_ready',physics_id=core.PHYSICS_ID,
        accepted_churkin_s=transition['inherited_churkin_s'],accepted_tau_s=transition['inherited_churkin_s']-2,
        windows=transition['inherited_windows'],boundary_transition=transition))
    reread=torch.load(out/'continuous_networks.pt',map_location='cpu',weights_only=True)
    parent=torch.load(raw,map_location='cpu',weights_only=True)
    assert torch.equal(reread['trace'],parent['trace']) and reread['factors']==parent['factors']
    for before,after in zip(parent['windows'],reread['windows']):
        assert before.keys()==after.keys() and all(torch.equal(before[k],after[k]) for k in before)
    print(json.dumps(dict(initialized=str(out),history_exact=True,time_churkin=transition['inherited_churkin_s'])))


if __name__=='__main__':main()
