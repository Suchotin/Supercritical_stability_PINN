"""Isolated, single-writer cold-start experiment; use a fresh output directory."""
import argparse
import fcntl
import json
import time
import traceback
from pathlib import Path
import torch
import v13_parametric_verified as v13
import v13_equilibrium_transport as eq
from check_equilibrium_transport import check


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default='results_equilibrium_neural_20s')
    ap.add_argument('--duration',type=float,default=20.)
    ap.add_argument('--steady-steps',type=int,default=3000)
    ap.add_argument('--budget',type=int,default=3000)
    ap.add_argument('--window',type=float,default=.5)
    a=ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('This training runner requires CUDA')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.time()
        (out/'run_config.json').write_text(json.dumps(vars(a),indent=2))
        ph=v13.Physics(device='cuda')
        report=check('cuda');(out/'representation_checks.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(stage='representation_checks',result=report)),flush=True)
        rows,_=v13.read_benchmarks()
        try:
            steady=eq.load_equilibrium(ph,out/'steady.pt') if (out/'steady.pt').exists() else eq.train_equilibrium(ph,out,a.steady_steps)
            basis_report=json.loads((out/'steady_report.json').read_text())
            if not basis_report['inside_EOS']:
                raise RuntimeError('Reference basis failed EOS audit; dynamic training was not started')
            family,records=eq.train_dynamic(ph,steady,rows,out,a.duration,a.budget,a.window)
            result=dict(completed=True,elapsed=family.elapsed,seconds=time.time()-started)
        except Exception as exc:
            elapsed=0.
            if (out/'family.pt').exists(): elapsed=torch.load(out/'family.pt',map_location='cpu',weights_only=True)['elapsed']
            result=dict(completed=False,elapsed=elapsed,seconds=time.time()-started,error=str(exc))
            (out/'result.json').write_text(json.dumps(result,indent=2))
            traceback.print_exc()
            raise
        (out/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)

if __name__=='__main__':main()
