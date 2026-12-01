"""Compare incremental endpoint transfer with full replay of saved neural weights."""
from pathlib import Path
import argparse
import importlib
import json
import os
import sys
import torch

from c1_network import Window
from fast_core import ExactPrefix, reuse_trial


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['0','1','3']
    torch.set_num_threads(2)
    sys.path.insert(0,str(a.bundle))
    core=importlib.import_module('run_cold')
    ns=core.load_physics('cuda');ns['physics'].forcing=ns['forcing']
    source=torch.load(a.output/'source.pt',map_location='cpu',weights_only=True)
    ck=torch.load(a.output/'continuous_networks.pt',map_location='cpu',weights_only=True)
    assert ck['future'], 'A saved accepted C1 window is required'
    assert torch.equal(source['trace'],ck['trace'][:len(source['trace'])])
    replay=ExactPrefix(ns,source,ck['future']);replay.warm()
    incremental=ExactPrefix(ns,source);incremental.warm()
    restriction_error=0.
    for row in ck['future']:
        window=Window(incremental,row['t0']/ns['K_TIME'],row['factor'],incremental.last)
        window.correction.load_state_dict(row['weights'])
        short=Window(incremental,window.t0,window.dt/2,incremental.last)
        reuse_trial(window,short)
        z=incremental.cache[0][:,None]
        tt=window.t0+short.dt*z
        with torch.no_grad():
            restriction_error=max(restriction_error,
                max(float((a-b).abs().max()) for a,b in zip(window(z,tt),short(z,tt))))
        assert restriction_error<1e-11,restriction_error
        incremental.append(window)
    z,value,slope=incremental.cache
    restored,derivative=replay.pair(z[:,None])
    c0=float((restored-value).abs().max())
    c1=float((derivative-slope).abs().max())
    assert c0<1e-10 and c1<1e-7,(c0,c1)
    # Also exercise the continuous, uncached spatial path.
    z=(torch.arange(19,device=ns['device'],dtype=ns['dtype'])+.314159)/19
    direct=incremental.evaluate(z[:,None])
    cached=replay.pair(z[:,None])
    unseen=max(float((x-y).abs().max()) for x,y in zip(direct,cached))
    assert unseen<1e-10,unseen
    report=dict(passed=True,value_error=c0,slope_error=c1,unseen_spatial_error=unseen,
                shortened_window_error=restriction_error,
                future_windows=len(ck['future']),source_trace_unchanged=True,
                accepted_churkin_s=ck['accepted_tau_s']+2)
    (a.output/'restart_test.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
