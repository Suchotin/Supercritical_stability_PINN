"""Reproduce the first 10k steps, then continue to 50k at unchanged settings.

The earlier run saved only the best model, not Adam's moments. Restarting
from the same seed reproduces the original trajectory and preserves a valid
optimizer state for extension. Reference errors never select checkpoints.
"""
from __future__ import annotations
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from compare_methods import Experiment, Net, checks
from reference import build_context

HERE=Path(__file__).resolve().parent


def run(ctx, ref, discrete, method, seed, output):
    old_dir=HERE/'comparison'/f'{method}_seed{seed}'
    old=json.loads((old_dir/'metrics.json').read_text())['adam']
    old_weights=torch.load(old_dir/'adam_model.pt', map_location='cpu', weights_only=True)
    torch.manual_seed(seed)
    net=Net(ctx.h_in); exp=Experiment(ctx, method)
    opt=torch.optim.Adam(net.parameters(), lr=1e-3)
    out=output/f'{method}_seed{seed}'; out.mkdir(parents=True, exist_ok=False)
    best=float('inf'); best_state=None; best_step=None
    history=[]; metrics={}; start=time.perf_counter()
    for step in range(50001):
        opt.zero_grad(set_to_none=True)
        loss, terms=exp.loss(net)
        if not torch.isfinite(loss): raise RuntimeError(f'{method} {seed} {step}: nonfinite')
        if step%50==0:
            value=float(loss.detach())
            history.append(dict(step=step, loss=value, best_loss=min(best,value)))
            if value<best:
                best=value; best_step=step; best_state=copy.deepcopy(net.state_dict())
        if step in (10000, 20000, 30000, 50000):
            # Evaluation must leave the ongoing optimizer trajectory unchanged.
            current=copy.deepcopy(net.state_dict()); net.load_state_dict(best_state)
            result, arrays=exp.evaluate(net, ref, discrete)
            result.update(total_steps=step, selected_step=best_step, seconds=time.perf_counter()-start)
            if step==10000:
                delta=max(float((best_state[k]-old_weights[k]).abs().max()) for k in best_state)
                result['reproduction_max_parameter_difference']=delta
                result['reproduction_loss_difference']=result['loss']-old['loss']
                assert delta==0, ('Original 10k trajectory not exactly reproduced', delta)
                assert abs(result['loss']-old['loss'])<1e-18
            metrics[str(step)]=result
            np.savez_compressed(out/f'profiles_{step}.npz', **arrays)
            torch.save(best_state, out/f'best_model_{step}.pt')
            net.load_state_dict(current)
            torch.save(dict(step=step, model=current, optimizer=opt.state_dict(),
                            best_model=best_state, best_step=best_step, best_loss=best,
                            random_state=torch.get_rng_state()), out/'last_checkpoint.pt')
            (out/'metrics.json').write_text(json.dumps(dict(method=method, seed=seed, stages=metrics), indent=2)+'\n')
            (out/'history.json').write_text(json.dumps(history, indent=2)+'\n')
            print(json.dumps(dict(method=method, seed=seed, step=step, selected=best_step,
                                  best_loss=best, error=result['error_to_continuous'],
                                  error_to_discrete=result['error_to_discrete'],
                                  seconds=result['seconds'])), flush=True)
            if step==50000: break
            # Restore current loss graph by a fresh forward after temporary load.
            opt.zero_grad(set_to_none=True); loss, _=exp.loss(net)
        loss.backward(); opt.step()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--method', choices=['donor','mls'], required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0,1,2])
    ap.add_argument('--output', type=Path, default=HERE/'comparison_extended')
    args=ap.parse_args()
    ctx=build_context(); ref=json.loads((HERE/'reference.json').read_text())
    discrete=dict(np.load(HERE/'fvm_reference.npz'))
    checks(ctx,ref,discrete)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds: run(ctx,ref,discrete,args.method,seed,args.output)


if __name__=='__main__': main()
