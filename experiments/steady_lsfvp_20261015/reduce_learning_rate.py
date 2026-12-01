"""Continue each exact 50k Adam state: 10k at 1e-4, then 10k at 1e-5.

Adam moments are retained. No reference solution is used for selecting the
best checkpoint. This is a separate optimization change, not a pure budget test.
"""
from __future__ import annotations
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from compare_methods import Experiment, Net
from reference import build_context

HERE=Path(__file__).resolve().parent


def run(ctx, ref, discrete, method, seed, output):
    source=HERE/'comparison_extended'/f'{method}_seed{seed}'
    saved=torch.load(source/'last_checkpoint.pt', map_location='cpu', weights_only=True)
    assert saved['step']==50000
    net=Net(ctx.h_in); net.load_state_dict(saved['model'])
    opt=torch.optim.Adam(net.parameters(), lr=1e-3); opt.load_state_dict(saved['optimizer'])
    exp=Experiment(ctx,method)
    best=saved['best_loss']; best_step=saved['best_step']; best_state=saved['best_model']
    previous=json.loads((source/'metrics.json').read_text())['stages']['50000']
    out=output/f'{method}_seed{seed}'; out.mkdir(parents=True,exist_ok=False)
    stages={'50000':previous}; history=[]; start=time.perf_counter()
    for step in range(50000,70001):
        lr=1e-4 if step<60000 else 1e-5
        for group in opt.param_groups: group['lr']=lr
        opt.zero_grad(set_to_none=True); loss, terms=exp.loss(net)
        if not torch.isfinite(loss): raise RuntimeError(f'nonfinite {step}')
        if step%50==0:
            value=float(loss.detach())
            if value<best:
                best=value; best_step=step; best_state=copy.deepcopy(net.state_dict())
            history.append(dict(step=step, lr=lr, loss=value, best_loss=best))
        if step in (60000,70000):
            current=copy.deepcopy(net.state_dict()); net.load_state_dict(best_state)
            result,arrays=exp.evaluate(net,ref,discrete)
            result.update(total_steps=step, selected_step=best_step, additional_seconds=time.perf_counter()-start)
            stages[str(step)]=result
            np.savez_compressed(out/f'profiles_{step}.npz', **arrays)
            torch.save(best_state, out/f'best_model_{step}.pt')
            net.load_state_dict(current)
            torch.save(dict(step=step, model=current, optimizer=opt.state_dict(),
                            best_model=best_state, best_step=best_step, best_loss=best),out/'last_checkpoint.pt')
            (out/'metrics.json').write_text(json.dumps(dict(method=method, seed=seed, stages=stages),indent=2)+'\n')
            (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            print(json.dumps(dict(method=method,seed=seed,step=step,best_loss=best,
                                  error=result['error_to_continuous'],
                                  error_to_discrete=result['error_to_discrete'])),flush=True)
            if step==70000: break
            opt.zero_grad(set_to_none=True); loss,_=exp.loss(net)
        loss.backward(); opt.step()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--method',required=True,choices=['donor','mls'])
    ap.add_argument('--output',type=Path,default=HERE/'comparison_decay')
    args=ap.parse_args(); ctx=build_context()
    ref=json.loads((HERE/'reference.json').read_text()); discrete=dict(np.load(HERE/'fvm_reference.npz'))
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in (0,1,2): run(ctx,ref,discrete,args.method,seed,args.output)


if __name__=='__main__': main()
