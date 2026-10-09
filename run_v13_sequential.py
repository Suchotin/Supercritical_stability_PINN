"""Reproducible v13 DWO experiments. Run from this file's directory."""
import os, json, contextlib, io, argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
BASE=Path(__file__).resolve().parent

def load_v13(n=128):
    os.chdir(BASE)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    notebook=json.loads((BASE/'pinn_v13_fixed_final_source.ipynb').read_text())
    ns={'__name__':'v13_base'}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in [1,2,3,4,5,6,7,8,9,11,13,18,19,23,26]:
            source=''.join(notebook['cells'][i]['source'])
            source=source.replace('iapws_density_spline_25mpa.npz','v13_seq_cubic_25mpa.npz')
            if i==23:source=source.replace('dtype = torch.float32','dtype = torch.float64').replace('N_P = 128 ',f'N_P = {n} ')
            if i==26:source=source.split('# Quick benchmark sanity check')[0]
            exec(compile(source,f'v13_source_cell_{i}','exec'),ns)
    return ns

if __name__=='__main__':
    from v13_sequential import V13System,march,modal_metrics
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--dt',type=float,default=.5)
    p.add_argument('--duration',type=float,default=40)
    p.add_argument('--regimes',type=float,nargs='+',default=[1500,1760])
    p.add_argument('--linear-only',action='store_true')
    args=p.parse_args()
    ns=load_v13(args.n);sys=V13System(ns,args.n)
    out=BASE/'results_v13_sequential';out.mkdir(exist_ok=True)
    print('loaded',args.n,'K_TIME',sys.kt,flush=True)
    reports=[]
    for regime in args.regimes:
        steady,q=sys.steady(regime);lam,v,projection=sys.mode(steady,q)
        print('regime',regime,'sigma',lam.real,'period',2*np.pi/lam.imag,'flow',steady[-1]*sys.kg,flush=True)
        report=dict(regime=regime,n=args.n,dt=args.dt,linear_sigma=float(lam.real),linear_period=float(2*np.pi/lam.imag))
        if not args.linear_only:
            initial=sys.consistent(steady+1e-5*v.real/np.max(np.abs(v.real)),q)
            run=march(sys,initial,args.duration,q,dt=args.dt)
            metrics=modal_metrics(run,steady,projection,fit_start=2.,fit_end=20.)
            report.update(metrics,max_residual=float(run['errors'].max()),windows=len(run['weights']),retries=run['retries'])
            label=f'n{args.n}_t{int(regime)}_dt{args.dt:g}'
            np.savez_compressed(out/f'{label}.npz',**run,steady=steady,projection=projection,eigenvalue=lam,kflow=sys.kg)
            print(report,flush=True)
        reports.append(report)
    (out/f'report_n{args.n}_dt{args.dt:g}{"_linear" if args.linear_only else ""}.json').write_text(json.dumps(reports,indent=2))
