"""Load only physical definitions from the supplied v13; no training or integrator."""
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
        for i in [1,2,3,4,5,6,7,8,9,11,13,18,23,26]:
            source=''.join(notebook['cells'][i]['source'])
            source=source.replace('iapws_density_spline_25mpa.npz','v13_cubic_25mpa.npz')
            if i==23:source=source.replace('dtype = torch.float32','dtype = torch.float64').replace('N_P = 128 ',f'N_P = {n} ')
            if i==18:source=source.split('class TabulatedClosures:')[0]
            if i==26:
                source=source.split('# Quick benchmark sanity check')[0]
                source=source.replace('fv = TempaFV(physics, case, N=60, friction="blasius", acc=0.0, cons=True)\ncase_fv, tab = fv.case, fv.tab',
                    'from types import SimpleNamespace\ncase_fv = make_case_friction(case, "blasius")\ntab = SimpleNamespace(h_lo=eos25_ext.h_lo, h_hi=eos25_ext.h_hi)')
            exec(compile(source,f'v13_source_cell_{i}','exec'),ns)
    return ns

