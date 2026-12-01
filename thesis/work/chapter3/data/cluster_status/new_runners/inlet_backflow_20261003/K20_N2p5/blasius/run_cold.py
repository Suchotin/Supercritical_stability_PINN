"""Causal continuous PINN with a conservative integral momentum balance.

This runner trains the notebook's neural windows; it does not step an ODE.
Accepted history is immutable. Legacy checkpoints cannot be continued here.
"""
from pathlib import Path
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from full_momentum import PHYSICS_ID, assert_checkpoint_physics, save_physics_checkpoint, pressure_terms
from v13_exact_profile_cache import install_exact_profile_cache
from physical_eos import PhysicalEOS25
from full_momentum import boundary_audit

BUNDLE = Path(__file__).resolve().parent
NOTEBOOK = 'pinn_v13_cold_iapws95.ipynb'


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(temp, path)


BOUNDARY_TRANSITION = json.loads((BUNDLE/"boundary_transition.json").read_text())


def physics_signature():
    names = ['case_config.json', 'read_strict_xlsx.py', 'physical_eos.py', 'water25_iapws95.npz', NOTEBOOK, 'full_momentum.py', 'run_cold.py', 'v13_exact_profile_cache.py',
             'v13_cubic_25mpa.npz', 'Churkin-Kout20-Nspc2.5-Transient-Water-Vertical.xlsx']
    names.append('boundary_config.json')
    result = {}
    for name in names:
        data = (BUNDLE/name).read_bytes()
        if name == NOTEBOOK:
            # Notebook outputs/editor metadata do not change the executed physics.
            cells = json.loads(data)['cells'][:21]
            data = json.dumps([''.join(c['source']) for c in cells if c['cell_type']=='code']).encode()
        result[name] = hashlib.sha256(data).hexdigest()
    return result


def load_physics(device='cpu'):
    requested = torch.device(device)
    if requested.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    ns = {'__name__': 'full_momentum_notebook', 'REQUESTED_DEVICE': str(requested)}
    old = Path.cwd()
    try:
        os.chdir(BUNDLE)
        notebook = json.loads((BUNDLE/NOTEBOOK).read_text())
        for index, cell in enumerate(notebook['cells'][:21]):
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source']).replace(
                'torch.device("cuda" if torch.cuda.is_available() else "cpu")',
                'torch.device(REQUESTED_DEVICE)')
            exec(compile(source, f'{NOTEBOOK}:cell{index}', 'exec'), ns)
    finally:
        os.chdir(old)
    install_exact_profile_cache(ns['NeuralProfile'])
    ns['plt'].close('all')
    eos = ns.get('eos25_ext')
    if not isinstance(eos, PhysicalEOS25):
        raise ValueError('This run requires the extended IAPWS-95 EOS')
    if getattr(ns['physics'].eos25, '__self__', None) is not eos:
        raise ValueError('The residual is not connected to the IAPWS-95 table')
    if eos.fingerprint != hashlib.sha256((BUNDLE/'water25_iapws95.npz').read_bytes()).hexdigest():
        raise ValueError('Unexpected EOS table')
    if (ns['tab'].h_lo, ns['tab'].h_hi) != (eos.h_lo, eos.h_hi):
        raise ValueError('Acceptance bounds differ from the active EOS')
    if eos.h_star.device != requested:
        # An unspecified CUDA index denotes the current CUDA device.
        if not (requested.type == 'cuda' and requested.index is None and eos.h_star.is_cuda):
            raise ValueError('EOS table is on the wrong device')
    return ns


def audit_window(ns, model, seed, ntime=97):
    """Independent time samples on the original fixed 128-CV spatial operator."""
    rng = np.random.default_rng(seed)
    unit = np.r_[0., np.sort(rng.random(ntime)), 1.]
    times = model.t0 + model.dt*torch.tensor(unit, device=ns['device'], dtype=ns['dtype']).reshape(-1, 1)
    loss, parts, residuals, aux = ns['residual_stats'](ns, model, times)
    tensors = [loss, *residuals, aux['G'], aux['h'], aux['rho']]
    finite = all(bool(torch.isfinite(v).all()) for v in tensors)
    if not finite:
        return {'finite': False, 'inside_tabulated_EOS': False, 'forward_flow': False, 'boundary_flow_supported': False,
                'loss': None, 'maximum': None}
    hmin, hmax = float(aux['h'].min().detach()), float(aux['h'].max().detach())
    gmin = min(float(aux['G'].min().detach()), float(aux['Gin'].min().detach()))
    c = ns['case_fv']
    acceleration = aux['dp_terms']['convection'].detach()*c.rho_pc*c.w0**2
    return dict(finite=True, loss=float(loss.detach()), parts=parts.detach().cpu().tolist(),
                maximum=[float(v.detach().abs().max()) for v in residuals],
                hstar_min=hmin, hstar_max=hmax,
                inside_tabulated_EOS=ns['tab'].h_lo <= hmin <= hmax <= ns['tab'].h_hi,
                forward_flow=gmin > 0., min_flow_kg_s=gmin*ns['K_FLOW'],
                convective_dp_Pa=[float(acceleration.min()), float(acceleration.mean()), float(acceleration.max())],
                times=len(unit), **boundary_audit(ns, aux))


def run_training(output, duration=1848., target=1e-7, resume=False, ns=None,
                 device='cuda', initial_window=.25, max_window=8., min_window=.03125,
                 lbfgs=3000, rounds=4, lm_evals=240):
    if not (duration > 0 and target > 0 and 0 < min_window <= initial_window <= max_window):
        raise ValueError('Invalid duration, target or window bounds')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another trainer holds this output directory') from None
        return _train(output, duration, target, resume, ns, device, initial_window,
                      max_window, min_window, lbfgs, rounds, lm_evals)


def _train(output, duration, target, resume, ns, device, initial_window,
           max_window, min_window, lbfgs, rounds, lm_evals):
    checkpoint = output/'continuous_networks.pt'
    signature = physics_signature()
    if not resume and any((output/n).exists() for n in ['continuous_networks.pt', 'failed_window.pt', 'manifest.json']):
        raise ValueError('Output already contains a run; choose a new directory or explicitly resume')
    ck = None
    if resume:
        if not checkpoint.exists():
            raise ValueError('No accepted checkpoint to resume')
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert_checkpoint_physics(ck)
        if ck.get('source_signature') != signature:
            raise ValueError('Physics/runner assets changed since checkpoint creation; review before continuing')
        if ck.get('scenario') != 'cold_ramp':
            raise ValueError('Only this cold-start scenario can be resumed')
    ns = load_physics(device) if ns is None else ns
    if ns.get('PHYSICS_ID') != PHYSICS_ID or ns.get('pressure_terms') is not pressure_terms:
        raise ValueError('Cold training requires the unmodified full-momentum namespace')
    install_exact_profile_cache(ns['NeuralProfile'])
    ns['physics'].forcing = ns['forcing']
    torch.manual_seed(42)
    initial = ns['cold_profile'](ns)
    profile = ns['NeuralProfile'](initial).to(device=ns['device'], dtype=ns['dtype'])
    profile.ns = ns
    kt = ns['K_TIME']
    t, previous, windows, diagnostics = 0., None, [], []
    flow0 = initial.g*ns['K_FLOW']
    trace = np.array([[0., flow0, flow0]])
    proposed = initial_window
    if ck is not None:
        for weights, factor in zip(ck['windows'], ck['factors']):
            net = ns['SeparableMLP'](16, 2).to(device=ns['device'], dtype=ns['dtype'])
            net.load_state_dict(weights)
            profile.append_window(net, factor)
            previous = net
            windows.append(weights)
        t = sum(profile.factors)*kt
        trace = ck['trace'].numpy()
        diagnostics = ck['diagnostics']
        proposed = ck['next_window']
    manifest = dict(physics_id=PHYSICS_ID, source_signature=signature, scenario='cold_ramp',
                    momentum_flux_coefficient=1., target=target, duration=duration,
                    case='K20_N2p5', pressure_drop_Pa=120000.0, nspc_nominal=2.5, nspc_effective=2.499577888795875, inlet_enthalpy_J_kg=665626.7042, device=str(ns['device']),
                    active_friction_model=ns['case_fv'].friction_model,
                    boundary_transition=BOUNDARY_TRANSITION, boundary_model='inlet_backflow_signed_donor_v2',
                    pressure_boundary='large_plena', reversible_coefficients=[1., -1.],
                    eos_model='IAPWS-95', viscosity_model='IAPWS R12-08',
                    eos_table_sha256=ns['eos25_ext'].fingerprint,
                    eos_metadata=ns['eos25_ext'].meta,
                    kin=ns['case_fv'].kin, kout=ns['case_fv'].kout,
                    eos_hstar_bounds=[ns['tab'].h_lo,ns['tab'].h_hi],
                    time_origin='tau=0 is Churkin t=2 s', power='Excel ramp; final power held beyond the table',
                    initial_window=initial_window, max_window=max_window, min_window=min_window,
                    lbfgs=lbfgs, rounds=rounds, lm_evals=lm_evals, pid=os.getpid())
    atomic_json(output/'manifest.json', manifest)

    def state(status, **extra):
        atomic_json(output/'state.json', dict(status=status, pid=os.getpid(), updated_unix=time.time(),
                    accepted_tau_s=t, accepted_churkin_s=t+2., windows=len(windows), target_tau_s=duration,
                    physics_id=PHYSICS_ID, **extra))

    def save():
        save_physics_checkpoint(dict(windows=windows, factors=profile.factors, regime=None,
            width=16, depth=2, initial_g=initial.g, initial_q=initial.q, initial_shift=initial.shift,
            pulse=0., scenario='cold_ramp', network_kind='separable', flux_coordinates=False,
            nodal_fields=False, n_particles=ns['N_P'], source_signature=signature, boundary_transition=BOUNDARY_TRANSITION,
            trace=torch.from_numpy(trace), diagnostics=diagnostics, next_window=proposed), checkpoint)
        with (output/'trace.npz.writing').open('wb') as stream:
            np.savez_compressed(stream, trace=trace, physics_id=PHYSICS_ID)
        os.replace(output/'trace.npz.writing', output/'trace.npz')
        atomic_json(output/'diagnostics.json', diagnostics)

    save()
    state('starting')
    print(json.dumps(dict(event='start', **manifest, accepted_tau_s=t)), flush=True)
    try:
        while t < duration-1e-10:
            # Full-momentum linear tests change the stability margin already at 1500 s.
            # Enter <=1 s windows in advance; the cold trajectory's actual onset is unknown.
            cap = min(max_window, 1. if t >= 1400. else max_window)
            ds = min(proposed, cap, duration-t)
            for kink in [10., float(ns['forcing'].tau[-1])]:
                if t+1e-9 < kink < t+ds:
                    ds = kink-t
            attempt, guess = 0, previous
            while True:
                torch.manual_seed(42+len(windows))
                model = ns['WindowPINN'](profile, t/kt, ds/kt, 16, 2, guess, ns, 'separable').to(
                    device=ns['device'], dtype=ns['dtype'])
                nt = max(32, math.ceil(ds*32))
                state('optimizing', candidate_tau_end=t+ds, window_s=ds, nt=nt, attempt=attempt)
                def polish(n, m):
                    return n['lm_polish'](n, m, nt=nt, max_nfev=lm_evals)
                metrics = ns['train_window'](ns, model, nt=nt, adam=100 if not windows else 0,
                    lbfgs=lbfgs, rounds=rounds, target=target, polisher=polish if lm_evals else None)
                audit = audit_window(ns, model, seed=9173+len(windows)*17+attempt)
                accepted = (audit['finite'] and math.isfinite(metrics['loss']) and
                            max(metrics['loss'], audit['loss']) <= target and
                            audit['inside_tabulated_EOS'] and audit['boundary_flow_supported'])
                row = dict(t0=t, t1=t+ds, **metrics, fresh_audit=audit, accepted=bool(accepted), nt=nt)
                # Nonfinite failures are represented as null, not invalid JSON NaN/Infinity.
                for key in ['loss', 'seconds']:
                    if not math.isfinite(row[key]):
                        row[key] = None
                diagnostics.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
                if accepted:
                    break
                atomic_json(output/'diagnostics.json', diagnostics)
                save_physics_checkpoint(dict(correction={k:v.detach().cpu() for k,v in model.correction.state_dict().items()},
                    t0=t, dt=ds, source_signature=signature, metrics=row), output/'failed_window.pt')
                if ds/2 < min_window-1e-12:
                    state('failed', failure='Window failed physical/residual acceptance', last_attempt=row)
                    raise RuntimeError('Window failed physical/residual acceptance; accepted history preserved')
                guess = model.correction
                ds /= 2
                attempt += 1
            ts = torch.linspace(t/kt, (t+ds)/kt, max(11, math.ceil(ds/.1)+1),
                                device=ns['device'], dtype=ns['dtype']).reshape(-1, 1)
            _, _, _, aux = ns['lsfvp_residuals'](model, ts)
            new_trace = np.c_[ts.detach().cpu().numpy().ravel()*kt,
                aux['Gin'].detach().cpu().numpy()*ns['K_FLOW'], aux['Gout'].detach().cpu().numpy()*ns['K_FLOW']]
            z = torch.linspace(0, 1, 257, device=ns['device'], dtype=ns['dtype']).reshape(-1, 1)
            with torch.no_grad():
                end = torch.cat(model(z, torch.full_like(z, (t+ds)/kt))[:2], 1)
            previous = copy.deepcopy(model.correction)
            weights = {k:v.detach().cpu().clone() for k,v in model.correction.state_dict().items()}
            profile.append_window(model.correction, ds/kt)
            with torch.no_grad():
                continuity = float((profile(z)-end).abs().max())
            if continuity > 1e-12:
                raise RuntimeError('Continuous profile transfer failed; no new checkpoint committed')
            row['continuity_max'] = continuity
            windows.append(weights)
            trace = np.concatenate([trace, new_trace[1:]])
            t += ds
            loss = max(metrics['loss'], audit['loss'])
            proposed = min(max_window, ds*(1.5 if loss < .4*target else 1.))
            save()
            state('accepted', last_window=row, next_window_s=proposed)
        state('complete')
        return profile, trace, diagnostics
    except BaseException as error:
        state('stopped', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BUNDLE/'results_cold_full_momentum')
    parser.add_argument('--duration', type=float, default=1848.)
    parser.add_argument('--target', type=float, default=1e-7)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--initial-window', type=float, default=.25)
    parser.add_argument('--max-window', type=float, default=8.)
    parser.add_argument('--min-window', type=float, default=.03125)
    parser.add_argument('--lbfgs', type=int, default=3000)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--lm-evals', type=int, default=240)
    run_training(**vars(parser.parse_args()))
