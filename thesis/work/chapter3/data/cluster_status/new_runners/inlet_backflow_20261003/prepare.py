"""Create two isolated, provenance-preserving inlet-backflow continuations."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time

ROOT = Path('/home/suchotin/pinn/Supercritical_stability_PINN')
HERE = Path(__file__).resolve().parent
SPECS = [
    ('K20_N2p0', 'cold_plenum_iapws95_20260929', 'results_cold_plena_eos95', 1848.),
    ('K20_N2p5', 'churkin_matrix_20260929/K20_N2p5/blasius', 'results', 1466.600075),
]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=2)+'\n')


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def physics_hash(p):
    raw = p.read_bytes()
    if p.suffix == '.ipynb':
        raw = json.dumps([''.join(c['source']) for c in json.loads(raw)['cells'][:21]
                          if c['cell_type'] == 'code']).encode()
    return hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--revise',action='store_true');a=p.parse_args()
    assert not (HERE/'launches.json').exists(), 'Never revise launched runs'
    assert a.revise or not (HERE/'jobs.json').exists(), 'Prepared already; inspect instead of overwriting'
    runtime = ['friction_nncg_20261002/run_nncg.py', 'friction_nncg_20261002/nncg_polish.py',
               'friction_nncg_20261002/v13_nncg.py', 'training_resume_20260929/resume_policy.py',
               'adaptive_acceptance_20260930/run_adaptive.py', 'adaptive_acceptance_20260930/adaptive_gate.py']
    hashes = {}
    for name in runtime:
        dest = HERE/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)
        hashes[name] = digest(dest)
    gate = HERE/'adaptive_acceptance_20260930/adaptive_gate.py'
    gate.write_text(replace_once(gate.read_text(), "['finite', 'inside_tabulated_EOS', 'forward_flow']",
                                 "['finite', 'inside_tabulated_EOS', 'boundary_flow_supported']"))
    jobs = []
    for case, relative, output_name, duration in SPECS:
        parent, bundle = ROOT/relative, HERE/case/'blasius'
        source = parent/output_name
        launch = json.loads((parent/'launch.json').read_text())
        stat = Path(f'/proc/{launch["pid"]}/stat')
        assert not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z'
        manifest = json.loads((source/'manifest.json').read_text())
        state = json.loads((source/'state.json').read_text())
        assert state['status'] == 'stopped'
        assert json.loads((source/'acceptance_policy.json').read_text())['physical_failure'] == 'forward_flow'
        assert not (bundle/'results').exists() and not (bundle/'launch.json').exists()
        bundle.mkdir(parents=True,exist_ok=a.revise)
        if (bundle/'verification.json').exists():
            shutil.copy2(bundle/'verification.json',bundle/'verification_before_v2.json')
            (bundle/'verification.json').unlink()
        for name, sha in manifest['source_signature'].items():
            assert physics_hash(parent/name) == sha, name
            shutil.copy2(parent/name, bundle/name)
        seed = bundle/'parent_checkpoint';seed.mkdir(exist_ok=a.revise)
        for name in ['continuous_networks.pt', 'failed_window.pt', 'trace.npz', 'diagnostics.json',
                     'state.json', 'manifest.json', 'acceptance_policy.json', 'training_policy.json']:
            if (source/name).exists():
                shutil.copy2(source/name, seed/name)
                assert digest(source/name) == digest(seed/name)
        shutil.copy2(parent/'full_momentum.py', seed/'parent_full_momentum.py')
        old_id = manifest['physics_id'];new_id = old_id+'_inlet_backflow_v2_signed_donor'
        full = bundle/'full_momentum.py'
        s = full.read_text().replace(old_id, new_id)
        s = replace_once(s, '    terms = {',
            '    # Boundary fluid comes from the reservoir on inflow and cell 0 on outflow.\n'
            '    rho_in = torch.where(gin >= 0, torch.as_tensor(rho_in, device=gin.device, dtype=gin.dtype), rho[:, 0])\n'
            '    terms = {')
        s = s.replace('This boundary convention is validated for forward flow only.',
            'Candidate inlet-backflow extension: donor density, signed irreversible loss;\n'
            'K_reverse=K_forward is an explicit assumption, not a recovered TEMPA input.\n'
            'Outlet backflow requires a downstream reservoir state and is rejected.\n'
            'Reverse internal flow uses conservative signed donor flux splitting.')
        start=s.index('def transport_face_fluxes(');end=s.index('\n\ndef assert_checkpoint_physics',start)
        s=s[:start]+(HERE/'signed_transport.py').read_text().rstrip()+s[end:]
        s += '\n\n'+(HERE/'boundary_audit.py').read_text()
        full.write_text(s)
        core = bundle/'run_cold.py';s = core.read_text()
        s = replace_once(s, 'from physical_eos import PhysicalEOS25',
            'from physical_eos import PhysicalEOS25\nfrom full_momentum import boundary_audit')
        s = replace_once(s, 'def physics_signature():',
            'BOUNDARY_TRANSITION = json.loads((BUNDLE/"boundary_transition.json").read_text())\n\n\ndef physics_signature():')
        s = replace_once(s, "    result = {}\n", "    names.append('boundary_config.json')\n    result = {}\n")
        s = replace_once(s, "'forward_flow': False,", "'forward_flow': False, 'boundary_flow_supported': False,")
        s = replace_once(s, '                times=len(unit))',
            '                times=len(unit), **boundary_audit(ns, aux))')
        s = replace_once(s, "audit['inside_tabulated_EOS'] and audit['forward_flow']",
            "audit['inside_tabulated_EOS'] and audit['boundary_flow_supported']")
        s = replace_once(s, '                    pressure_boundary=\'large_plena\',',
            "                    boundary_transition=BOUNDARY_TRANSITION, boundary_model='inlet_backflow_signed_donor_v2',\n"
            "                    pressure_boundary='large_plena',")
        s = replace_once(s, 'n_particles=ns[\'N_P\'], source_signature=signature,',
            "n_particles=ns['N_P'], source_signature=signature, boundary_transition=BOUNDARY_TRANSITION,")
        core.write_text(s)
        transition = dict(parent_output=str(source), parent_physics_id=old_id, physics_id=new_id,
            parent_source_signature=manifest['source_signature'],
            parent_checkpoint_sha256=digest(seed/'continuous_networks.pt'),
            parent_failed_sha256=digest(seed/'failed_window.pt'),
            parent_trace_sha256=digest(seed/'trace.npz'),
            inherited_churkin_s=state['accepted_churkin_s'], inherited_windows=state['windows'],
            method='Exact inherited neural prefix; new operator equals parent for supported forward flow',
            created_unix=time.time())
        write(bundle/'boundary_transition.json', transition)
        write(bundle/'boundary_config.json', dict(
            model='inlet_backflow_signed_donor_v2',
            inlet_density='reservoir if Gin>=0; first CV if Gin<0',
            inlet_enthalpy_flux='Gin*h_reservoir if Gin>=0; Gin*h_first_CV if Gin<0 (already present)',
            reversible_coefficients=[1., -1.],
            irreversible_reverse_coefficient='same K at the same physical boundary; explicit diagnostic assumption',
            outlet_backflow='unsupported: no downstream reservoir enthalpy is specified',
            internal_transport='G_L^+ + G_R^- and (Gh)_L^+ + (Gh)_R^- at reverse donor faces; exact legacy when both donors nonnegative',
            architecture='unchanged continuous causal separable MLP; inherited history frozen'))
        jobs.append(dict(case=case, variant='blasius', bundle=str(bundle), output=str(bundle/'results'),
                         parent_output=str(source), duration=duration, gpu=3,
                         target=json.loads((seed/'acceptance_policy.json').read_text())['current_target'],
                         physics_id=new_id, inherited_churkin_s=state['accepted_churkin_s']))
    write(HERE/'runtime_provenance.json', dict(parent_hashes=hashes,
        current_hashes={n:digest(HERE/n) for n in runtime},
        only_runtime_change='adaptive physical gate: forward_flow -> boundary_flow_supported'))
    write(HERE/'jobs.json', jobs)
    print(json.dumps(jobs, indent=2))


if __name__ == '__main__':
    main()
