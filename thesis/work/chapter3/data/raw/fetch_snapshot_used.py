"""Run on cvh100; emit a consistent accepted-trace archive to stdout."""
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile
import time

import numpy as np

ROOT = Path('/home/suchotin/pinn/Supercritical_stability_PINN')


def main():
    jobs = [dict(case_id='K20_N2p0', variant='blasius', kout=20,
                 nspc_nominal=2.0, bundle='cold_plenum_iapws95_20260929',
                 output='results_cold_plena_eos95'),
            dict(case_id='K20_N2p0', variant='kirillov', kout=20,
                 nspc_nominal=2.0, bundle='cold_kirillov74_iapws95_20260929',
                 output='results_cold_kirillov74')]
    for job in json.loads((ROOT/'churkin_matrix_20260929/jobs.json').read_text()):
        jobs.append(dict(job, bundle='churkin_matrix_20260929/'+job['bundle'], output='results'))
    index = dict(captured_unix=time.time(), runs=[])
    rollback = json.loads((ROOT/'completion_push_20261002/rollback.json').read_text())
    assert rollback['status'] == 'complete'
    restored = {(r['case'], r['variant']): r for r in rollback['runs']}
    earlier_file = ROOT/'kirillov_restore_20261003/rollback.json'
    if earlier_file.exists():
        earlier = json.loads(earlier_file.read_text())
        assert earlier['status'] == 'complete'
        restored.update({(r['case'], r['variant']): r for r in earlier['runs']})
        index['earlier_kirillov_rollback'] = str(earlier_file)
    all_file = ROOT/'acceleration_restore_all_20261003/rollback.json'
    if all_file.exists():
        all_report = json.loads(all_file.read_text())
        assert all_report['status'] == 'complete'
        restored.update({(r['case'], r['variant']): r for r in all_report['runs']})
        index['all_runs_acceleration_rollback'] = str(all_file)
    index['rollback_verified'] = True
    payloads = {}
    recovery_file = ROOT/'completion_push_20261002/physical_recoveries.json'
    recoveries = {(r['case'], r['variant']): r
                  for r in json.loads(recovery_file.read_text())} if recovery_file.exists() and not (ROOT/'completion_push_20261002/rollback.json').exists() else {}
    for job in jobs:
        recovery = recoveries.get((job['case_id'], job['variant']))
        folder = Path(recovery['output']) if recovery else ROOT/job['bundle']/job['output']
        for attempt in range(20):
            s1 = json.loads((folder/'state.json').read_text())
            trace_bytes = (folder/'trace.npz').read_bytes()
            diagnostics = json.loads((folder/'diagnostics.json').read_text())
            s2 = json.loads((folder/'state.json').read_text())
            with np.load(io.BytesIO(trace_bytes), allow_pickle=False) as data:
                trace = data['trace']
                physics_id = str(data['physics_id'])
            accepted = [row for row in diagnostics if row.get('accepted')
                        and row['t1'] <= trace[-1, 0]+1e-7]
            if (s1['windows'] == s2['windows'] and len(accepted) == s2['windows'] and
                    abs(trace[-1, 0]-s2['accepted_tau_s']) < 1e-7):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f'Could not obtain consistent snapshot: {job["case_id"]}')
        manifest = json.loads((folder/'manifest.json').read_text())
        original = restored.get((job['case_id'], job['variant']))
        if original:
            backup_bytes = (Path(original['backup'])/'trace.npz').read_bytes()
            assert hashlib.sha256(backup_bytes).hexdigest() == original['backup_hashes']['trace.npz']
            with np.load(io.BytesIO(backup_bytes), allow_pickle=False) as old:
                previous = old['trace']
                assert len(trace) >= len(previous)
                assert np.allclose(trace[:len(previous), 0], previous[:, 0], rtol=0, atol=1e-9)
                assert np.allclose(trace[:len(previous), 1:], previous[:, 1:], rtol=0, atol=1e-14)
        assert physics_id == s2['physics_id'] == manifest['physics_id']
        assert trace.ndim == 2 and trace.shape[1] == 3
        assert np.isfinite(trace).all() and np.all(np.diff(trace[:, 0]) > 0)
        assert abs(trace[0, 0]) < 1e-12
        launch = recovery if recovery else json.loads((ROOT/job['bundle']/'launch.json').read_text())
        stat = Path(f'/proc/{launch["pid"]}/stat')
        alive = stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
        xlsx = [name for name in manifest['source_signature'] if name.endswith('.xlsx')]
        assert len(xlsx) == 1
        prefix = f'{job["case_id"]}/{job["variant"]}'
        policy = json.loads((folder/'acceptance_policy.json').read_text())
        assert len(accepted) == s2['windows']
        quality = [dict(t0=row['t0']+2., t1=row['t1']+2.,
                        checked_loss=max(row['loss'], row['fresh_audit']['loss']),
                        target=row.get('acceptance_target', manifest.get('target')))
                   for row in accepted]
        payloads[prefix+'/trace.npz'] = trace_bytes
        for name, value in [('state.json', s2), ('manifest.json', manifest), ('launch.json', launch),
                            ('acceptance_policy.json', policy), ('quality.json', quality)]:
            payloads[prefix+'/'+name] = (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode()
        index['runs'].append(dict(job, accepted_churkin_s=float(trace[-1, 0]+2),
                                 actual_output=str(folder), separate_recovery=recovery is not None,
                                 recovery_start_churkin_s=recovery['recovery_start_churkin_s'] if recovery else None,
                                 windows=s2['windows'], state=s2['status'], alive=alive,
                                 xlsx=xlsx[0], xlsx_sha256=manifest['source_signature'][xlsx[0]],
                                 current_target=policy['current_target'],
                                 resumed_from_churkin_s=launch['resumed_from_churkin_s'],
                                 gained_seconds=float(trace[-1, 0]+2)-launch['resumed_from_churkin_s'],
                                 target_churkin_s=s2['target_tau_s']+2,
                                 runner=launch['command'][2],
                                 log=launch['log'], pid=launch['pid'],
                                 max_checked_loss=max(x['checked_loss'] for x in quality),
                                 physical_failure=policy.get('physical_failure'),
                                 trace_sha256=hashlib.sha256(trace_bytes).hexdigest()))
    index['finished_unix'] = time.time()
    payloads['index.json'] = (json.dumps(index, ensure_ascii=False, indent=2)+'\n').encode()
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
        for name, data in payloads.items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mtime = int(index['captured_unix'])
            archive.addfile(item, io.BytesIO(data))


if __name__ == '__main__':
    main()
