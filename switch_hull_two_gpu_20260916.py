"""One-time checkpoint-preserving migration of the requested hull run."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time

ROOT = Path('/home/suchotin/pinn/Supercritical_stability_PINN')
OUT = ROOT / 'results_parametric_churkin_hull_tol1e6_20260915'
BACKUP = ROOT / 'results_parametric_churkin_hull_before_2gpu_20260916'


def read(name):
    return json.loads((OUT / name).read_text())


def command(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return ''


def wait_exit(pid, seconds):
    deadline = time.monotonic() + seconds
    while command(pid) and time.monotonic() < deadline:
        time.sleep(.5)
    return not command(pid)


def main():
    proof = json.loads((ROOT / 'two_gpu_parity_20260916.json').read_text())
    trial = json.loads((ROOT / 'two_gpu_resume_trial_20260916/run_result.json').read_text())
    assert proof['passed']
    assert trial['status'] in ('probe_rejected', 'probe_accepted')
    assert trial['last_attempt']['training_gpus'] == 2
    assert trial['last_attempt']['audits'] and trial['last_attempt']['inside_EOS']
    assert not BACKUP.exists(), 'Already migrated or backup needs inspection'
    marker = OUT / 'STOP_SUPERVISOR'
    assert not marker.exists(), 'Respect existing user stop request'
    with (OUT / '.migration.lock').open('a') as migration:
        fcntl.flock(migration, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = f'two-GPU migration {os.getpid()} {time.time()}'
        marker.write_text(owner)
        supervisor = read('supervisor_state.json').get('pid')
        if supervisor and command(supervisor):
            assert 'supervise_churkin.py' in command(supervisor) and str(OUT) in command(supervisor)
            if not wait_exit(supervisor, 15):
                os.kill(supervisor, signal.SIGTERM)
                assert wait_exit(supervisor, 5), 'Supervisor did not exit'
        old_state = read('run_state.json')
        trainer = old_state.get('pid')
        if trainer and command(trainer):
            assert 'run_resumed_robust.py' in command(trainer) and str(OUT) in command(trainer)
            os.kill(trainer, signal.SIGINT)
            if not wait_exit(trainer, 20):
                os.kill(trainer, signal.SIGTERM)
                assert wait_exit(trainer, 5), 'Training process did not exit'
        print(json.dumps(dict(stage='old_process_stopped', supervisor=supervisor, trainer=trainer)), flush=True)
        with (OUT / '.training.lock').open('a') as training, (OUT / '.supervisor.lock').open('a') as watch:
            fcntl.flock(training, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(watch, fcntl.LOCK_EX | fcntl.LOCK_NB)
            import torch
            ck = torch.load(OUT / 'family.pt', map_location='cpu', weights_only=True)
            assert ck['config']['target'] == 1e-6 and ck['elapsed'] >= 7.584262084960954 - 1e-9
            BACKUP.mkdir()
            for name in ck['network_files']:
                (BACKUP / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(OUT / name, BACKUP / name)
            for name in ['family.pt', 'counterexamples.pt', 'rejected_window.pt', 'progress.json',
                         'hull_history_audit.json', 'window_policy.json', 'resume_provenance.json',
                         'resume_config.json', 'run_state.json', 'supervisor_state.json']:
                if (OUT / name).exists():
                    shutil.copy2(OUT / name, BACKUP / name)
            rejected_status = 'none'
            if (OUT / 'rejected_window.pt').exists():
                try:
                    rejected = torch.load(OUT / 'rejected_window.pt', map_location='cpu', weights_only=True)
                    rejected_status = dict(t0=rejected['t0'], dt=rejected['dt'], matches_checkpoint=abs(rejected['t0']-ck['elapsed'])<1e-9)
                except (RuntimeError, EOFError):
                    (OUT / 'rejected_window.pt').rename(OUT / 'rejected_window_interrupted_at_migration.pt')
                    rejected_status = 'incomplete optional candidate archived; accepted checkpoint intact'
            digest = hashlib.sha256((OUT / 'family.pt').read_bytes()).hexdigest()
            assert digest == hashlib.sha256((BACKUP / 'family.pt').read_bytes()).hexdigest()
            record = dict(migrated_at=time.time(), elapsed=ck['elapsed'], accepted_windows=len(ck['network_files']),
                          checkpoint_sha256=digest, backup=str(BACKUP), previous_gpu='1', new_gpus='2,3',
                          target=ck['config']['target'], optimizer_loss_scale=ck['optimizer_loss_scale'],
                          rejected_initialization=rejected_status)
            (OUT / 'two_gpu_migration.json').write_text(json.dumps(record, indent=2))
        assert marker.read_text() == owner
        marker.unlink()
        env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   TORCHINDUCTOR_COMPILE_THREADS='1', TORCHINDUCTOR_CACHE_DIR=str(ROOT / 'two_gpu_training_compile_cache'))
        cmd = ['/home/suchotin/pinn/.venv/bin/python', '-u', str(ROOT / 'supervise_churkin.py'),
               '--output', str(OUT), '--gpu', '2,3', '--training-gpus', '2', '--duration', '1848',
               '--expected-target', '1e-6', '--training-log', 'parametric_churkin_hull_tol1e6.log',
               '--retry-delay', '5', '--poll', '10', '--reset-retries']
        with (ROOT / 'parametric_churkin_hull_tol1e6_supervisor.log').open('ab', buffering=0) as log:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record.update(supervisor_pid=process.pid, command=cmd)
        (OUT / 'two_gpu_migration.json').write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
