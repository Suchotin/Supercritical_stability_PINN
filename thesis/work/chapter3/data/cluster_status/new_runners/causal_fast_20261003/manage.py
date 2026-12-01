"""Inventory, reversible deployment, and lightweight status for all 20 runs."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ORDER=['K02_N1p5','K05_N1p5','K10_N1p5','K20_N0p5','K20_N1p0','K20_N1p5','K20_N2p0','K20_N2p5']


def read(p):return json.loads(Path(p).read_text())


def write(p,data):
    p=Path(p);q=p.with_name(p.name+'.writing');q.write_text(json.dumps(data,indent=2)+'\n');q.replace(p)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def alive(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().rsplit(')',1)[1].split()[0]!='Z'


def inventory():
    rows=[]
    for case in ORDER:
        for variant in ['blasius','kirillov']:
            if case=='K20_N2p0':
                rel='cold_plenum_iapws95_20260929' if variant=='blasius' else 'cold_kirillov74_iapws95_20260929'
                out='results_cold_plena_eos95' if variant=='blasius' else 'results_cold_kirillov74'
                bundle=ROOT/rel
            else:
                bundle=ROOT/'churkin_matrix_20260929'/case/variant;out='results'
            state=read(bundle/out/'state.json')
            rows.append(dict(case=case,variant=variant,grid=128,bundle=str(bundle),old_output=str(bundle/out),
                             duration=state['target_tau_s']))
    for job in read(ROOT/'grid61_cold_20261003/jobs.json'):
        rows.append(dict(case=job['case'],variant=job['variant'],grid=61,bundle=job['bundle'],
                         old_output=job['output'],duration=job['duration']))
    for i,row in enumerate(rows):
        row.update(key=f'{row["grid"]}_{row["case"]}_{row["variant"]}',gpu=[3,0,1][i%3])
        row['output']=str(HERE/'runs'/row['key'])
        row['old_launch']=read(Path(row['bundle'])/'launch.json')
    return rows


def deploy():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    assert not (HERE/'deployment.json').exists(), 'Inspect the existing operation before retrying'
    assert shutil.disk_usage(ROOT).free>4*1024**3
    # Both friction laws must pass independent residual and C1 consistency checks.
    for name in ['K20_N1p5_kirillov','K20_N2p0_blasius']:
        v=read(HERE/'probes'/name/'verification.json');assert v['passed'] and v['hvp_fd_relative']<.02
        assert read(HERE/'probes'/name/'restart_test.json')['passed']
    rows=inventory();assert len(rows)==20
    for row in rows:
        launch=row['old_launch'];pid=launch['pid'];output=Path(row['old_output'])
        assert (output/'continuous_networks.pt').exists()
        assert not Path(row['output']).exists()
        if alive(pid):
            actual=[a.decode() for a in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if a]
            assert actual==launch['command'],(pid,actual)
            assert actual[actual.index('--output')+1]==str(output)
            env=dict(x.split('=',1) for x in Path(f'/proc/{pid}/environ').read_text().split('\0') if '=' in x)
            assert env.get('CUDA_VISIBLE_DEVICES') in ['0','1','3']
    report=dict(status='preflight',started_unix=time.time(),runs=rows)
    frozen=set()
    try:
        for row in rows:
            pid=row['old_launch']['pid'];out=Path(row['old_output']);stop=alive(pid)
            deadline=time.monotonic()+45
            while True:
                if stop:
                    os.kill(pid,signal.SIGSTOP);frozen.add(pid)
                    for _ in range(200):
                        st=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
                        if st=='T':break
                        time.sleep(.01)
                    assert st=='T'
                ck=torch.load(out/'continuous_networks.pt',map_location='cpu',weights_only=True)
                state=read(out/'state.json')
                trace=np.load(out/'trace.npz',allow_pickle=False)['trace']
                coherent=(len(ck['windows'])==state['windows'] and np.array_equal(trace,ck['trace'].numpy())
                           and abs(float(trace[-1,0])+2-state['accepted_churkin_s'])<1e-7)
                if coherent:
                    assert ck['n_particles']==row['grid']
                    row.update(source_end_churkin_s=float(trace[-1,0])+2,source_windows=len(ck['windows']),
                               source_physics_id=ck['physics_id'],source_sha256=digest(out/'continuous_networks.pt'))
                    del ck,trace;break
                if not stop:raise RuntimeError('Stopped source checkpoint is incoherent')
                os.kill(pid,signal.SIGCONT);frozen.remove(pid)
                if time.monotonic()>deadline:raise RuntimeError('No coherent frozen checkpoint')
                time.sleep(.1)
        for row in rows:
            old=Path(row['old_output']);new=Path(row['output']);new.mkdir(parents=True)
            backup=new/'legacy_snapshot';backup.mkdir()
            for name in ['continuous_networks.pt','state.json','trace.npz','manifest.json',
                         'acceptance_policy.json','training_policy.json','diagnostics.json','failed_window.pt']:
                if (old/name).exists():shutil.copy2(old/name,backup/name)
            assert digest(backup/'continuous_networks.pt')==row['source_sha256']
            write(backup/'launch.json',row['old_launch'])
            # One immutable source shared with its backup using a filesystem hard link.
            os.link(backup/'continuous_networks.pt',new/'source.pt')
            shutil.copy2(backup/'acceptance_policy.json',new/'source_acceptance_policy.json')
            row['source']=str(backup/'continuous_networks.pt')
        report['status']='snapshots_complete';write(HERE/'deployment.json',report)
        for row in rows:
            pid=row['old_launch']['pid']
            if pid in frozen:
                os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);frozen.remove(pid)
        deadline=time.monotonic()+45
        while any(alive(r['old_launch']['pid']) for r in rows):
            assert time.monotonic()<deadline,'Old trainer did not exit; no duplicate launch'
            time.sleep(.1)
        for row in rows:
            with (Path(row['old_output'])/'.training.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert digest(Path(row['old_output'])/'continuous_networks.pt')==row['source_sha256']
        report['status']='launching';write(HERE/'deployment.json',report)
        for row in rows:
            out=Path(row['output']);log=out/'training.log';env=os.environ.copy()
            for k in list(env):
                if k.startswith(('SMALL_K_','K20_','COMPLETION_')):del env[k]
            env.update(CUDA_VISIBLE_DEVICES=str(row['gpu']),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                       PYTHONUNBUFFERED='1',MPLCONFIGDIR='/tmp/pinn_causal_fast')
            command=['/home/suchotin/pinn/.venv/bin/python','-u',str(HERE/'run_fast.py'),
                '--bundle',row['bundle'],'--source',row['source'],'--output',str(out),
                '--duration',str(row['duration'])]
            with log.open('xb') as f:
                p=subprocess.Popen(command,cwd=row['bundle'],env=env,stdin=subprocess.DEVNULL,
                                   stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            launch=dict(pid=p.pid,command=command,physical_gpu=row['gpu'],log=str(log),output=str(out),
                        started_unix=time.time(),resumed_from_churkin_s=row['source_end_churkin_s'])
            row['launch']=launch;write(out/'launch.json',launch)
            # Preserve old launch as historical data; status follows this explicit registry.
            write(Path(row['old_output'])/'superseded_by.json',dict(output=str(out),launch=launch,
                  reason='User requested C1 and bounded optimizer on GPUs 0,1,3',deployment=str(HERE/'deployment.json')))
            write(HERE/'deployment.json',report)
            print(json.dumps(dict(key=row['key'],gpu=row['gpu'],pid=p.pid,from_s=row['source_end_churkin_s'])),flush=True)
        report.update(status='launched',finished_unix=time.time());write(HERE/'deployment.json',report)
        write(ROOT/'active_causal_runs.json',dict(version='causal-fast-c1-archive-v1',deployment=str(HERE/'deployment.json'),
                                                jobs=rows))
    finally:
        for pid in frozen:
            if alive(pid):os.kill(pid,signal.SIGCONT)


def status(as_json=False):
    d=read(HERE/'deployment.json');result=[]
    for row in d['runs']:
        out=Path(row['output']);launch=read(out/'launch.json') if (out/'launch.json').exists() else {}
        s=read(out/'state.json') if (out/'state.json').exists() else {}
        optimizer=read(out/'optimizer_status.json') if (out/'optimizer_status.json').exists() else {}
        result.append(dict(key=row['key'],gpu=launch.get('physical_gpu',row['gpu']),pid=launch.get('pid'),
            alive=alive(launch.get('pid',-1)),status=s.get('status','starting'),
            accepted_churkin_s=s.get('accepted_churkin_s',row['source_end_churkin_s']),
            gain_s=s.get('accepted_churkin_s',row['source_end_churkin_s'])-row['source_end_churkin_s'],
            target_churkin_s=row['duration']+2,new_windows=s.get('new_windows',0),
            window_s=s.get('window_s',s.get('next_window_s')),gate=s.get('acceptance_target'),
            physical_failure=s.get('physical_failure'),error=s.get('error'),optimizer=optimizer,
            output=str(out),log=launch.get('log')))
    if as_json:print(json.dumps(dict(captured_unix=time.time(),runs=result),indent=2));return
    print(time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    print('Run                         GPU  Churkin s     Gain s    Windows   Gate       State')
    for r in result:
        gate='-' if r['gate'] is None else f'{r["gate"]:.1e}'
        print(f'{r["key"]:28s} {r["gpu"]} {r["accepted_churkin_s"]:11.4f} {r["gain_s"]:10.4f} {r["new_windows"]:7d} {gate:>10s}  {r["status"]} {"" if r["alive"] else "(no process)"}')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['plan','deploy','status']);p.add_argument('--json',action='store_true');a=p.parse_args()
    if a.command=='plan':print(json.dumps(inventory(),indent=2))
    elif a.command=='deploy':deploy()
    else:status(a.json)
