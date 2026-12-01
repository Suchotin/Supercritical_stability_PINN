"""Launch exactly the two verified isolated continuations; never use GPU 2."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def write(path,value):
    tmp=path.with_name(path.name+'.writing');tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,path)


def main():
    with (HERE/'.launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (HERE/'launches.json').exists(),'Already launched; inspect current state'
        jobs=json.loads((HERE/'jobs.json').read_text());assert len(jobs)==2
        provenance=json.loads((HERE/'runtime_provenance.json').read_text())
        for name,sha in provenance['current_hashes'].items():
            assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha,name
        for job in jobs:
            bundle=Path(job['bundle']);v=json.loads((bundle/'verification.json').read_text())
            assert v['passed'] and v['physics_id']==job['physics_id'] and job['gpu']==3
            assert not Path(job['output']).exists() and not (bundle/'launch.json').exists()
        cpu_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        for job in jobs:
            subprocess.run([sys.executable,str(HERE/'initialize.py'),'--bundle',job['bundle']],env=cpu_env,check=True)
        records=[];write(HERE/'launches.json',dict(status='starting',runs=records))
        for job in jobs:
            bundle=Path(job['bundle']);env=os.environ.copy()
            for key in list(env):
                if key.startswith(('K20_','SMALL_K_','COMPLETION_')):del env[key]
            env.update(CUDA_VISIBLE_DEVICES='3',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                       PYTHONUNBUFFERED='1',MPLCONFIGDIR='/tmp/pinn_backflow_mpl',V13_NNCG_SECONDS='180')
            command=[sys.executable,'-u',str(HERE/'friction_nncg_20261002/run_nncg.py'),
                '--bundle',str(bundle),'--output',job['output'],'--duration',str(job['duration']),
                '--target',str(job['target']),'--attempts','5','--device','cuda']
            log=bundle/'continuation.log'
            with log.open('xb') as stream:
                proc=subprocess.Popen(command,cwd=bundle,env=env,stdin=subprocess.DEVNULL,
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            record=dict(case=job['case'],variant='blasius',pid=proc.pid,physical_gpu=3,
                command=command,log=str(log),output=job['output'],parent_output=job['parent_output'],
                started_unix=time.time(),status='starting',resumed_from_churkin_s=job['inherited_churkin_s'],
                boundary_model='inlet_backflow_signed_donor_v2',target=job['target'])
            write(bundle/'launch.json',record);records.append(record)
            write(HERE/'launches.json',dict(status='starting',runs=records))
            print(json.dumps(record),flush=True)
        write(HERE/'launches.json',dict(status='launched',runs=records,finished_unix=time.time()))


if __name__=='__main__':main()
