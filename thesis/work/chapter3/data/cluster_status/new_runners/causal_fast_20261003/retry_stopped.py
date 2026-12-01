"""One controlled retry for the two pre-existing near-zero-flow cases."""
from pathlib import Path
import os
import subprocess
import time

from manage import HERE, ROOT, alive, read, write


deployment=read(HERE/'deployment.json')
report=[]
for item in deployment['runs']:
    if item['key'] not in ['128_K20_N2p0_blasius','128_K20_N2p5_blasius']:
        continue
    out=Path(item['output']);old=read(out/'launch.json');state=read(out/'state.json')
    assert not alive(old['pid']) and state['status']=='physical_failure'
    assert state['physical_failure']=='forward_flow'
    assert old['physical_gpu'] in [0,1,3]
    assert '--min-window' not in old['command'], 'This bounded retry already ran'
    stamp=time.strftime('%Y%m%d_%H%M%S')
    write(out/f'launch_before_retry_{stamp}.json',old)
    write(out/f'state_before_retry_{stamp}.json',state)
    command=old['command']+['--min-window','0.001953125']
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(old['physical_gpu']),OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2',MPLCONFIGDIR='/tmp/pinn_causal_fast')
    with Path(old['log']).open('ab') as f:
        f.write(b'\nBounded retry: test smaller windows; all physical gates unchanged.\n')
        process=subprocess.Popen(command,cwd=item['bundle'],env=env,stdin=subprocess.DEVNULL,
                                 stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    new=dict(old,pid=process.pid,command=command,previous_pid=old['pid'],started_unix=time.time(),
             min_window=.001953125,resumed_from_churkin_s=state['accepted_churkin_s'])
    write(out/'launch.json',new);item['launch']=new
    write(Path(item['old_output'])/'superseded_by.json',dict(output=str(out),launch=new,
          deployment=str(HERE/'deployment.json')))
    report.append(dict(key=item['key'],pid=process.pid,gpu=old['physical_gpu'],
                       accepted_churkin_s=state['accepted_churkin_s']))
write(HERE/'deployment.json',deployment)
write(ROOT/'active_causal_runs.json',dict(version='causal-fast-c1-archive-v1',
      deployment=str(HERE/'deployment.json'),jobs=deployment['runs']))
write(HERE/'bounded_retry.json',report)
print(report)
