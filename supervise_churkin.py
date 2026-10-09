"""Detached cvh100 supervisor: adopt existing writer and resume validated checkpoints."""
import argparse,fcntl,json,os,subprocess,time
from pathlib import Path

def read_json(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}

def atomic(path,value):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--python',default='../.venv/bin/python');p.add_argument('--gpu',default='1');p.add_argument('--poll',type=float,default=30);p.add_argument('--retry-delay',type=float,default=60);p.add_argument('--max-stalled-retries',type=int,default=60);p.add_argument('--strict-retries',type=int,default=5);p.add_argument('--local-target',type=float,default=1.1e-6);p.add_argument('--local-target-step',type=float,default=.1e-6);p.add_argument('--relaxed-retries-per-level',type=int,default=5);p.add_argument('--max-local-target',type=float,default=2e-6);p.add_argument('--duration',type=float,default=1848.);p.add_argument('--reset-retries',action='store_true');p.add_argument('--expected-target',type=float);p.add_argument('--training-log',default='parametric_churkin_hull.log');p.add_argument('--training-gpus',type=int,choices=(1,2),default=1);a=p.parse_args()
 if a.strict_retries<0 or a.relaxed_retries_per_level<1 or a.local_target<=0 or a.local_target_step<=0 or a.max_local_target<a.local_target:raise ValueError('Invalid adaptive target ladder')
 root=Path(__file__).resolve().parent;os.chdir(root);
 # Preserve venv executable symlink: resolve() would select system Python.
 python=os.path.abspath(a.python)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONUNBUFFERED='1')
 subprocess.run([python,'-c',f'import torch; assert torch.cuda.device_count()>={a.training_gpus}; print("Supervisor preflight: torch and CUDA OK", flush=True)'],env=env,check=True,timeout=60)
 out=Path(a.output).resolve();assert (out/'family.pt').exists()
 with (out/'.supervisor.lock').open('a') as singleton:
  fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
  prior=read_json(out/'supervisor_state.json');restarts=prior.get('restarts',0);stalled=prior.get('stalled_retries',0);last_elapsed=prior.get('elapsed',0.)
  if a.reset_retries:stalled=0
  def status(state,**extra):
   value=dict(state=state,pid=os.getpid(),updated=time.time(),restarts=restarts,stalled_retries=stalled,elapsed=last_elapsed,**extra);atomic(out/'supervisor_state.json',value);print(json.dumps(value),flush=True)
  child=None
  while True:
   if (out/'STOP_SUPERVISOR').exists():status('stopped_by_user');return
   rs=read_json(out/'run_state.json');elapsed=rs.get('elapsed',last_elapsed)
   if elapsed>last_elapsed+1e-9:stalled=0;last_elapsed=elapsed
   # flock is the authoritative writer check, including notebook or manual runs.
   with (out/'.training.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
     status('watching_training',training_pid=rs.get('pid'));time.sleep(a.poll);continue
    fcntl.flock(lock,fcntl.LOCK_UN)
   if child is not None:
    code=child.poll()
    if code is not None and code!=0:status('child_exited',exit_code=code,training_pid=child.pid)
   result=read_json(out/'run_result.json')
   if result.get('completed') and result.get('elapsed',0)>=a.duration-1e-8:
    last_elapsed=result['elapsed'];status('complete');return
   if stalled>=a.max_stalled_retries:
    status('paused_no_progress',reason='Repeated restarts made no accepted progress; residual gate unchanged');return
   attempt=result.get('last_attempt') or {}
   local_relaxation=(stalled>=a.strict_retries and attempt.get('inside_EOS') is True and
                     isinstance(attempt.get('max_case_loss'),(int,float)))
   level=max(0,(stalled-a.strict_retries)//a.relaxed_retries_per_level)
   window_target=min(a.max_local_target,a.local_target+level*a.local_target_step) if local_relaxation else a.expected_target
   status('waiting_to_restart',mode='local_relaxation' if local_relaxation else 'strict',window_target=window_target,last_result=result)
   deadline=time.monotonic()+min(a.retry_delay*2**stalled,600.)
   while time.monotonic()<deadline:
    if (out/'STOP_SUPERVISOR').exists():status('stopped_by_user');return
    time.sleep(min(a.poll,max(.01,deadline-time.monotonic())))
   # A new manual writer may have appeared during backoff. Runner also takes flock.
   with (out/'.training.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    fcntl.flock(lock,fcntl.LOCK_UN)
   command=[python,str(root/'run_resumed_robust.py'),'--output',str(out),'--churkin-hull','--initial-window','.25','--max-window','.5','--duration',str(a.duration),'--steps','2500','--rounds','5','--max-width','288','--gpus',str(a.training_gpus)]
   if a.expected_target is not None:command.extend(['--expected-target',str(a.expected_target)])
   if local_relaxation:command.extend(['--local-target',str(window_target),'--local-target-t0',str(last_elapsed)])
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONUNBUFFERED='1')
   with (root/a.training_log).open('ab',buffering=0) as log:
    child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   restarts+=1;stalled+=1;status('restarted',mode='local_relaxation' if local_relaxation else 'strict',window_target=window_target,training_pid=child.pid)
   time.sleep(max(a.poll,2.))

if __name__=='__main__':main()
