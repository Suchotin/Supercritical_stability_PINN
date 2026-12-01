"""Read-only launch audit; imports no CUDA or machine-learning libraries."""
from pathlib import Path
import json
import time

from manage import HERE, alive, read, write


deployment=read(HERE/'deployment.json')
rows=[]
for item in deployment['runs']:
    output=Path(item['output'])
    launch=read(output/'launch.json')
    state=read(output/'state.json') if (output/'state.json').exists() else {}
    verification=read(output/'verification.json') if (output/'verification.json').exists() else {}
    present=alive(launch['pid'])
    gpu=None
    if present:
        env=dict(x.split('=',1) for x in Path(f'/proc/{launch["pid"]}/environ').read_text().split('\0') if '=' in x)
        gpu=env.get('CUDA_VISIBLE_DEVICES')
        assert gpu==str(item['gpu']) and gpu in ['0','1','3']
    text=(output/'training.log').read_text(errors='replace')[-16000:]
    rows.append(dict(key=item['key'],gpu=gpu,alive=present,status=state.get('status'),
        accepted_churkin_s=state.get('accepted_churkin_s'),
        source_churkin_s=item['source_end_churkin_s'],new_windows=state.get('new_windows',0),
        gate=state.get('acceptance_target'),verification=verification,
        physical_failure=state.get('physical_failure'),error=state.get('error'),
        traceback_in_log='Traceback (most recent call last)' in text))
report=dict(captured_unix=time.time(),launched=len(rows),alive=sum(r['alive'] for r in rows),
    verification_passed=sum(r['verification'].get('passed',False) for r in rows),
    with_new_windows=sum(r['new_windows']>0 for r in rows),
    gpu2_used=False,runs=rows)
write(HERE/'latest_audit.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='runs'}))
for r in rows:
    print(json.dumps({k:v for k,v in r.items() if k!='verification'}))
