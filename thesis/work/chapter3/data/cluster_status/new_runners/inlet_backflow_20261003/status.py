"""Read-only status for isolated backflow continuations; no torch or GPU use."""
from pathlib import Path
import json
import time

HERE=Path(__file__).resolve().parent


def main():
    rows=[]
    for job in json.loads((HERE/'jobs.json').read_text()):
        bundle=Path(job['bundle']);out=Path(job['output'])
        launch=json.loads((bundle/'launch.json').read_text())
        state=json.loads((out/'state.json').read_text())
        policy=json.loads((out/'acceptance_policy.json').read_text())
        diag=json.loads((out/'diagnostics.json').read_text())
        after=[d for d in diag if d['t0']+2 >= job['inherited_churkin_s']-1e-8]
        accepted=[d for d in after if d.get('accepted') and d['t1']+2 <= state['accepted_churkin_s']+1e-7]
        last=accepted[-1] if accepted else None
        last_audit=last['fresh_audit'] if last else {}
        proc=Path(f'/proc/{launch["pid"]}/stat')
        alive=proc.exists() and proc.read_text().rsplit(')',1)[1].split()[0]!='Z'
        row=dict(case=job['case'],pid=launch['pid'],gpu=launch['physical_gpu'],alive=alive,
            status=state['status'],accepted_churkin_s=state['accepted_churkin_s'],
            inherited_churkin_s=job['inherited_churkin_s'],new_windows=len(accepted),
            gate=policy['current_target'],physical_failure=policy.get('physical_failure'),
            last_checked_loss=max(last['loss'],last_audit['loss']) if last else None,
            min_new_inlet_flow_kg_s=min(d['fresh_audit']['min_inlet_flow_kg_s'] for d in accepted) if accepted else None,
            accepted_reverse_windows=sum(bool(d['fresh_audit'].get('inlet_backflow')) for d in accepted),
            last_boundary_rejection_reasons=after[-1]['fresh_audit'].get('boundary_rejection_reasons') if after else None,
            error=state.get('error'))
        rows.append(row)
    print(json.dumps(dict(captured_unix=time.time(),runs=rows),indent=2))


if __name__=='__main__':main()
