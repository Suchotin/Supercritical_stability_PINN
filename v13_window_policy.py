"""Window growth only after two clean accepts; rejection halves the interval."""
import math

def clean(record,records):
 return (record.get('accepted',False) and record.get('optimizer_steps',10**9)<=2500
         and len(record.get('audits',[]))==1
         and not any(not r.get('accepted',False) and abs(r.get('t0',-1)-record['t0'])<1e-9 for r in records))

def next_window(elapsed,last_dt,records):
 accepted=[r for r in records if r.get('accepted')]
 last=accepted[-2:]
 grow=(len(last)==2 and all(clean(r,records) for r in last)
       and abs((last[0]['t1']-last[0]['t0'])-(last[1]['t1']-last[1]['t0']))<1e-8)
 cap=1. if elapsed<10.-1e-10 else 2.
 # Four seconds becomes available only after two clean windows near two seconds.
 if elapsed>=10 and any(all(clean(r,records) and r['t1']-r['t0']>=1.99 for r in accepted[i:i+2]) for i in range(len(accepted)-1)):cap=4.
 recent_failure=any(not r.get('accepted',False) and len(accepted)>=2 and r.get('t0',-1)>=accepted[-2]['t0']-1e-9 for r in records)
 return min(cap,last_dt*(1.5 if grow and not recent_failure else 1.))

def fallback(dt):return max(.025,dt/2)
def time_counts(dt,minimum):return max(minimum,math.ceil(dt/.025)+1),max(29,math.ceil(dt/.05))
