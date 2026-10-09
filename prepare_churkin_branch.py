"""Clone frozen history, independently audit it, permit continuation only on pass."""
import argparse,hashlib,json,shutil,time
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics

def main():
 a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--output',required=True);args=a.parse_args()
 torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
 src=Path(args.source);out=Path(args.output);out.mkdir(exist_ok=False);(out/'networks').mkdir()
 domain=Domain();ph=Physics(device='cuda',domain=domain);f,ck=mixed.load_family(ph,src/'family.pt')
 assert ck['config']['target']==1e-7
 for name in ck['network_files']:
  source=(src/name).resolve();assert source.is_relative_to(src.resolve())
  shutil.copy2(source,out/name)
  assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256((out/name).read_bytes()).digest()
 (out/'source_manifest.pt').write_bytes((src/'family.pt').read_bytes())
 ck['parameter_domain']={'type':'churkin_convex_hull','sha256':domain.digest,'spec':domain.spec}
 ck['source_manifest_sha256']=hashlib.sha256((src/'family.pt').read_bytes()).hexdigest();ck['source']=str(src.resolve())
 ck['records']=[r for r in ck['records'] if r.get('accepted')]
 ck['domain_start_elapsed']=f.elapsed
 mixed.save_family(f,ck,out)
 p=domain.sample(ph,13105,7819211,18);s=torch.cat([ph.z.new_zeros(1),(torch.arange(29,device='cuda')+.371)/29,ph.z.new_ones(1)])
 reports=[dict(window=i,max_case_loss=0.,inside_EOS=True) for i in range(len(f.nets))]
 began=time.time()
 with torch.no_grad():
  for pp in p.split(512):
   base=ph.initial(ph.zg,pp);_,dp,rho=ph.cold(pp);pn=ph.normalize(pp);start=0.
   for i,(net,ds) in enumerate(zip(f.nets,f.dts)):
    ctx=ph.context(base,pp);delta,dd=net.grid(ph.zg,s,pn,ctx);exp=ph.z.new_tensor([1.,2. if i==0 else 1.]);ss=s[None,:,None,None]
    y=base[:,None]+ds*ss**exp*delta;yt=exp*ss**(exp-1)*delta+ss**exp*dd
    q=ph.power((start+ds*s)*ph.c['K_TIME'],pp)*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']
    parts=ph.residual(y,yt,pp,q,dp,rho);loss=c.case_loss(parts)
    value=float(loss.max()) if bool(torch.isfinite(loss).all()) else float('inf')
    reports[i]['max_case_loss']=max(reports[i]['max_case_loss'],value)
    reports[i]['inside_EOS'] &= bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
    base=base+ds*net.terminal(ph.zg,pn,ctx);start+=ds
   print(json.dumps(dict(stage='history_audit',cases=len(pp),seconds=time.time()-began)),flush=True)
 result=dict(passed=all(r['max_case_loss']<=1e-7 and r['inside_EOS'] for r in reports),elapsed=f.elapsed,cases=len(p),time_points=len(s),domain_sha256=domain.digest,windows=reports,seconds=time.time()-began,limitations='Finite sampled residual audit; no continuum guarantee or DWO validation.')
 (out/'hull_history_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 if not result['passed']:raise RuntimeError('Inherited history failed new-domain audit; continuation blocked')
if __name__=='__main__':main()
