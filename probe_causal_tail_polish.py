"""Tail-risk polish of a pinned rejected neural window; frozen history preserved."""
import os,time,json,copy,math,hashlib,shutil
from pathlib import Path
import torch
import v13_parametric_verified as c
from v13_churkin_domain import Domain,Physics
from v13_causal_enriched import CausalScaledBulkShapeNet
from run_causal_scaled_pilot import construct
from run_resumed_robust import batch
from v13_training_v2 import unique_parameters

def main():
    os.chdir(Path(__file__).resolve().parent);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    src=Path('results_causal_scaled_pilot_20260915');out=Path('results_causal_tail_polish_20260915');out.mkdir(exist_ok=False)
    raw=(src/'family.json').read_bytes();ck=json.loads(raw);(out/'source_family.json').write_bytes(raw)
    ph=Physics(device='cuda');d=Domain();assert ck['physics_hash']==ph.fingerprint and ck['domain_hash']==d.digest
    f=c.NeuralFamily(ph)
    for name,arch in zip(ck['network_files'],ck['architectures']):
        n=construct(ph,arch);n.load_state_dict(torch.load(src/name,map_location='cuda',weights_only=True));f.nets.append(n.requires_grad_(False));shutil.copy2(src/name,out/name)
    f.dts=ck['dts'];f.elapsed=ck['elapsed'];state=torch.load(src/'rejected.pt',map_location='cuda',weights_only=True);dt=float(state['dt_star'])*ph.c['K_TIME']
    record=ck['records'][-1];assert not record['accepted'] and abs(record['t0']-f.elapsed)<1e-10 and abs(record['t1']-record['t0']-dt)<1e-10
    net=construct(ph,ck['architectures'][-1]);net.load_state_dict(state);net.requires_grad_(True);net.base.requires_grad_(False)
    tp=unique_parameters(torch.cat([d.sample(ph,4096,1815311,10),torch.load('results_parametric_churkin_hull_20260914/counterexamples.pt',map_location='cuda',weights_only=True)]));vp=d.sample(ph,5427,1815312,10)
    s=torch.linspace(0,1,33,device='cuda');sv=torch.cat([s[:1],(torch.arange(63,device='cuda')+.419)/63,s[-1:]])
    tr=batch(f,tp,f.elapsed,dt,s);vb=[batch(f,p,f.elapsed,dt,sv) for p in vp.split(512)]
    def evaluate(bs):
        values=[];inside=True
        with torch.no_grad():
            for b in bs:
                parts=b.parts(ph,net);values.append(c.case_loss(parts));h=parts[3]
                inside &= bool(torch.isfinite(h).all() and ((h>=ph.c['h_lo'])&(h<=ph.c['h_hi'])).all())
        l=torch.cat(values);return dict(maximum=float(l.max()),mean=float(l.mean()),inside_EOS=inside)
    initial=evaluate([tr,*vb]);start=time.perf_counter();report=dict(initial=initial,t0=f.elapsed,t1=f.elapsed+dt,source_hash=hashlib.sha256(raw).hexdigest(),records=[])
    best=copy.deepcopy(net.state_dict());bm=initial['maximum'];params=[p for p in net.parameters() if p.requires_grad];stale=0
    # A fixed group of high-loss cases contributes, instead of one hard max.
    def objective():
        l=c.case_loss(tr.parts(ph,net))/1e-7
        return l.topk(64).values.mean()+.02*l.mean()
    fn=torch.compile(objective,fullgraph=True)
    for block in range(40):
        opt=torch.optim.LBFGS(params,max_iter=100,history_size=60,tolerance_grad=1e-11,tolerance_change=1e-15,line_search_fn='strong_wolfe')
        def closure():opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
        opt.step(closure);m=evaluate([tr,*vb])
        if m['inside_EOS'] and math.isfinite(m['maximum']) and m['maximum']<bm:bm=m['maximum'];best=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        row=dict(block=block+1,seconds=time.perf_counter()-start,metrics=m,best_max=bm);report['records'].append(row);print(json.dumps(row),flush=True)
        if bm<=.95e-7 or stale>=15:break
    net.load_state_dict(best);final=evaluate([tr,*vb]);fp=d.sample(ph,13105,12153259,18);fresh=evaluate([batch(f,p,f.elapsed,dt,sv) for p in fp.split(512)])
    passed=max(final['maximum'],fresh['maximum'])<=1e-7 and final['inside_EOS'] and fresh['inside_EOS'];report.update(final=final,fresh=fresh,passed=passed,seconds=time.perf_counter()-start,architecture=net.architecture())
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(report,indent=2))
    if passed:
        net.requires_grad_(False);zz=ph.z.new_tensor([0.,.005,.027,.319,.891,1.]);pp=fp[:17]
        with torch.no_grad():
            base=f.profile(zz,pp);delta,_=net.grid(zz,ph.z.new_tensor([0.,1.]),ph.normalize(pp),ph.context(base,pp));assert torch.equal(base+0*delta[:,0],base);end=base+dt/ph.c['K_TIME']*delta[:,1]
        f.nets.append(net);f.dts.append(dt/ph.c['K_TIME']);f.elapsed+=dt
        with torch.no_grad():assert torch.allclose(f.profile(zz,pp),end,atol=1e-12,rtol=0)
        name=f'window_{len(f.nets)-1:04d}.pt';shutil.copy2(out/'candidate.pt',out/name);ck['network_files'].append(name);ck['architectures'].append(net.architecture());ck['dts']=f.dts;ck['elapsed']=f.elapsed;ck['records'].append(dict(report,accepted=True));(out/'family.json').write_text(json.dumps(ck,indent=2))
    print('RESULT',json.dumps({k:report[k] for k in ['t0','t1','initial','final','fresh','passed','seconds']}),flush=True)
if __name__=='__main__':main()
