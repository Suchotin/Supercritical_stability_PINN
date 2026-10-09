"""Fixed-regime constrained training, same physics and frozen causal history."""
import argparse,copy,hashlib,json,math,os,time
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Domain,Physics
from v13_training_v2 import unique_parameters
from v13_causal_enriched import CausalEnrichedNet,CausalBulkShapeNet,CausalSpectralBulkShapeNet
from run_resumed_robust import batch as original_batch

def batch(f,p,t0,dt,s,base=None):
    b=original_batch(f,p,t0,dt,s,base)
    if t0==0:b.exponent=b.exponent.new_tensor([1.,2.])
    return b

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['control','enriched','split','spectral'],required=True);ap.add_argument('--window',type=float,default=.025);ap.add_argument('--output',required=True);ap.add_argument('--blocks',type=int,default=30);a=ap.parse_args()
    os.chdir(Path(__file__).resolve().parent);torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(153211)
    out=Path(a.output);out.mkdir(exist_ok=False);source=Path('results_parametric_churkin_hull_20260914');ph=Physics(device='cuda');d=Domain();f,ck=mixed.load_family(ph,source/'family.pt')
    old=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z);old.load_state_dict(torch.load(source/'rejected_window.pt',map_location='cuda',weights_only=True)['weights'])
    f.nets=[];f.dts=[];f.elapsed=0.
    with torch.no_grad():old.space[-1].weight.zero_();old.space[-1].bias.zero_()
    net=old if a.kind=='control' else CausalEnrichedNet(old,ph.normalize(ph.z.new_tensor(d.spec['benchmarks']))).to(ph.z)
    if a.kind=='split':net=CausalBulkShapeNet(old,ph.normalize(ph.z.new_tensor(d.spec['benchmarks'])),ph.z,ph.v,a.window/ph.c['K_TIME'],rank=8).to(ph.z)
    if a.kind=='spectral':net=CausalSpectralBulkShapeNet(old,ph.normalize(ph.z.new_tensor(d.spec['benchmarks'])),ph.z,ph.v,a.window/ph.c['K_TIME'],rank=8).to(ph.z)
    if a.kind=='control':net.requires_grad_(True)
    if a.kind=='spectral':
        with torch.no_grad():
            net.hspace[-1].bias.reshape(len(net.centers),net.rank)[:,0].fill_(math.sqrt(net.rank)*64008*ph.c['beta_pc']/ph.c['Cp_pc']/ph.c['K_FLOW']*a.window/20)
    tp=unique_parameters(torch.cat([d.sample(ph,2048,153210,8),torch.load(source/'counterexamples.pt',map_location='cuda',weights_only=True)]))
    vp=d.sample(ph,5427,153212,10);s=torch.linspace(0,1,33,device='cuda');sv=torch.cat([s[:1],(torch.arange(31,device='cuda')+.391)/31,s[-1:]])
    tr=batch(f,tp,f.elapsed,a.window,s);vbs=[batch(f,p,f.elapsed,a.window,sv) for p in vp.split(512)]
    def evaluate(batches):
        losses=[];inside=True;comp=[]
        with torch.no_grad():
            for b in batches:
                parts=b.parts(ph,net);losses.append(c.case_loss(parts));comp.append(torch.stack([2*parts[0].square().mean((1,2)),.5*parts[1].square().mean((1,2)),20*parts[2].square().mean(1)],-1))
                inside &= bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
        l=torch.cat(losses)
        return dict(mean=float(l.mean()),maximum=float(l.max()),p95=float(l.quantile(.95)),inside_EOS=inside,components=torch.cat(comp).mean(0).tolist())
    initial=evaluate([tr,*vbs]);target=1e-7;optimize_target=1e-7
    report=dict(history_mode='new_cold_start_no_inherited_windows',kind=a.kind,t0=f.elapsed,t1=f.elapsed+a.window,target=target,source_manifest_sha256=hashlib.sha256((source/'family.pt').read_bytes()).hexdigest(),domain_sha256=d.digest,initial=initial,training_cases=len(tp),validation_cases=len(vp),fresh_seed=10153239,records=[],trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    if a.kind!='control':
        with torch.no_grad():report['zero_transfer_error']=max(float((x-y).abs().max()) for x,y in zip(tr.parts(ph,net),tr.parts(ph,old)))
        report['initialization']='leading_uniform_heat_response; exact cold state enforced by s**2'
    # The regime set is fixed. A persistent multiplier represents every regime.
    # Validation selects a candidate, but never supplies training points/gradients.
    dual=torch.zeros(len(tp),device='cuda');penalty=ph.z.new_tensor(1.);loss_scale=ph.z.new_tensor(initial['maximum'])
    def objective():
        parts=tr.parts(ph,net);h=parts[3];rho,chi=ph.rho_chi(h)
        aa=math.sqrt(2)*chi/ph.c['mass_scale'];bb=math.sqrt(.5)*(rho+h*chi)/ph.c['energy_scale']
        compatible=(aa*math.sqrt(.5)*parts[1]-bb*math.sqrt(2)*parts[0])/(aa.square()+bb.square()).sqrt()
        losses=(c.case_loss(parts)+.1*compatible[:,-1].square().mean(-1))/loss_scale
        return losses.square().mean().sqrt()+.1*losses.mean()
    fn=torch.compile(objective,fullgraph=True);params=[p for p in net.parameters() if p.requires_grad]
    best=copy.deepcopy(net.state_dict());bestmax=initial['maximum'];start=time.perf_counter();calls=0;stale=0
    print(json.dumps(dict(stage='initial',**report)),flush=True)
    for block in range(a.blocks):
        # Reset the curvature approximation when multipliers change.
        opt=torch.optim.LBFGS(params,max_iter=100,history_size=60,tolerance_grad=1e-11,tolerance_change=1e-15,line_search_fn='strong_wolfe')
        def closure():
            nonlocal calls
            calls+=1;opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
        opt.step(closure);metric=evaluate([tr,*vbs]);maximum=metric['maximum'];valid=metric['inside_EOS'] and math.isfinite(maximum)
        if valid and maximum<bestmax:bestmax=maximum;best=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        with torch.no_grad():
            l=c.case_loss(tr.parts(ph,net))/optimize_target;dual.copy_((dual+penalty*(l-1)).clamp_min(0))
            if (block+1)%5==0:loss_scale.fill_(max(1e-7,float(c.case_loss(tr.parts(ph,net)).mean())))
        row=dict(block=block+1,seconds=time.perf_counter()-start,closures=calls,metrics=metric,best_max=bestmax,active_constraints=int((dual>0).sum()),penalty=float(penalty),loss_scale=float(loss_scale));report['records'].append(row);print(json.dumps(row),flush=True)
        torch.save({k:v.detach().cpu() for k,v in best.items()},out/'candidate.tmp');(out/'candidate.tmp').replace(out/'candidate.pt');(out/'progress.json').write_text(json.dumps(report,indent=2))
        if bestmax<=.97e-7 or not valid or stale>=40 or time.perf_counter()-start>600:break
    net.load_state_dict(best);final=evaluate([tr,*vbs]);fp=d.sample(ph,13105,10153239,18);fresh=evaluate([batch(f,p,f.elapsed,a.window,sv) for p in fp.split(1024)])
    report.update(final=final,fresh=fresh,passed=max(final['maximum'],fresh['maximum'])<=target and final['inside_EOS'] and fresh['inside_EOS'],seconds=time.perf_counter()-start,peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30)
    if a.kind!='control':report['architecture']=net.architecture()
    report['source_unchanged']=hashlib.sha256((source/'family.pt').read_bytes()).hexdigest()==report['source_manifest_sha256'];assert report['source_unchanged']
    (out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:report[k] for k in ['kind','initial','final','fresh','passed','seconds','peak_gpu_GiB']}),flush=True)
if __name__=='__main__':main()
