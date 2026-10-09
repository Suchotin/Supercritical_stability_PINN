"""Bounded v2 comparison; accepted history is read-only, candidate audited separately."""
import os,json,time,math,copy,argparse,hashlib
from pathlib import Path
import torch
import v13_parametric_verified as c
import v13_resume_family as mixed
from v13_churkin_domain import Physics,Domain
from run_resumed_robust import batch,base_bulk
from v13_training_v2 import FixedTimeNet,unique_parameters,constrained_objective

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['original','fixed'],required=True);ap.add_argument('--window',type=float,default=.025);ap.add_argument('--output',required=True);ap.add_argument('--blocks',type=int,default=20);args=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(710131)
    root=Path(__file__).resolve().parent;os.chdir(root);out=Path(args.output);out.mkdir(exist_ok=False);source=root/'results_parametric_churkin_hull_20260914';ph=Physics(device='cuda');dom=Domain();f,ck=mixed.load_family(ph,source/'family.pt')
    rejected=torch.load(source/'rejected_window.pt',map_location='cuda',weights_only=True)
    old=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z);old.load_state_dict(rejected['weights'])
    original_pool=torch.load(source/'counterexamples.pt',map_location='cuda',weights_only=True);tp=unique_parameters(torch.cat([dom.sample(ph,684,1301,5),original_pool]));assert bool(dom.contains(tp).all())
    s=torch.linspace(0,1,max(33,math.ceil(args.window/.025)+1),device='cuda');tr=batch(f,tp,f.elapsed,args.window,s)
    vp=dom.sample(ph,5427,971903,10);sv=torch.cat([ph.z.new_zeros(1),(torch.arange(31,device='cuda')+.371)/31,ph.z.new_ones(1)]);vbs=[batch(f,p,f.elapsed,args.window,sv) for p in vp.split(512)]
    start=time.perf_counter();initialization={}
    if args.kind=='fixed':
        net=FixedTimeNet(width=288,depth=2,rank=4).to(ph.z)
        for new,previous in zip(net.space[:-1],old.space[:-1]):
            if isinstance(new,torch.nn.Linear):new.load_state_dict(previous.state_dict())
        with torch.no_grad():
            old_a=old.features(ph.zg,tr.pn,tr.context)
            xx=torch.cat([(2*s-1)[None,:,None].expand(len(tp),-1,-1),tr.pn[:,None,:].expand(-1,len(s),-1)],-1)
            old_b=old.time(xx);basis=net.basis(s)[0];coeff=torch.einsum('kt,btr->bkr',torch.linalg.pinv(basis),old_b)
            target=torch.einsum('bzcr,bkr->bzck',old_a,coeff)*math.sqrt(net.rank/old.rank)
            zz=(2*torch.log1p(64*ph.zg)/math.log(65)-1)[None,:,None].expand(len(tp),-1,-1)
            x=torch.cat([zz,tr.pn[:,None,:].expand(-1,len(ph.zg),-1),tr.context],-1)
            hidden=net.space[:-1](x);design=torch.cat([hidden,torch.ones_like(hidden[...,:1])],-1).reshape(-1,289)
            # Recover exact physical gains by probing unit output biases.
            net.space[-1].weight.zero_();net.space[-1].bias.fill_(1)
            gains=net.features(ph.zg,tr.pn,tr.context)
            raw_target=(target/gains).reshape(-1,8)
            gram=design.T@design;rhs=design.T@raw_target;e,v=torch.linalg.eigh(gram);ridge=float(e.max())*1e-12
            solution=v@((v.T@rhs)/(e[:,None]+ridge))
            net.space[-1].weight.copy_(solution[:-1].T);net.space[-1].bias.copy_(solution[-1])
            initialization['coefficient_relative_rmse']=float(((net.features(ph.zg,tr.pn,tr.context)-target).square().mean()/target.square().mean()).sqrt())
            del design,hidden,gram,rhs,solution,target,old_a,old_b,raw_target,gains
    else:net=old
    def evaluate(batches):
        losses=[];components=[];inside=True
        with torch.no_grad():
            for b in batches:
                parts=b.parts(ph,net);losses.append(c.case_loss(parts));components.append(torch.stack([2*parts[0].square().mean((1,2)),.5*parts[1].square().mean((1,2)),20*parts[2].square().mean(1)],-1))
                inside=inside and bool(torch.isfinite(parts[3]).all() and ((parts[3]>=ph.c['h_lo'])&(parts[3]<=ph.c['h_hi'])).all())
        l=torch.cat(losses);comp=torch.cat(components)
        return dict(mean=float(l.mean()),p95=float(l.quantile(.95)),maximum=float(l.max()),components=comp.mean(0).tolist(),inside_EOS=inside)
    initial=evaluate(vbs);initialization['seconds']=time.perf_counter()-start
    report=dict(kind=args.kind,t0=f.elapsed,t1=f.elapsed+args.window,source=str(source),source_manifest_sha256=hashlib.sha256((source/'family.pt').read_bytes()).hexdigest(),training_cases=len(tp),pool_rows=len(original_pool),unique_pool_rows=len(unique_parameters(original_pool)),parameters=sum(p.numel() for p in net.parameters()),initialization=initialization,initial=initial,records=[],target=1e-7)
    dual=torch.zeros(len(tp),device='cuda');penalty=ph.z.new_tensor(10.)
    fn=torch.compile(lambda:constrained_objective(c.case_loss(tr.parts(ph,net)),dual,penalty),fullgraph=True)
    best=copy.deepcopy(net.state_dict());bm=evaluate([tr,*vbs]);score=(max(0.,bm['maximum']/1e-7-1),bm['mean']);calls=0;stale=0;last_progress=None
    opt=None;optimization_start=time.perf_counter()
    for block in range(args.blocks):
        if block%5==0:
            opt=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
        def closure():
            nonlocal calls
            calls+=1;opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
        ts=time.perf_counter();it0=opt.state[next(net.parameters())].get('n_iter',0);opt.step(closure);torch.cuda.synchronize();metric=evaluate(vbs);training=evaluate([tr]);maximum=max(metric['maximum'],training['maximum']);valid=metric['inside_EOS'] and training['inside_EOS'] and math.isfinite(maximum)
        newscore=(max(0.,maximum/1e-7-1),metric['mean'])
        if valid and newscore<score:score=newscore;best=copy.deepcopy(net.state_dict())
        rec=dict(block=block+1,seconds=time.perf_counter()-ts,closures=calls,actual_iterations=opt.state[next(net.parameters())].get('n_iter',0)-it0,validation=metric,training=training,penalty=float(penalty));report['records'].append(rec);print(json.dumps(rec),flush=True)
        if not valid:break
        progress=(metric['mean'],maximum)
        if last_progress is not None and all(new>=old*.999 for new,old in zip(progress,last_progress)):stale+=1
        else:stale=0
        last_progress=progress
        if maximum<=1e-7 and block>=1:break
        if (block+1)%5==0:
            with torch.no_grad():
                dual.copy_((dual+penalty*(c.case_loss(tr.parts(ph,net))/1e-7-1)).clamp_min(0));penalty.mul_(2)
        if stale>=5:report['stop_reason']='no_material_progress';break
    net.load_state_dict(best);report['optimization_seconds']=time.perf_counter()-optimization_start
    fp=dom.sample(ph,13105,987201+int(args.window*10000)+(args.kind=='fixed'),18);fresh=evaluate([batch(f,p,f.elapsed,args.window,sv) for p in fp.split(1024)]);validated=evaluate([tr,*vbs]);report.update(fresh=fresh,final=validated,passed=max(fresh['maximum'],validated['maximum'])<=1e-7 and fresh['inside_EOS'] and validated['inside_EOS'],total_seconds=time.perf_counter()-start)
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/'candidate.pt');(out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:report[k] for k in ['kind','t0','t1','initialization','initial','final','fresh','passed','total_seconds']}),flush=True)
if __name__=='__main__':main()
