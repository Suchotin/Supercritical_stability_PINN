"""Bounded causal rollout of the independently audited cold spectral PINN."""
import os,json,copy,hashlib,time,math
from pathlib import Path
import torch
import v13_parametric_verified as c
from v13_churkin_domain import Physics,Domain
from v13_causal_enriched import CausalScaledBulkShapeNet,CausalReferenceContextNet,CausalPowerEnvelopeNet
from v13_training_v2 import unique_parameters
from run_resumed_robust import batch


def construct(ph,arch):
    old=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z)
    return CausalPowerEnvelopeNet(old,ph.z.new_tensor(arch['centers']),ph.z.new_tensor(arch['zquad']),ph.z.new_tensor(arch['volumes']),arch['dt_star'],width=arch['width'],depth=arch['depth'],rank=arch['rank'],physics=ph).to(ph.z)


def shifted_guess(net,dt_star,first=False,t0=None,dt=None):
    new=copy.deepcopy(net);old_dt=float(new.dt_star);r=new.rank
    b,bd=new.basis(new.zquad.new_ones(1));g=b[0]+bd[0];old_a=float(new.heat_envelope_a);new_a=dt/(2*t0+dt);h=((2 if first else 1+old_a)*b[0]+bd[0])/(1-new_a)
    def convert(layer,coef,experts=1,scale=1.):
        with torch.no_grad():
            old=layer.weight.reshape(experts,r,-1).clone();layer.weight.zero_();layer.weight.reshape(experts,r,-1)[:,0]=(old*coef[None,:,None]).sum(1)*scale
            if layer.bias is not None:
                old=layer.bias.reshape(experts,r).clone();layer.bias.zero_();layer.bias.reshape(experts,r)[:,0]=(old*coef[None,:]).sum(1)*scale
    convert(new.gspace[-1],g,scale=dt_star/old_dt);convert(new.gskip,g,scale=dt_star/old_dt);convert(new.gbulk[-1],g);convert(new.hspace[-1],h,len(new.centers))
    new.heat_envelope_a.fill_(new_a);new.dt_star.fill_(dt_star);new.requires_grad_(True);new.base.requires_grad_(False)
    return new


def main():
    os.chdir(Path(__file__).resolve().parent);torch.set_default_dtype(torch.float64);torch.set_num_threads(1);ph=Physics(device='cuda');d=Domain()
    source=Path('results_causal_cold_balanced_20260915');report=json.loads((source/'report.json').read_text());assert report['passed'] and report['history_mode']=='new_cold_start_no_inherited_windows'
    out=Path('results_causal_power_pilot_20260915');out.mkdir(exist_ok=False)
    net=construct(ph,report['architecture']);state=torch.load(source/'candidate.pt',map_location='cuda',weights_only=True);state['heat_envelope_a']=ph.z.new_zeros(());net.load_state_dict(state);net.requires_grad_(False)
    f=c.NeuralFamily(ph);f.nets=[net];f.dts=[.05/ph.c['K_TIME']];f.elapsed=.05
    records=[dict(report,accepted=True)];arches=[net.architecture()];target=1e-7
    tp=unique_parameters(torch.cat([d.sample(ph,2472,1815311,8),torch.load('results_parametric_churkin_hull_20260914/counterexamples.pt',map_location='cuda',weights_only=True)]));vp=d.sample(ph,5427,1815312,10)
    s=torch.linspace(0,1,33,device='cuda');sv=torch.cat([s[:1],(torch.arange(31,device='cuda')+.419)/31,s[-1:]])
    def evaluate(net,batches):
        values=[];inside=True
        with torch.no_grad():
            for b in batches:
                parts=b.parts(ph,net);values.append(c.case_loss(parts));h=parts[3]
                inside &= bool(torch.isfinite(h).all() and ((h>=ph.c['h_lo'])&(h<=ph.c['h_hi'])).all())
        l=torch.cat(values);return dict(mean=float(l.mean()),maximum=float(l.max()),inside_EOS=inside)
    def save():
        paths=[]
        for i,n in enumerate(f.nets):
            path=out/f'window_{i:04d}.pt';paths.append(path.name)
            if not path.exists():torch.save({k:v.detach().cpu() for k,v in n.state_dict().items()},path)
        manifest=dict(version='causal_scaled_pilot_v1',physics_hash=ph.fingerprint,domain_hash=d.digest,elapsed=f.elapsed,dts=f.dts,network_files=paths,architectures=arches,records=records)
        (out/'family.json.tmp').write_text(json.dumps(manifest,indent=2));(out/'family.json.tmp').replace(out/'family.json')
    # Independent denser first-window audit before importing even this first model.
    p0=d.sample(ph,13105,1815314,18);checks=torch.cat([s[:1],(torch.arange(63,device='cuda')+.317)/63,s[-1:]])
    empty=c.NeuralFamily(ph);ibs=[]
    for pp in p0.split(512):
        b=batch(empty,pp,0.,.05,checks);b.exponent=ph.z.new_tensor([1.,2.]);ibs.append(b)
    audit=evaluate(net,ibs);del ibs
    print(json.dumps(dict(stage='first_window_reaudit',metrics=audit)),flush=True)
    if audit['maximum']>target or not audit['inside_EOS']:raise RuntimeError('First window import failed the denser independent audit')
    with torch.no_grad():
        arbitrary_z=ph.z.new_tensor([0.,.0031,.057,.311,.733,1.]);pp=p0[:13];ctx=ph.context(ph.initial(arbitrary_z,pp),pp)
        expected=ph.initial(arbitrary_z,pp)+f.dts[0]*net.terminal(arbitrary_z,ph.normalize(pp),ctx)
        assert torch.allclose(expected,f.profile(arbitrary_z,pp),atol=1e-12,rtol=0)
    save();start=time.perf_counter();proposed=.05
    for attempt in range(8):
        dt=min(proposed,.5-f.elapsed);assert f.elapsed+dt<=10
        if dt<=1e-10:break
        t0=f.elapsed;net=shifted_guess(f.nets[-1],dt/ph.c['K_TIME'],first=len(f.nets)==1,t0=t0,dt=dt)
        tr=batch(f,tp,t0,dt,s);vbs=[batch(f,p,t0,dt,sv) for p in vp.split(512)]
        initial=evaluate(net,[tr,*vbs]);scale=ph.z.new_tensor(max(target,initial['maximum']))
        def objective():
            parts=tr.parts(ph,net);h=parts[3];rho,chi=ph.rho_chi(h)
            aa=math.sqrt(2)*chi/ph.c['mass_scale'];bb=math.sqrt(.5)*(rho+h*chi)/ph.c['energy_scale']
            compatible=(aa*math.sqrt(.5)*parts[1]-bb*math.sqrt(2)*parts[0])/(aa.square()+bb.square()).sqrt()
            losses=(c.case_loss(parts)+.1*compatible[:,-1].square().mean(-1))/scale
            return losses.square().mean().sqrt()+.1*losses.mean()
        fn=torch.compile(objective,fullgraph=True);params=[p for p in net.parameters() if p.requires_grad];best=copy.deepcopy(net.state_dict());bm=initial['maximum'];began=time.perf_counter();stale=0
        for block in range(60):
            opt=torch.optim.LBFGS(params,max_iter=100,history_size=60,tolerance_grad=1e-11,tolerance_change=1e-15,line_search_fn='strong_wolfe')
            def closure():opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
            opt.step(closure);metric=evaluate(net,[tr,*vbs]);value=metric['maximum']
            if math.isfinite(value) and metric['inside_EOS'] and value<bm:bm=value;best=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
            if (block+1)%5==0:
                print(json.dumps(dict(stage='optimizer',t0=t0,dt=dt,block=block+1,best_max=bm,seconds=time.perf_counter()-began)),flush=True)
                with torch.no_grad():scale.fill_(max(target,float(c.case_loss(tr.parts(ph,net)).mean())))
            if bm<=.95e-7 or stale>=25:break
        net.load_state_dict(best);validation=evaluate(net,[tr,*vbs]);fp=d.sample(ph,13105,1815400+attempt,18);fresh=evaluate(net,[batch(f,p,t0,dt,checks) for p in fp.split(512)])
        accepted=max(validation['maximum'],fresh['maximum'])<=target and validation['inside_EOS'] and fresh['inside_EOS']
        row=dict(t0=t0,t1=t0+dt,accepted=accepted,initial=initial,validation=validation,fresh=fresh,seconds=time.perf_counter()-began,blocks=block+1,fresh_seed=1815400+attempt);records.append(row);print(json.dumps(row),flush=True)
        (out/'progress.json').write_text(json.dumps(records,indent=2))
        if not accepted:
            torch.save(net.state_dict(),out/'rejected.pt');save()
            if dt<=.025+1e-12:break
            proposed=max(.025,dt/2);continue
        net.requires_grad_(False)
        with torch.no_grad():
            pp=fp[:13];zz=ph.z.new_tensor([0.,.0031,.057,.311,.733,1.]);old=f.profile(zz,pp);ctx=ph.context(old,pp);delta,_=net.grid(zz,ph.z.new_tensor([0.,1.]),ph.normalize(pp),ctx);end=old+(dt/ph.c['K_TIME'])*delta[:,1]
            assert torch.equal(old+0*delta[:,0],old)
        f.nets.append(net);f.dts.append(dt/ph.c['K_TIME']);f.elapsed+=dt;arches.append(net.architecture())
        with torch.no_grad():assert torch.allclose(f.profile(zz,pp),end,atol=1e-12,rtol=0)
        save();proposed=min(.2,dt*1.5)
        if time.perf_counter()-start>600:break
    result=dict(elapsed=f.elapsed,target=.5,completed=f.elapsed>=.5-1e-10,seconds=time.perf_counter()-start,accepted_windows=len(f.nets),last=records[-1]);(out/'result.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
