"""Bounded causal rollout of the independently audited cold spectral PINN."""
import os,json,copy,hashlib,time,math
from pathlib import Path
import torch
import v13_parametric_verified as c
from v13_churkin_domain import Physics,Domain
from v13_causal_enriched import CausalScaledBulkShapeNet
from v13_training_v2 import unique_parameters
from run_resumed_robust import batch


def construct(ph,arch):
    old=c.ConditionalNet(width=288,depth=2,rank=16).to(ph.z)
    return CausalScaledBulkShapeNet(old,ph.z.new_tensor(arch['centers']),ph.z.new_tensor(arch['zquad']),ph.z.new_tensor(arch['volumes']),arch['dt_star'],width=arch['width'],depth=arch['depth'],rank=arch['rank'],physics=ph).to(ph.z)


def shifted_guess(net,dt_star,first=False):
    new=copy.deepcopy(net);old_dt=float(new.dt_star);r=new.rank
    b,bd=new.basis(new.zquad.new_ones(1));g=b[0]+bd[0];h=(2 if first else 1)*b[0]+bd[0]
    def convert(layer,coef,experts=1,scale=1.):
        with torch.no_grad():
            old=layer.weight.reshape(experts,r,-1).clone();layer.weight.zero_();layer.weight.reshape(experts,r,-1)[:,0]=(old*coef[None,:,None]).sum(1)*scale
            if layer.bias is not None:
                old=layer.bias.reshape(experts,r).clone();layer.bias.zero_();layer.bias.reshape(experts,r)[:,0]=(old*coef[None,:]).sum(1)*scale
    convert(new.gspace[-1],g,scale=dt_star/old_dt);convert(new.gskip,g,scale=dt_star/old_dt);convert(new.gbulk[-1],g);convert(new.hspace[-1],h,len(new.centers))
    with torch.no_grad():
        for layer in [new.gspace[-1],new.gskip]:
            layer.weight.zero_()
            if layer.bias is not None:layer.bias.zero_()
    new.dt_star.fill_(dt_star);new.requires_grad_(True);new.base.requires_grad_(False)
    return new


def restrict_guess(net,dt_star):
    new=copy.deepcopy(net);old_dt=float(net.dt_star);ratio=dt_star/old_dt;r=net.rank
    assert 0<ratio<=1
    # These cold-branch models have a zero-output legacy base. A nonzero learned
    # time branch would require its own affine-time restriction.
    assert bool((net.base.space[-1].weight==0).all() and (net.base.space[-1].bias==0).all())
    s=net.zquad.new_tensor([i/32 for i in range(33)])
    transform=torch.linalg.lstsq(net.basis(s)[0],net.basis(ratio*s)[0]).solution
    def convert(new_layer,old_layer,experts=1,scale=1.):
        with torch.no_grad():
            w=old_layer.weight.reshape(experts,r,-1)
            new_layer.weight.copy_((torch.einsum('kr,erd->ekd',transform,w)*scale).reshape_as(new_layer.weight))
            if old_layer.bias is not None:
                b=old_layer.bias.reshape(experts,r)
                new_layer.bias.copy_((torch.einsum('kr,er->ek',transform,b)*scale).reshape_as(new_layer.bias))
    convert(new.gspace[-1],net.gspace[-1],scale=ratio);convert(new.gskip,net.gskip,scale=ratio);convert(new.gbulk[-1],net.gbulk[-1]);convert(new.hspace[-1],net.hspace[-1],len(net.centers))
    new.dt_star.fill_(dt_star);new.requires_grad_(True);new.base.requires_grad_(False)
    return new


def main():
    os.chdir(Path(__file__).resolve().parent);torch.set_default_dtype(torch.float64);torch.set_num_threads(1);ph=Physics(device='cuda');d=Domain()
    source=Path('results_causal_tail_polish_20260915');ck=json.loads((source/'family.json').read_text());out=Path('results_causal_stable_transfer_20260915');out.mkdir(exist_ok=False)
    assert ck['physics_hash']==ph.fingerprint and ck['domain_hash']==d.digest
    f=c.NeuralFamily(ph)
    for name,arch in zip(ck['network_files'],ck['architectures']):
        net=construct(ph,arch);net.load_state_dict(torch.load(source/name,map_location='cuda',weights_only=True));f.nets.append(net.requires_grad_(False))
    f.dts=ck['dts'];f.elapsed=ck['elapsed'];records=ck['records'];arches=ck['architectures'];target=1e-7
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
    checks=torch.cat([s[:1],(torch.arange(63,device='cuda')+.317)/63,s[-1:]])
    # Earlier windows were independently audited before being accepted.
    save();start=time.perf_counter();proposed=.0375;pending=None
    for attempt in range(8):
        dt=min(proposed,.25-f.elapsed)
        if dt<=1e-10:break
        t0=f.elapsed;net=restrict_guess(pending,dt/ph.c['K_TIME']) if pending is not None else shifted_guess(f.nets[-1],dt/ph.c['K_TIME'],first=len(f.nets)==1)
        tr=batch(f,tp,t0,dt,s);vbs=[batch(f,p,t0,dt,sv) for p in vp.split(512)]
        initial=evaluate(net,[tr,*vbs]);scale=ph.z.new_tensor(max(target,initial['maximum']));phase=ph.z.new_zeros(())
        def objective():
            parts=tr.parts(ph,net);h=parts[3];rho,chi=ph.rho_chi(h)
            aa=math.sqrt(2)*chi/ph.c['mass_scale'];bb=math.sqrt(.5)*(rho+h*chi)/ph.c['energy_scale']
            compatible=(aa*math.sqrt(.5)*parts[1]-bb*math.sqrt(2)*parts[0])/(aa.square()+bb.square()).sqrt()
            losses=(c.case_loss(parts)+.1*compatible[:,-1].square().mean(-1))/scale
            smooth=losses.square().mean().sqrt()+.1*losses.mean()
            raw=c.case_loss(parts)/target
            tail=raw.topk(64).values.mean()+.02*raw.mean()
            return (1-phase)*smooth+phase*tail
        fn=torch.compile(objective,fullgraph=True);params=[p for p in net.parameters() if p.requires_grad];best=copy.deepcopy(net.state_dict());bm=initial['maximum'];began=time.perf_counter();stale=0
        for block in range(50):
            if block==20:phase.fill_(1);stale=0
            opt=torch.optim.LBFGS(params,max_iter=100,history_size=60,tolerance_grad=1e-11,tolerance_change=1e-15,line_search_fn='strong_wolfe')
            def closure():opt.zero_grad(set_to_none=True);loss=fn();loss.backward();return loss
            opt.step(closure);metric=evaluate(net,[tr,*vbs]);value=metric['maximum']
            if math.isfinite(value) and metric['inside_EOS'] and value<bm:bm=value;best=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
            if (block+1)%5==0:
                print(json.dumps(dict(stage='optimizer',t0=t0,dt=dt,block=block+1,best_max=bm,seconds=time.perf_counter()-began)),flush=True)
                with torch.no_grad():scale.fill_(max(target,float(c.case_loss(tr.parts(ph,net)).mean())))
            if bm<=.95e-7 or (block>=20 and stale>=20):break
        net.load_state_dict(best);validation=evaluate(net,[tr,*vbs]);fp=d.sample(ph,13105,1815400+attempt,18);fresh=evaluate(net,[batch(f,p,t0,dt,checks) for p in fp.split(512)])
        accepted=max(validation['maximum'],fresh['maximum'])<=target and validation['inside_EOS'] and fresh['inside_EOS']
        row=dict(t0=t0,t1=t0+dt,accepted=accepted,initial=initial,validation=validation,fresh=fresh,seconds=time.perf_counter()-began,blocks=block+1,fresh_seed=1815400+attempt);records.append(row);print(json.dumps(row),flush=True)
        (out/'progress.json').write_text(json.dumps(records,indent=2))
        if not accepted:
            torch.save(net.state_dict(),out/'rejected.pt');save()
            if dt<=.025+1e-12:break
            pending=net;proposed=max(.025,dt/2);continue
        pending=None;net.requires_grad_(False)
        with torch.no_grad():
            pp=fp[:13];zz=ph.z.new_tensor([0.,.0031,.057,.311,.733,1.]);old=f.profile(zz,pp);ctx=ph.context(old,pp);delta,_=net.grid(zz,ph.z.new_tensor([0.,1.]),ph.normalize(pp),ctx);end=old+(dt/ph.c['K_TIME'])*delta[:,1]
            assert torch.equal(old+0*delta[:,0],old)
        f.nets.append(net);f.dts.append(dt/ph.c['K_TIME']);f.elapsed+=dt;arches.append(net.architecture())
        with torch.no_grad():assert torch.allclose(f.profile(zz,pp),end,atol=1e-12,rtol=0)
        save();proposed=min(.2,dt*1.5)
        if time.perf_counter()-start>600:break
    result=dict(source=str(source),elapsed=f.elapsed,target=.25,completed=f.elapsed>=.25-1e-10,seconds=time.perf_counter()-start,accepted_windows=len(f.nets),last=records[-1]);(out/'result.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
