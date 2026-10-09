import argparse,json,time
from pathlib import Path
import torch
from v13_parametric_neural import *

parser=argparse.ArgumentParser()
parser.add_argument('--compile',action='store_true')
parser.add_argument('--smoke',action='store_true')
args=parser.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=Physics(device='cuda' if torch.cuda.is_available() else 'cpu')
rows,_=read_benchmarks(); cfg=TrainConfig(); p=parameters(ph,rows,cfg.n_sobol)
fam=NeuralFamily(ph,cfg.width,cfg.depth,cfg.rank);net=ConditionalNet(**fam.arch).to(ph.z)
batch=WindowBatch(fam,p,0,.25,torch.linspace(0,1,12,device=ph.z.device))

def slow_parts():
    b,nt,nz=len(p),len(batch.s),len(ph.zg)
    zz=ph.zg[None,None,:,None].expand(b,nt,nz,1)
    pn=batch.pn[:,None,None,:].expand(b,nt,nz,3)
    ctx=batch.context[:,None,:,:].expand(b,nt,nz,3)
    s=batch.s[None,:,None,None].expand(b,nt,nz,1)
    a=net.space(torch.cat([2*torch.log1p(64*zz)/math.log(65)-1,pn,ctx],-1)).reshape(b,nt,nz,2,net.rank)
    qscale=1+(2/3)*pn[...,2]
    gain=torch.stack([qscale,qscale/((pn[...,0]+1.5)*2*ctx[...,1])],-1)
    a=a*gain[...,None]
    tb,td=time_dual(net.time,torch.cat([2*s-1,pn],-1))
    delta=(a*tb[...,None,:]).sum(-1)/math.sqrt(net.rank)
    deriv=(a*td[...,None,:]).sum(-1)/math.sqrt(net.rank)
    y=batch.base[:,None]+batch.ds*s**batch.exponent*delta
    yt=batch.exponent*s**(batch.exponent-1)*delta+s**batch.exponent*deriv
    return ph.residual(y,yt,p,batch.q,batch.dp,batch.rho_in)

def reduced(parts):
    rm,re,rp,h=parts
    rh=re-h*ph.c['mass_scale']/ph.c['energy_scale']*rm
    l=2*rm.square().mean((1,2))+.5*rh.square().mean((1,2))+20*rp.square().mean(1)
    return (l.mean()+torch.sqrt(l.square().mean()+1e-30))*1e6

def timing(fn,n=20):
    for _ in range(3):
        net.zero_grad(set_to_none=True);fn().backward()
    sync(ph);start=time.perf_counter()
    for _ in range(n):
        net.zero_grad(set_to_none=True);fn().backward()
    sync(ph);return (time.perf_counter()-start)/n

fast=lambda:objective(ph,net,batch)
slow=lambda:reduced(slow_parts())
a=fast();ga=torch.autograd.grad(a,tuple(net.parameters()))
b=slow();gb=torch.autograd.grad(b,tuple(net.parameters()))
metrics=dict(device=str(ph.z.device),batch=len(p),nt=12,nz=len(ph.zg),weights=sum(v.numel() for v in net.parameters()),
             loss_difference=float(abs(a-b).detach()),gradient_max_difference=max(float((a-b).abs().max()) for a,b in zip(ga,gb)))
metrics['flat_seconds']=timing(slow)
metrics['factorized_seconds']=timing(fast)
metrics['factorized_speedup']=metrics['flat_seconds']/metrics['factorized_seconds']
print(json.dumps(metrics),flush=True)
if args.compile:
    try:
        compiled=torch.compile(fast,fullgraph=True)
        sync(ph);start=time.perf_counter()
        net.zero_grad(set_to_none=True);result=compiled();result.backward();sync(ph)
        metrics['compile_first_seconds']=time.perf_counter()-start
        metrics['compiled_loss_error']=float(abs(result.detach()-a.detach()))
        metrics['compiled_seconds']=timing(compiled)
        metrics['compiled_speedup_vs_flat']=metrics['flat_seconds']/metrics['compiled_seconds']
    except Exception as e:
        metrics['compile_error']=str(e)
    print(json.dumps(metrics),flush=True)
Path('parametric_benchmark_'+('cuda' if ph.z.is_cuda else 'cpu')+'.json').write_text(json.dumps(metrics,indent=2))
if args.smoke:
    cfg=TrainConfig(compile=args.compile and ph.z.is_cuda)
    family,records=train_family(ph,rows,cfg,output='results_v13_parametric_benchmark_smoke')
    print('SMOKE_COMPLETE',family.elapsed,flush=True)
