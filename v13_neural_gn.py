"""Matrix-free damped Gauss-Newton over all NN weights (not state variables)."""
import math,time
import torch
from torch import nn

class ResidualModule(nn.Module):
    def __init__(self,ph,net,b):
        super().__init__();self.net=net;self.ph=ph;self.b=b
        self.register_buffer('weights',torch.ones(len(b.p),dtype=b.p.dtype,device=b.p.device))
    def forward(self):
        rm,re,rp,h=self.b.parts(self.ph,self.net)
        rh=re-h*self.ph.c['mass_scale']/self.ph.c['energy_scale']*rm
        count=rm.numel();nm=rp.numel()
        rm=rm*self.weights[:,None,None];re=re*self.weights[:,None,None];rh=rh*self.weights[:,None,None];rp=rp*self.weights[:,None]
        return 1000*torch.cat([(2/count)**.5*rm.flatten(),(.25/count)**.5*re.flatten(),(.25/count)**.5*rh.flatten(),(20/nm)**.5*rp.flatten()])


def gn_polish(ph,net,b,iterations=15,cg_steps=40,damping=.01,compiled=False,callback=None,weighted=False):
    module=ResidualModule(ph,net,b)
    named=list(module.net.named_parameters());sizes=[p.numel() for _,p in named];shapes=[p.shape for _,p in named]
    x=torch.cat([p.detach().flatten() for _,p in named])
    def fun(xx):
        pd={'net.'+name:p.reshape(shape) for (name,_),p,shape in zip(named,xx.split(sizes),shapes)}
        return torch.func.functional_call(module,pd,())
    def normal(xx,v):
        _,pb=torch.func.vjp(fun,xx)
        _,jv=torch.func.jvp(fun,(xx,),(v,))
        return pb(jv)[0]
    if compiled:normal=torch.compile(normal,fullgraph=True)
    history=[]
    for it in range(iterations):
        with torch.no_grad():
            if weighted:
                module.weights.fill_(1.)
                raw=fun(x);B=len(b.p);n=len(b.s)*(len(ph.z));parts=raw.split([B*n,B*n,B*n,B*len(b.s)])
                pc=sum(part.reshape(B,-1).square().sum(1) for part in parts)
                module.weights.copy_(torch.sqrt(1+pc/pc.square().mean().sqrt().clamp_min(1e-30)))
            residual,pullback=torch.func.vjp(fun,x)
            cost=float(residual.square().sum());grad=pullback(residual)[0]
            # Unbiased positive diagonal estimate, only for PCG preconditioning.
            gen=torch.Generator(device=x.device).manual_seed(1601)
            diag=torch.zeros_like(x)
            for _ in range(8):
                probe=(torch.randint(0,2,residual.shape,generator=gen,device=x.device)*2-1).to(x.dtype)
                diag+=pullback(probe)[0].square()/8
            diag=diag.clamp_min(diag.mean()*1e-6+1e-20)
            def matvec(v):return normal(x,v)+damping*diag*v
            rhs=-grad;delta=torch.zeros_like(x);r=rhs.clone();z=r/((1+damping)*diag);p=z.clone();rz=r@z
            norm0=float(r.norm());k=0
            for k in range(cg_steps):
                ap=matvec(p);alpha=rz/(p@ap).clamp_min(1e-30)
                delta=delta+alpha*p;r=r-alpha*ap
                if float(r.norm())<max(1e-12,norm0*.005):break
                z=r/((1+damping)*diag);next_rz=r@z;p=z+(next_rz/rz.clamp_min(1e-30))*p;rz=next_rz
            proposed=fun(x+delta);newcost=float(proposed.square().sum())
            accept=math.isfinite(newcost) and newcost<cost
            if accept:x=x+delta;damping=max(damping/3,1e-7)
            else:damping=min(damping*10,1e7)
            row=dict(gn=it,cost=cost,next_cost=newcost,accepted=accept,damping=damping,cg=k+1)
            history.append(row)
            if it%5==0:print(row,flush=True)
            if callback is not None and callback(x,named,sizes,shapes):break
    with torch.no_grad():
        for (_,p),chunk,shape in zip(named,x.split(sizes),shapes):p.copy_(chunk.reshape(shape))
    return history
