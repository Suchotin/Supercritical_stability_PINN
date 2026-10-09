"""Levenberg--Marquardt over ALL continuous MLP weights, physics residual only."""
import numpy as np
import torch
from scipy.optimize import least_squares
from v13_continuous_pinn import residual_stats

class NeuralResidualVector:
    def __init__(self,ns,model,nt=12):
        if ns.get('flux_coordinates',False):raise ValueError('Use original v13 coordinates for this optimizer')
        self.ns=ns;self.model=model;self.n=ns['N_P']
        self.named=list(model.correction.named_parameters())
        self.shapes=[p.shape for _,p in self.named];self.sizes=[p.numel() for _,p in self.named]
        self.initial=torch.cat([p.detach().reshape(-1) for _,p in self.named])
        dev,dt=ns['device'],ns['dtype']
        self.s=torch.tensor(np.r_[0,(np.polynomial.legendre.leggauss(nt-2)[0]+1)/2,1],device=dev,dtype=dt).reshape(-1,1)
        z=torch.cat([torch.zeros(1,1,device=dev,dtype=dt),ns['zp_t']])
        self.z=z.repeat(nt,1);self.ss=self.s.repeat_interleave(self.n+1,0)
        with torch.no_grad():
            self.base=model.profile(self.z).detach()
            hh=ns['h_in']+ns['case_fv'].nspc*self.base[:,1:]
            rho,chi=ns['rho_chi'](hh)
            self.x=torch.cat([2*torch.log1p(64*self.z)/np.log(65)-1,2*self.ss-1,self.base[:,1:],rho/2,chi/2],1).detach()
            self.q=ns['physics'].NQ_prime(model.t0+model.dt*self.s).detach()
    def unpack(self,flat):
        return {name:p.reshape(shape) for (name,_),p,shape in zip(self.named,flat.split(self.sizes),self.shapes)}
    def __call__(self,flat):
        p=self.unpack(flat)
        context=self.x[:,2:]
        def field(ss):
            return torch.func.functional_call(self.model.correction,p,(self.z,ss,context))
        value,ds=torch.func.jvp(field,(self.ss,),(torch.ones_like(self.ss),))
        if self.ns.get('nodal_fields',False):
            factor=torch.cat([torch.ones_like(self.z),self.z],1)
            value=value*factor;ds=ds*factor
        y=self.base+self.model.dt*self.ss*value
        yt=value+self.ss*ds
        c=self.ns['case_fv'];n=self.n;nt=len(self.s)
        g=(c.G0_star*y[:,0]).reshape(nt,n+1);h=(self.ns['h_in']+c.nspc*y[:,1]).reshape(nt,n+1)
        gd=(c.G0_star*yt[:,0]).reshape(nt,n+1);hd=(c.nspc*yt[:,1]).reshape(nt,n+1)
        gi=g[:,0];g=g[:,1:];h=h[:,1:];gd=gd[:,1:];hd=hd[:,1:]
        rho,chi=self.ns['rho_chi'](h);v=self.ns['Vi_t'].T
        # Same positive-flow donor operators as v13, including original weights.
        gf=torch.cat([gi[:,None],(self.ns['A_L']@g.T).T[:,1:]],1)
        gh=torch.cat([gi[:,None]*self.ns['h_in'],(self.ns['A_L']@(g*h).T).T[:,1:]],1)
        rm=(chi*hd+(gf[:,1:]-gf[:,:-1])/v)/c.mass_scale
        re=((rho+h*chi)*hd+(gh[:,1:]-gh[:,:-1])/v-self.q)/c.energy_scale
        dpc=(rho/c.Fr*v).sum(1)+(self.ns['Lambda_dyn'](g,h)*g*g.abs()/rho*v).sum(1)+.5*c.kin*gi*gi.abs()/self.ns['rho_in']+.5*c.kout*gf[:,-1]*gf[:,-1].abs()/rho[:,-1]
        rp=((gd*v).sum(1)+dpc-c.dpi_star)/c.dpi_star
        # Weighting exactly matches mean reductions; no target trajectories.
        return torch.cat([(2/(nt*n))**.5*rm.reshape(-1),(.5/(nt*n))**.5*re.reshape(-1),(20/nt)**.5*rp])
    def install(self,flat):
        pd=self.unpack(torch.as_tensor(flat,device=self.initial.device,dtype=self.initial.dtype))
        with torch.no_grad():
            for name,p in self.named:p.copy_(pd[name])


def lm_polish(ns,model,nt=12,max_nfev=80):
    problem=NeuralResidualVector(ns,model,nt)
    jacobian=torch.func.jacrev(problem,chunk_size=64)
    count=[0]
    def fun(x):
        count[0]+=1
        t=torch.as_tensor(x,device=problem.initial.device,dtype=problem.initial.dtype)
        y=problem(t).detach().cpu().numpy()
        if count[0]%10==0:print(f'  LM eval {count[0]} loss={np.dot(y,y):.3e}',flush=True)
        return y
    def jac(x):
        t=torch.as_tensor(x,device=problem.initial.device,dtype=problem.initial.dtype)
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            return jacobian(t).detach().cpu().numpy()
        finally:
            torch.set_num_threads(old_threads)
    result=least_squares(fun,problem.initial.cpu().numpy(),jac=jac,method='lm',max_nfev=max_nfev,
                         ftol=1e-13,xtol=1e-13,gtol=1e-13)
    problem.install(result.x)
    return dict(nfev=result.nfev,status=int(result.status),message=result.message)
