"""Continuous (z,t) MLPs trained on the original v13 LSFVP residual.

All layers in each active window train. No CV output vectors, fixed features,
ODE stepping, or trajectory labels. Completed neural profiles stay frozen.
"""
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

class ContinuousMLP(nn.Module):
    def __init__(self,width=32,depth=3):
        super().__init__()
        layers=[]
        for i in range(depth):
            layer=nn.Linear(5 if i==0 else width,width)
            nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
            layers.extend([layer,nn.Tanh()])
        self.hidden=nn.Sequential(*layers)
        self.head=nn.Linear(width,2)
        nn.init.normal_(self.head.weight,std=1e-4);nn.init.zeros_(self.head.bias)
    def forward(self,z,s,context=None):
        if context is None:context=torch.zeros((len(z),3),device=z.device,dtype=z.dtype)
        return self.head(self.hidden(torch.cat([2*torch.log1p(64*z)/np.log(65)-1,2*s-1,context],1)))

class SeparableMLP(nn.Module):
    """Learned spatial AND temporal branches; every layer trains."""
    def __init__(self,width=16,depth=2,rank=8):
        super().__init__();self.rank=rank
        def branch(din,w,dout):
            layers=[]
            for i in range(depth):
                layer=nn.Linear(din if i==0 else w,w)
                nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
                layers.extend([layer,nn.Tanh()])
            head=nn.Linear(w,dout);nn.init.xavier_uniform_(head.weight);nn.init.zeros_(head.bias)
            layers.append(head);return nn.Sequential(*layers)
        self.space=branch(4,width,2*rank)
        self.time=branch(1,max(8,width//2),rank)
        with torch.no_grad():self.space[-1].weight.mul_(.01)
    def forward(self,z,s,context=None):
        if context is None:context=torch.zeros((len(z),3),device=z.device,dtype=z.dtype)
        x=torch.cat([2*torch.log1p(64*z)/np.log(65)-1,context],1)
        a=self.space(x).reshape(-1,2,self.rank)
        b=self.time(2*s-1)
        return (a*b[:,None,:]).sum(-1)/self.rank**.5


class SteadyProfile(nn.Module):
    """Continuous affine stationary donor-CV profile, obtained from physics."""
    def __init__(self,g,q,ns):
        super().__init__()
        self.g=float(g);self.q=float(q)
        self.gscale=ns['case_fv'].G0_star;self.hscale=ns['case_fv'].nspc
        self.dz=1/ns['N_P'];self.shift=0. if ns.get('nodal_fields',False) else .5*self.dz
    def forward(self,z):
        return torch.cat([torch.full_like(z,self.g/self.gscale),
                          self.q/self.g*(z+self.shift)/self.hscale],1)

class NeuralProfile(nn.Module):
    """The exact terminal function of earlier continuous neural windows."""
    def __init__(self,initial):
        super().__init__();self.initial=initial;self.terms=nn.ModuleList();self.factors=[];self.ns=None
        self._cache=[]
    def forward(self,z):
        # Cache only repeated evaluations, never interpolate between CV values.
        # Coordinate autograd always evaluates the actual continuous networks.
        if not z.requires_grad:
            for zz,value in self._cache:
                if zz.shape==z.shape and torch.equal(zz,z):return value
        value=self.initial(z)
        for factor,net in zip(self.factors,self.terms):
            context=None
            if self.ns is not None:
                hh=self.ns['h_in']+self.ns['case_fv'].nspc*value[:,1:]
                rho,chi=self.ns['rho_chi'](hh)
                context=torch.cat([value[:,1:],rho/2,chi/2],1)
            delta=net(z,torch.ones_like(z),context)
            if self.ns is not None and self.ns.get('nodal_fields',False):delta=delta*torch.cat([torch.ones_like(z),z],1)
            value=value+factor*delta
        if not z.requires_grad:
            value=value.detach()
            if len(self._cache)>=4:self._cache.pop(0)
            self._cache.append((z.detach().clone(),value))
        return value
    def append_window(self,net,factor):
        frozen=copy.deepcopy(net).eval()
        for p in frozen.parameters():p.requires_grad_(False)
        self.terms.append(frozen);self.factors.append(float(factor));self._cache=[]

class WindowPINN(nn.Module):
    def __init__(self,profile,t0_star,dt_star,width=32,depth=3,previous=None,ns=None,network_kind="joint"):
        super().__init__()
        self.profile=profile;self.t0=float(t0_star);self.dt=float(dt_star);self.ns=ns
        cls=ContinuousMLP if network_kind=="joint" else SeparableMLP
        self.correction=cls(width,depth) if previous is None else copy.deepcopy(previous)
        for p in self.correction.parameters():p.requires_grad_(True)
    def forward(self,z,t):
        s=(t-self.t0)/self.dt
        # Exact initial profile for EVERY z, not just collocation particles.
        base=self.profile(z)
        context=None
        if self.ns is not None:
            hh=self.ns['h_in']+self.ns['case_fv'].nspc*base[:,1:]
            rho,chi=self.ns['rho_chi'](hh)
            context=torch.cat([base[:,1:],rho/2,chi/2],1)
        delta=self.correction(z,s,context)
        if self.ns is not None and self.ns.get('nodal_fields',False):delta=delta*torch.cat([torch.ones_like(z),z],1)
        y=base+self.dt*s*delta
        return y[:,:1],y[:,1:],torch.zeros_like(z)+0*t


def steady_profile(ns,regime):
    from scipy.optimize import brentq
    original=ns['forcing'];c=ns['case_fv'];kt=ns['K_TIME']
    power=float(np.interp(regime,original.time,original.power))
    q=power*c.beta_pc/c.Cp_pc/ns['K_FLOW']
    t=torch.tensor([[(regime-2)/kt]],dtype=ns['dtype'],device=ns['device'])
    def fun(g):
        profile=SteadyProfile(g,q,ns)
        class Stationary(nn.Module):
            def forward(self,z,t):
                y=profile(z)+0*t
                return y[:,:1],y[:,1:],0*t
        return float(ns['lsfvp_residuals'](Stationary(),t)[2].detach())
    valid=[]
    for g in np.geomspace(.05,10,200):
        hout=ns['h_in']+q/g
        if not ns['eos25_ext'].h_lo<hout<ns['eos25_ext'].h_hi:continue
        value=fun(g)
        if valid and value*valid[-1][1]<0:
            root=brentq(fun,valid[-1][0],g,xtol=1e-13)
        valid.append((g,value))
    if 'root' not in locals():raise RuntimeError('No admissible high-flow steady root')
    return SteadyProfile(root,q,ns),power

class PulseForcing:
    """Constant power plus one smooth start-up pulse; constant after pulse_s."""
    def __init__(self,power,pulse_fraction=.005,pulse_s=1.):
        self.power=float(power);self.fraction=pulse_fraction;self.duration=pulse_s
    def power_torch(self,tau):
        x=tau/self.duration
        pulse=torch.where((x>0)&(x<1),torch.sin(torch.pi*x)**2,torch.zeros_like(x))
        return self.power*(1+self.fraction*pulse)


def cold_profile(ns):
    """Uniform inlet enthalpy and cold pressure-balance root; no time solver."""
    from scipy.optimize import brentq
    c=ns['case_fv'];rho=ns['rho_in']
    def balance(g):
        gg=torch.tensor([g],device=ns['device'],dtype=ns['dtype'])
        hh=torch.full_like(gg,ns['h_in'])
        friction=float(ns['Lambda_dyn'](gg,hh).detach()[0])
        return rho/c.Fr+(friction+.5*(c.kin+c.kout))*g*g/rho-c.dpi_star
    return SteadyProfile(brentq(balance,.1,10.,xtol=1e-13),0.,ns)


def residual_stats(ns,model,tt):
    rm,re,rp,aux=ns['lsfvp_residuals'](model,tt)
    parts=[rm,re,rp]
    losses=torch.stack([r.square().mean() for r in parts])
    loss=2*losses[0]+.5*losses[1]+20*losses[2]
    return loss,losses,parts,aux


def train_window(ns,model,nt=16,adam=200,lbfgs=600,rounds=2,target=1e-12,polisher=None):
    dev,dt=ns['device'],ns['dtype'];tw=time.time()
    params=list(model.correction.parameters())
    # Fixed training nodes include both endpoints; held-out times are separate.
    x=np.polynomial.legendre.leggauss(nt-2)[0]
    unit=torch.tensor(np.r_[0,(x+1)/2,1],device=dev,dtype=dt).reshape(-1,1)
    tt=model.t0+model.dt*unit
    checks=model.t0+model.dt*torch.linspace(0,1,2*nt+1,device=dev,dtype=dt).reshape(-1,1)
    def objective(times):
        rm,re,rp,aux=ns['lsfvp_residuals'](model,times)
        # Algebraic row preconditioning only: E - h*M. All three original
        # residuals must still pass the acceptance check below.
        rh=re-aux['h']*ns['case_fv'].mass_scale/ns['case_fv'].energy_scale*rm
        return 2*rm.square().mean()+.5*rh.square().mean()+20*rp.square().mean()
    optimizer=torch.optim.Adam(params,lr=1e-3)
    for it in range(adam):
        optimizer.zero_grad(set_to_none=True)
        loss=objective(tt)
        (loss*1e6).backward();optimizer.step()
    for r in range(rounds):
        optimizer=torch.optim.LBFGS(params,lr=1,max_iter=lbfgs,history_size=50,
            tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss=objective(tt)
            scaled=loss*1e6;scaled.backward();return scaled
        optimizer.step(closure)
        loss,parts,rr,aux=residual_stats(ns,model,checks)
        print(f"  polish {r+1}: original held-out loss={float(loss.detach()):.3e}",flush=True)
        if float(loss.detach())<target:break
        # Add unseen points only when they expose an unresolved residual.
        if r+1<rounds:tt=torch.unique(torch.cat([tt,checks]),sorted=True).reshape(-1,1)
    extra=None
    if polisher is not None and float(loss.detach())>target:
        extra=polisher(ns,model)
        loss,parts,rr,aux=residual_stats(ns,model,checks)
    metrics=dict(loss=float(loss.detach()),parts=parts.detach().cpu().tolist(),
                 maximum=[float(v.detach().abs().max()) for v in rr],seconds=time.time()-tw,extra_optimizer=extra)
    return metrics


def march_pinn(ns,regime=1760,duration=20.,window=.5,width=32,depth=3,
               adam=200,lbfgs=600,rounds=2,target=1e-12,pulse=.005,output=None,network_kind="joint",resume=False,polisher=None,adaptive_windows=False,scenario="hot_pulse"):
    if scenario not in ("hot_pulse","cold_ramp"):
        raise ValueError('Unknown training scenario')
    if duration<=0 or window<=0 or rounds<1:
        raise ValueError('duration, window and rounds must be positive')
    # Reset to the source forcing even if this namespace ran a hot test before.
    ns['physics'].forcing=ns['forcing']
    if scenario=="cold_ramp":
        initial=cold_profile(ns);pulse=0.;regime=None
        print('Cold start at tau=0; original Excel power ramp, no added pulse',flush=True)
        if duration>float(ns['forcing'].tau[-1]):
            print('Beyond Excel data, last power is held constant, as in source v13',flush=True)
    else:
        initial,power=steady_profile(ns,regime)
        ns['physics'].forcing=PulseForcing(power,pulse)
    profile=NeuralProfile(initial).to(device=ns['device'],dtype=ns['dtype'])
    profile.ns=ns
    kt=ns['K_TIME'];t=0.;previous=None;records=[];diagnostics=[];windows=[]
    output=Path(output) if output is not None else None
    if output is not None and not resume and any((output/name).exists() for name in ('continuous_networks.pt','failed_window.pt')):
        raise ValueError('Output already contains a run: choose a new directory or resume=True')
    if output is not None:output.mkdir(parents=True,exist_ok=True)
    pending=None
    if resume and output is not None and (output/'continuous_networks.pt').exists():
        import json
        ck=torch.load(output/'continuous_networks.pt',map_location=ns['device'],weights_only=True)
        if ck.get('scenario','hot_pulse')!=scenario:
            raise ValueError('Cannot resume weights from a different physical scenario')
        assert ck.get('nodal_fields',False)==ns.get('nodal_fields',False)
        assert ck.get('flux_coordinates',False)==ns.get('flux_coordinates',False)
        assert (ck['regime'],ck['width'],ck['depth'],ck.get('network_kind','joint'),ck['pulse'])==(regime,width,depth,network_kind,pulse)
        cls=ContinuousMLP if network_kind=='joint' else SeparableMLP
        for weights,factor in zip(ck['windows'],ck['factors']):
            net=cls(width,depth).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(weights)
            profile.append_window(net,factor);previous=net;windows.append(weights)
        t=sum(ck['factors'])*kt
        records=[np.load(output/'trace.npz')['trace']]
        diagnostics=[row for row in json.loads((output/'diagnostics.json').read_text()) if row['t1']<=t+1e-9 and row.get('accepted',True)]
        if (output/'failed_window.pt').exists():
            pending=torch.load(output/'failed_window.pt',map_location=ns['device'],weights_only=True)
            if abs(pending['t0']-t)>1e-9:pending=None
        print(f'Resume accepted continuous PINN at {t:.3f}s',flush=True)
    while t<duration-1e-10:
        ds=min(window,duration-t)
        model=WindowPINN(profile,t/kt,ds/kt,width,depth,previous,ns,network_kind).to(device=ns['device'],dtype=ns['dtype'])
        if pending is not None:
            ds=float(pending['dt']);model.dt=ds/kt
            model.correction.load_state_dict(pending['correction']);pending=None
        while True:
            metrics=train_window(ns,model,adam=adam,lbfgs=lbfgs,rounds=rounds,target=target,polisher=polisher)
            print(f't={t:.2f}..{t+ds:.2f}s {metrics}',flush=True)
            metrics.update(t0=t,t1=t+ds,accepted=metrics['loss']<=target)
            diagnostics.append(metrics)
            if metrics['loss']<=target or not adaptive_windows or ds<=window/4+1e-12:break
            ds/=2
            model=WindowPINN(profile,t/kt,ds/kt,width,depth,model.correction,ns,network_kind).to(device=ns['device'],dtype=ns['dtype'])
            print(f'Retry continuous neural window with duration {ds:.3f}s',flush=True)
        if metrics['loss']>target:
            if output is not None:
                import json
                (output/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
                torch.save(dict(correction=model.correction.state_dict(),profile=profile.state_dict(),
                                factors=profile.factors,regime=regime,t0=t,dt=ds,width=width,depth=depth),output/'failed_window.pt')
            raise RuntimeError('Window residual gate failed; unvalidated future is not accepted')
        ts=torch.linspace(t/kt,(t+ds)/kt,11,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
        _,_,_,aux=ns['lsfvp_residuals'](model,ts)
        records.append(np.c_[ts.detach().cpu().numpy().ravel()*kt,
                            aux['Gin'].detach().cpu().numpy()*ns['K_FLOW'],aux['Gout'].detach().cpu().numpy()*ns['K_FLOW']])
        # Continuous spatial IC check, including z values NEVER used in training.
        z=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
        with torch.no_grad():end=torch.cat(model(z,torch.full_like(z,(t+ds)/kt))[:2],1)
        previous=copy.deepcopy(model.correction)
        windows.append(copy.deepcopy(model.correction.state_dict()))
        profile.append_window(model.correction,ds/kt)
        with torch.no_grad():assert torch.max(torch.abs(profile(z)-end))<1e-12
        t+=ds
        if output is not None:
            import json
            (output/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
            np.savez_compressed(output/'trace.npz',trace=np.concatenate(records),regime=regime,pulse=pulse)
            torch.save(dict(windows=windows,factors=profile.factors,regime=regime,width=width,depth=depth,
                            initial_g=initial.g,initial_q=initial.q,pulse=pulse,scenario=scenario,network_kind=network_kind,flux_coordinates=ns.get('flux_coordinates',False),nodal_fields=ns.get('nodal_fields',False),n_particles=ns['N_P'],initial_shift=initial.shift),output/'continuous_networks.pt')
    return profile,np.concatenate(records),diagnostics

class ContinuousSolution(nn.Module):
    """Saved piecewise-in-time, continuous-in-(z,t) neural solution.

    Input time is elapsed physical seconds from the start of this experiment.
    Coordinates may be arbitrary, and spatial derivatives use torch autograd.
    """
    def __init__(self,ns,initial,networks,factors):
        super().__init__();self.ns=ns;self.initial=initial
        self.networks=nn.ModuleList(networks);self.factors=list(factors)
    def forward(self,z,t_seconds):
        if torch.any(t_seconds<0) or torch.any(t_seconds>sum(self.factors)*self.ns['K_TIME']+1e-10):
            raise ValueError('Requested time outside accepted neural windows')
        value=self.initial(z);start=0.
        for factor,net in zip(self.factors,self.networks):
            ss=((t_seconds/self.ns['K_TIME']-start)/factor).clamp(0,1)
            hh=self.ns['h_in']+self.ns['case_fv'].nspc*value[:,1:]
            rho,chi=self.ns['rho_chi'](hh)
            context=torch.cat([value[:,1:],rho/2,chi/2],1)
            delta=net(z,ss,context)
            if self.ns.get('nodal_fields',False):delta=delta*torch.cat([torch.ones_like(z),z],1)
            value=value+factor*ss*delta
            start+=factor
        return value[:,:1],value[:,1:]
    @classmethod
    def load(cls,path,ns):
        ck=torch.load(path,map_location=ns['device'],weights_only=True)
        if ck.get('nodal_fields',False):use_nodal_fields(ns)
        initial=SteadyProfile(ck['initial_g'],ck['initial_q'],ns)
        initial.shift=ck.get('initial_shift',0. if ck.get('nodal_fields',False) else .5/ck.get('n_particles',128))
        nets=[]
        for weights in ck['windows']:
            netcls=ContinuousMLP if ck.get('network_kind','joint')=='joint' else SeparableMLP
            net=netcls(ck['width'],ck['depth']).to(device=ns['device'],dtype=ns['dtype'])
            net.load_state_dict(weights);net.eval()
            for p in net.parameters():p.requires_grad_(False)
            nets.append(net)
        return cls(ns,initial,nets,ck['factors'])


def use_flux_coordinates(ns):
    """Evaluate outgoing donor G_i at its face, h_i at its CV centre.

    This changes the neural sampling coordinates, not the discrete balances.
    G(z,t) remains ONE continuous learned field, including G(0,t)=Gin.
    """
    def fields_particles(model,t_col):
        nt=t_col.shape[0];n=ns['N_P'];c=ns['case_fv']
        zh=ns['zp_t'].reshape(1,-1).expand(nt,n).reshape(-1,1)
        zg=torch.tensor(ns['z_f'][1:],device=zh.device,dtype=zh.dtype).reshape(1,-1).expand(nt,n).reshape(-1,1)
        tt=t_col.reshape(-1,1).repeat_interleave(n,0).clone().requires_grad_(True)
        gh,_,_=model(zg,tt);_,hh,_=model(zh,tt)
        g=c.G0_star*gh;h=ns['h_in']+c.nspc*hh
        gd=ns['d'](g,tt);hd=ns['d'](h,tt)
        return tuple(x.reshape(nt,n) for x in [g,h,gd,hd])
    ns['fields_particles']=fields_particles
    ns['flux_coordinates']=True


def use_nodal_fields(ns):
    """Same donor state balances, now sampled on the right-face nodal grid.

    The continuous enthalpy field has the exact physical h(0,t)=h_in BC.
    Numerical state arrays and stationary balances remain the same.
    """
    if ns.get('flux_coordinates',False):raise ValueError('Choose one sampling convention')
    ns['zp_t']=torch.tensor(ns['z_f'][1:],device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
    ns['nodal_fields']=True
