"""Sequential fixed-feature neural collocation of the v13 positive-flow DAE.

No trajectory labels. Spatial unknowns are the original donor CV states; the
local time network has fixed tanh hidden units and trainable linear outputs.
Newton trains those outputs on balance residuals, with hard window ICs.
"""
import numpy as np
from scipy import sparse, linalg
from scipy.sparse.linalg import spsolve
from scipy.optimize import brentq

class V13System:
    def __init__(self, ns, n=128):
        self.ns, self.c, self.n = ns, ns['case_fv'], n
        self.v = np.full(n, 1/n)
        self.kt, self.kg = ns['K_TIME'], ns['K_FLOW']
        self.hin = ns['h_in']
        eos, c = ns['eos'], self.c
        self.hk = (eos.h_grid-c.h_pc)*c.beta_pc/c.Cp_pc
        from scipy.interpolate import CubicSpline
        # Reconstruct the exact original cubic, not the TempaFV retabulation.
        self.sp = CubicSpline(self.hk, eos.rho_grid/c.rho_pc)
        self.mu_h = ns['mu_spline'].h_grid
        self.mu_v = ns['mu_spline'].mu_grid
        self.lo, self.hi = ns['eos25_ext'].h_lo, ns['eos25_ext'].h_hi
        self.rin = float(self.sp(self.hin))
        self.scale = np.r_[np.full(n,c.mass_scale),np.full(n,c.energy_scale),c.dpi_star]
        self.D = sparse.diags([1/self.v,-1/self.v[1:]],[0,-1],shape=(n,n),format='csr')
        self.bc = np.zeros((n,1)); self.bc[0,0] = -1/self.v[0]

    def thermo(self,h):
        if np.any((h<self.lo)|(h>self.hi)):
            raise ValueError('Outside original EOS interior: stop; no tail-based DWO claim.')
        return self.sp(h),self.sp(h,1),self.sp(h,2)

    def friction(self,g,h):
        c=self.c
        mu=np.interp(c.h_pc+c.Cp_pc/c.beta_pc*h,self.mu_h,self.mu_v)
        re=np.maximum(c.rho_pc*c.w0*np.sqrt(g*g+1e-12)*c.Dh/mu,1.)
        s=1/(1+np.exp(np.clip(-(re-2300)/200,-700,700)))
        return ((1-s)*64/re+s*0.3164/re**.25)*c.L/(2*c.Dh)

    def pressure(self,g,h,gi):
        rho,_,_=self.thermo(h); c=self.c
        return np.sum((rho/c.Fr+self.friction(g,h)*g*g/rho)*self.v)+.5*c.kin*gi**2/self.rin+.5*c.kout*g[-1]**2/rho[-1]

    def power(self,t_s):
        f=self.ns['forcing']
        if not 2.0 <= t_s <= f.time[-1]:
            raise ValueError('Power requested outside measured forcing interval')
        return np.interp(t_s,f.time,f.power)*self.c.beta_pc/self.c.Cp_pc/self.kg

    def residual(self,y,yd,q,jac=False):
        n,c=self.n,self.c
        g,h,gi=y[:n],y[n:2*n],y[-1]
        gd,hd=yd[:n],yd[n:2*n]
        if np.min(g)<=0 or gi<=0:
            raise ValueError('Reverse flow: positive-flow donor branch is no longer applicable')
        rho,chi,ch2=self.thermo(h)
        rm=chi*hd+self.D@g+self.bc[:,0]*gi
        re=(rho+h*chi)*hd+self.D@(g*h)+self.bc[:,0]*gi*self.hin-q
        rp=np.dot(self.v,gd)+self.pressure(g,h,gi)-c.dpi_star
        r=np.r_[rm,re,rp]/self.scale
        if not jac:return r
        diag=sparse.diags
        # Local pressure derivatives; EOS and viscosity are the original closures.
        eps=1e-6
        pg=(self.friction(g+eps,h)*(g+eps)**2-self.friction(g-eps,h)*(g-eps)**2)/(2*eps)/rho*self.v
        ph=(self.friction(g,h+eps)/self.sp(h+eps)-self.friction(g,h-eps)/self.sp(h-eps))/(2*eps)*g*g*self.v+chi*self.v/c.Fr
        pg[-1]+=c.kout*g[-1]/rho[-1]
        ph[-1]-=.5*c.kout*g[-1]**2*chi[-1]/rho[-1]**2
        j=sparse.bmat([[self.D,diag(ch2*hd),sparse.csr_matrix(self.bc)],
            [self.D@diag(h),diag((2*chi+h*ch2)*hd)+self.D@diag(g),sparse.csr_matrix(self.bc*self.hin)],
            [sparse.csr_matrix(pg[None,:]),sparse.csr_matrix(ph[None,:]),sparse.csr_matrix([[c.kin*gi/self.rin]])]],format='csr')
        z=sparse.csr_matrix((n,n)); b=sparse.csr_matrix((n,1))
        m=sparse.bmat([[z,diag(chi),b],[z,diag(rho+h*chi),b],
            [sparse.csr_matrix(self.v[None,:]),sparse.csr_matrix((1,n)),sparse.csr_matrix((1,1))]],format='csr')
        scale=diag(1/self.scale)
        return r,scale@j,scale@m

    def steady(self,t_s):
        q=self.power(t_s)
        def state(g):return np.r_[np.full(self.n,g),self.hin+q*np.cumsum(self.v)/g,g]
        def f(g):
            y=state(g)
            return self.pressure(y[:self.n],y[self.n:2*self.n],g)-self.c.dpi_star
        gs=np.geomspace(.05,10,500); roots=[]
        last=None
        for g in gs:
            try: val=f(g)
            except ValueError: last=None;continue
            if last is not None and val*last[1]<0:roots.append(brentq(f,last[0],g,xtol=1e-13))
            last=(g,val)
        if not roots:raise RuntimeError('No physical steady root')
        y=state(max(roots)) # high-flow branch, not selected by stability sign
        assert np.max(np.abs(self.residual(y,np.zeros_like(y),q)))<1e-9
        return y,q

    def consistent(self,y,q):
        """Project only algebraic fluxes, keeping h and Gin unchanged."""
        y=y.copy();n=self.n;h=y[n:2*n];rho,chi,_=self.thermo(h)
        previous=y[-1];hp=self.hin
        for i in range(n):
            hd=(q-previous*(h[i]-hp)/self.v[i])/rho[i]
            y[i]=previous-chi[i]*hd*self.v[i]
            previous=y[i];hp=h[i]
        return y

    def mode(self,y,q):
        _,j,m=self.residual(y,np.zeros_like(y),q,True)
        w,vl,vr=linalg.eig(-j.toarray(),m.toarray(),left=True,right=True)
        good=np.flatnonzero(np.isfinite(w)&(w.imag>1e-6)&(np.abs(w)<1e6))
        if not len(good):raise RuntimeError('No oscillatory eigenmode')
        k=good[np.argmax(w[good].real)]
        return w[k]/self.kt,vr[:,k],vl[:,k].conj()@m.toarray()

class TimeFeatures:
    """y(s)=y0+[tanh(a*s+b)-tanh(b)] C W; C improves conditioning."""
    def __init__(self,k=8):
        self.k=k
        self.a=np.linspace(.7,1.4,k)
        self.b=np.linspace(-1.4,.5,k)
        from scipy.special import roots_jacobi
        x,_=roots_jacobi(k-1,1,0)
        self.nodes=np.r_[(x+1)/2,1.]
        # Orthogonalize derivatives once; transformation is fixed, not data-fit.
        d=self.raw(self.nodes)[1]
        self.C=np.linalg.inv(d)
    def raw(self,s):
        z=np.asarray(s).reshape(-1,1)*self.a+self.b
        th=np.tanh(z)
        return th-np.tanh(self.b),self.a*(1-th*th)
    def basis(self,s):
        b,d=self.raw(s);return b@self.C,d@self.C


def fit_window(sys,y0,t0,dt,q,features,tol=1e-10,check_tol=1e-7):
    """Train output weights against the unchanged mass/energy/momentum DAE."""
    k=features.k; d=len(y0); ds=dt/sys.kt
    b,bd=features.basis(features.nodes); bd=bd/ds
    w=np.zeros((k,d))
    def evaluate(w,jac=False):
        yy=y0+b@w; yd=bd@w
        rr=[]; js=[]; ms=[]
        for i in range(k):
            qi=q(t0+dt*features.nodes[i]) if callable(q) else q
            z=sys.residual(yy[i],yd[i],qi,jac)
            if jac:r,j,m=z;js.append(j);ms.append(m)
            else:r=z
            rr.append(r)
        if not jac:return np.array(rr)
        # Feature-major weights; time-major equations.
        mat=sparse.bmat([[b[i,j]*js[i]+bd[i,j]*ms[i] for j in range(k)] for i in range(k)],format='csc')
        return np.array(rr),mat
    for it in range(14):
        r,j=evaluate(w,True); err=np.max(np.abs(r))
        if err<tol:break
        dw=spsolve(j,-r.ravel()).reshape(k,d)
        if not np.isfinite(dw).all():raise RuntimeError('Nonfinite weight update')
        for step in 2.**-np.arange(12):
            try:rnew=evaluate(w+step*dw)
            except ValueError:continue
            if np.linalg.norm(rnew)<np.linalg.norm(r):w+=step*dw;break
        else:raise RuntimeError('Window optimizer line search failed')
    else:raise RuntimeError('Window training did not converge')
    s=np.linspace(0,1,4*k+1); bv,dv=features.basis(s)
    yy=y0+bv@w; yd=dv@w/ds
    residual=np.array([sys.residual(y,der,q(t0+dt*u) if callable(q) else q) for u,y,der in zip(s,yy,yd)])
    held=float(np.max(np.abs(residual)))
    if held>check_tol:raise RuntimeError(f'Unseen-time residual {held:.3e} > {check_tol:.3e}')
    return yy[-1],w,held,it


def march(sys,y0,duration,q,dt=.5,k=8,check_tol=1e-7,progress=True,breakpoints=None):
    features=TimeFeatures(k); y=y0.copy(); t=0.; rows=[y.copy()]; times=[0.]
    weights=[]; starts=[]; widths=[]; errors=[]; retries=0
    while t<duration-1e-10:
        step=min(dt,duration-t)
        if breakpoints is not None:
            future=np.asarray(breakpoints)[np.asarray(breakpoints)>t+1e-10]
            if len(future):step=min(step,float(future[0]-t))
        minimum=step/128
        while True:
            try:yn,w,err,it=fit_window(sys,y,t,step,q,features,check_tol=check_tol);break
            except (RuntimeError,ValueError):
                step/=2;retries+=1
                if step<minimum:
                    raise RuntimeError(f"Window failed at t={t:.12g}s, dt={step*2:.3g}s")
        starts.append(y.copy());weights.append(w.copy());widths.append(step);errors.append(err)
        # Freeze numerical values, never retain/retrain earlier graphs.
        y=yn.copy();t+=step;times.append(t);rows.append(y.copy())
        if progress and len(weights)%20==0:print(f'  neural t={t:.2f}s windows={len(weights)} residual={err:.2e}',flush=True)
    return dict(t=np.array(times),y=np.array(rows),weights=np.array(weights),starts=np.array(starts),
                widths=np.array(widths),errors=np.array(errors),retries=retries,k=k)


def modal_metrics(run,y0,projection,fit_start=5.,fit_end=None):
    t=run['t'];a=(run['y']-y0)@projection
    mask=(t>=fit_start)&(np.abs(a)>1e-13)
    if fit_end is not None:mask&=t<=fit_end
    if mask.sum()<10:raise RuntimeError('Insufficient modal signal')
    growth=np.polyfit(t[mask],np.log(np.abs(a[mask])),1)[0]
    omega=np.polyfit(t[mask],np.unwrap(np.angle(a))[mask],1)[0]
    return dict(sigma=float(growth),period=float(2*np.pi/abs(omega)))


def reduced_state(sys,h,integral_g,q):
    """Independent method-of-lines elimination, valid for positive donor flow."""
    rho,chi,_=sys.thermo(h)
    dh=h-np.r_[sys.hin,h[:-1]]
    alpha=1+chi/rho*dh
    aa=np.cumprod(alpha)
    if np.min(np.abs(aa))<1e-12:raise ValueError('Singular flux elimination')
    bb=aa*np.cumsum((-chi/rho*q*sys.v)/aa)
    gi=(integral_g-np.dot(sys.v,bb))/np.dot(sys.v,aa)
    g=aa*gi+bb
    hd=(q-np.r_[gi,g[:-1]]*dh/sys.v)/rho
    return np.r_[g,h,gi],hd


def independent_reference(sys,initial,times,q,rtol=1e-9,atol=1e-11):
    from scipy.integrate import solve_ivp
    n=sys.n
    def rhs(t,u):
        qi=q(t) if callable(q) else q
        y,hd=reduced_state(sys,u[:n],u[-1],qi)
        if np.min(y[:n])<=0 or y[-1]<=0:raise ValueError('Reverse flow')
        jd=sys.c.dpi_star-sys.pressure(y[:n],y[n:2*n],y[-1])
        return np.r_[hd,jd]/sys.kt
    u0=np.r_[initial[n:2*n],np.dot(sys.v,initial[:n])]
    sol=solve_ivp(rhs,(times[0],times[-1]),u0,method='Radau',t_eval=times,rtol=rtol,atol=atol)
    if not sol.success:raise RuntimeError(sol.message)
    return np.array([reduced_state(sys,u[:n],u[-1],q(t) if callable(q) else q)[0] for t,u in zip(sol.t,sol.y.T)])


def sample_run(run,times):
    """Evaluate saved neural weights, without interpolating a reference curve."""
    times=np.asarray(times)
    edges=np.r_[0,np.cumsum(run['widths'])]
    if np.any(times<0) or np.any(times>edges[-1]+1e-9):raise ValueError('Outside trained time interval')
    idx=np.searchsorted(edges[1:],times,side='right').clip(0,len(run['widths'])-1)
    f=TimeFeatures(int(run['k']));result=np.empty((len(times),run['starts'].shape[1]))
    for i in np.unique(idx):
        mask=idx==i;s=(times[mask]-edges[i])/run['widths'][i]
        result[mask]=run['starts'][i]+f.basis(s)[0]@run['weights'][i]
    return result
