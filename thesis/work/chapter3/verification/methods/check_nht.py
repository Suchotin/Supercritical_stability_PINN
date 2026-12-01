import numpy as np
from scipy.signal import hilbert, find_peaks
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid as ctz
T0=5.0; w0=2*np.pi/T0; dt=0.02
t=np.arange(0,600,dt); tc,s1,w1=300.0,1e-4,-1e-4
sig_true=s1*(t-tc); om_true=w0+w1*(t-tc)
lnA=ctz(sig_true,t,initial=0.0); phi=ctz(om_true,t,initial=0.0)
osc=1e-2*np.exp(lnA-lnA.max())*np.cos(phi)
def env_spline(y):
    pk,_=find_peaks(np.abs(y))
    # parabolic refinement of peak positions/heights
    tp=[];hp=[]
    for p in pk:
        if 0<p<len(y)-1:
            a,b,c=np.abs(y[p-1]),np.abs(y[p]),np.abs(y[p+1])
            d=0.5*(a-c)/(a-2*b+c); tp.append(t[p]+d*dt); hp.append(b-0.25*(a-c)*d)
    cs=CubicSpline(tp,np.log(hp))
    return np.exp(cs(t)), cs
y=osc.copy(); e_tot=np.ones_like(t)
for it in range(3):
    e,cs=env_spline(y); y=y/e; e_tot*=e
n=len(y); k=n//2
z=hilbert(np.concatenate([y[k:0:-1],y,y[-2:-k-2:-1]]))[k:k+n]
om=np.gradient(np.unwrap(np.angle(z)),t)
# direct quadrature (Huang et al. 2009): phase = arccos(y) with sign from derivative
yc=np.clip(y,-1,1); dq=np.unwrap(np.where(np.gradient(y,t)<=0, np.arccos(yc), 2*np.pi-np.arccos(yc)))
om_dq=np.gradient(dq,t)
sig=np.gradient(np.log(e_tot),t)
for tq in [100,200,280,300,320,400,500]:
    sel=(t>tq-10)&(t<tq+10)
    print(f"t={tq}: NHT max|dsig|={np.max(np.abs(sig[sel]-sig_true[sel])):.1e} 1/s, max|dom|/w0={np.max(np.abs(om[sel]-om_true[sel]))/w0:.1e}; median|dom|/w0 DQ={np.median(np.abs(om_dq[sel]-om_true[sel]))/w0:.1e}")
