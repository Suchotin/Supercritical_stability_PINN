import numpy as np
from scipy.signal import hilbert
from scipy.integrate import cumulative_trapezoid as ctz
T0=5.0; w0=2*np.pi/T0; dt=0.02
t=np.arange(0,600,dt); tc,s1,w1=300.0,1e-4,-1e-4
sig_true=s1*(t-tc); om_true=w0+w1*(t-tc)
lnA=ctz(sig_true,t,initial=0.0); phi=ctz(om_true,t,initial=0.0)
osc=1e-2*np.exp(lnA-lnA.max())*np.cos(phi)
n=len(osc); k=n//2
z=hilbert(np.concatenate([osc[k:0:-1],osc,osc[-2:-k-2:-1]]))[k:k+n]
A=np.abs(z); sig=np.gradient(np.log(A),t); om=np.gradient(np.unwrap(np.angle(z)),t)
for tq in [50,100,150,200,250,280,300,320,350,400,450,500,550]:
    sel=(t>tq-10)&(t<tq+10)
    print(f"t={tq:4d}  A/Amax={A[sel].mean()/A.max():.1e}  max|dsig|={np.max(np.abs(sig[sel]-sig_true[sel])):.1e}  max|dom|/w0={np.max(np.abs(om[sel]-om_true[sel]))/w0:.1e}")
