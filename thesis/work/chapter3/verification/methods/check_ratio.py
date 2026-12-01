"""Compare two similar damped/growing oscillations via the ratio of analytic signals r=z_P/z_I."""
import numpy as np
from scipy.signal import hilbert
T0=5.0; w0=2*np.pi/T0; dt=0.02
t=np.arange(0,15*T0,dt)
for s0 in [-0.03*w0, +0.02*w0]:
    dS, dW = 1e-3, 1e-3*w0
    xI=np.exp(s0*t)*np.cos(w0*t+0.3)
    xP=1.02*np.exp((s0+dS)*t)*np.cos((w0+dW)*t+0.3+0.01)
    zI=hilbert(xI); zP=hilbert(xP)
    m=(t>2*T0)&(t<t[-1]-2*T0)
    # individual pointwise estimates then difference (regressed)
    sI=np.polyfit(t[m],np.log(np.abs(zI[m])),1)[0]; sP=np.polyfit(t[m],np.log(np.abs(zP[m])),1)[0]
    wI=np.polyfit(t[m],np.unwrap(np.angle(zI[m])),1)[0]; wP=np.polyfit(t[m],np.unwrap(np.angle(zP[m])),1)[0]
    r=zP/zI
    dS_r=np.polyfit(t[m],np.log(np.abs(r[m])),1)[0]; dW_r=np.polyfit(t[m],np.unwrap(np.angle(r[m])),1)[0]
    print(f"s0/w0={s0/w0:+.2f}: true dS={dS:.1e}, dW/w0={dW/w0:.1e} | individual: sI-s0={sI-s0:+.1e}, dS={sP-sI:.3e}, dW/w0={(wP-wI)/w0:.3e} | ratio: dS={dS_r:.3e}, dW/w0={dW_r/w0:.3e}")
