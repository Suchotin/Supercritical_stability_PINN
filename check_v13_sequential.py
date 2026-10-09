"""Check the new implementation against the ACTUAL attached torch residual."""
from run_v13_sequential import load_v13
from v13_sequential import V13System,TimeFeatures
import numpy as np
import torch
ns=load_v13();s=V13System(ns);n=s.n
rng=np.random.default_rng(123)
y,q=s.steady(1760);y+=rng.normal(0,1e-4,len(y));yd=rng.normal(0,1e-3,len(y))
t0=(1760-2)/s.kt
class LocalField(torch.nn.Module):
    def forward(self,z,t):
        idx=torch.floor(z*n).long().clamp(0,n-1).reshape(-1)
        Y=torch.as_tensor(y);DY=torch.as_tensor(yd)
        tt=t.reshape(-1)-t0
        g=Y[idx]+tt*DY[idx];h=Y[n+idx]+tt*DY[n+idx]
        g=torch.where(z.reshape(-1)==0,Y[-1]+tt*DY[-1],g)
        return (g/s.c.G0_star).reshape(-1,1),((h-s.hin)/s.c.nspc).reshape(-1,1),torch.zeros_like(z)
r=ns['lsfvp_residuals'](LocalField(),torch.tensor([[t0]],dtype=torch.float64))
rt=np.concatenate([x.detach().numpy().ravel() for x in r[:3]])
rn,j,m=s.residual(y,yd,q,True)
err=np.max(np.abs(rt-rn));print('actual torch residual parity:',err)
assert err<2e-10
v=rng.normal(size=len(y));dv=rng.normal(size=len(y));eps=1e-7
fd=(s.residual(y+eps*v,yd+eps*dv,q)-s.residual(y-eps*v,yd-eps*dv,q))/(2*eps)
jerr=np.max(np.abs(fd-(j@v+m@dv)))/np.max(np.abs(fd))
print('Jacobian relative directional error:',jerr);assert jerr<2e-6
f=TimeFeatures();assert np.max(np.abs(f.basis([0])[0]))==0
print('hard initial condition: exact zero basis PASS')

# Verify trained windows through original autograd / LSFVP residual, including
# every temporal join. Constant power is the only changed forcing in this test.
from pathlib import Path
import dataclasses
path=Path('results_v13_sequential/n128_t1760_dt0.5.npz')
if path.exists():
    data=np.load(path);f=TimeFeatures(int(data['k']))
    ns['physics'].forcing=dataclasses.replace(ns['forcing'],power=np.full_like(ns['forcing'].power,np.interp(1760,ns['forcing'].time,ns['forcing'].power)))
    class SavedWindow(torch.nn.Module):
        def __init__(self,i):
            super().__init__();self.i=i
        def forward(self,z,t):
            i=self.i
            tau=t*s.kt/data['widths'][i]
            b=torch.tanh(tau*torch.tensor(f.a)+torch.tensor(f.b))-torch.tanh(torch.tensor(f.b))
            state=torch.tensor(data['starts'][i])+b@torch.tensor(f.C)@torch.tensor(data['weights'][i])
            idx=torch.floor(z*n).long().clamp(0,n-1)
            g=state.gather(1,idx);h=state.gather(1,n+idx)
            g=torch.where(z==0,state[:,-1:],g)
            return g/s.c.G0_star,(h-s.hin)/s.c.nspc,torch.zeros_like(z)
    maxres=0.;maxjoin=0.
    for i in range(len(data['weights'])):
        tt=torch.linspace(0,float(data['widths'][i])/s.kt,9).reshape(-1,1)
        rr=ns['lsfvp_residuals'](SavedWindow(i),tt)
        maxres=max(maxres,*[float(r.detach().abs().max()) for r in rr[:3]])
        endpoint=data['starts'][i]+f.basis([1])[0][0]@data['weights'][i]
        maxjoin=max(maxjoin,float(np.max(np.abs(endpoint-data['y'][i+1]))))
    print('Trained-window ACTUAL LSFVP max residual:',maxres)
    print('All accepted window joins:',maxjoin)
    assert maxres<2e-7
    assert maxjoin<1e-12
