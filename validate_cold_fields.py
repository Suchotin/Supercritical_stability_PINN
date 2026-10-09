"""Evaluate actual saved neural fields and extra-time physical residuals."""
import os,json,argparse,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v13_exact_profile_cache import install_exact_profile_cache
p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--start',type=float,default=1798);p.add_argument('--end',type=float,default=1850);args=p.parse_args()
base=Path('/home/suchotin/pinn/Supercritical_stability_PINN');os.chdir(base)
n=json.loads((base/'pinn_v13_cold_ramp.ipynb').read_text());ns={'__name__':'validate_cold_fields'}
for c in n['cells'][:21]:
 if c['cell_type']=='code':exec(''.join(c['source']),ns)
install_exact_profile_cache(ns['NeuralProfile'])
d=Path(args.results);ck=torch.load(d/'continuous_networks.pt',map_location='cpu',weights_only=True)
assert ck['scenario']=='cold_ramp' and ck['pulse']==0
ic=ns['SteadyProfile'](ck['initial_g'],ck['initial_q'],ns);ic.shift=ck['initial_shift']
profile=ns['NeuralProfile'](ic);profile.ns=ns
z=torch.linspace(0,1,193,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
rows=[];times=[];residuals=[];t=0.;kt=ns['K_TIME']
for w,dt in zip(ck['windows'],ck['factors']):
 net=ns['SeparableMLP'](16,2).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(w)
 end=(t+dt)*kt
 if end>args.start and t*kt<args.end:
  model=ns['WindowPINN'](profile,t,dt,16,2,net,ns,'separable')
  ts=torch.linspace(max(t*kt,args.start),min(end,args.end),9,device=z.device,dtype=z.dtype).reshape(-1,1)
  zz=z.repeat(len(ts),1);tt=(ts/kt).repeat_interleave(len(z),0)
  with torch.no_grad():
   g,h,_=model(zz,tt);rho,_=ns['rho_chi'](ns['h_in']+ns['case_fv'].nspc*h)
   rows.append(rho.reshape(len(ts),len(z)).cpu().numpy()*ns['case_fv'].rho_pc)
  times.extend(ts[:,0].cpu().tolist())
  # Different temporal nodes from training and regular held-out acceptance.
  checks=t+dt*(torch.arange(47,device=z.device,dtype=z.dtype).reshape(-1,1)+.37)/47
  loss,parts,rr,_=ns['residual_stats'](ns,model,checks)
  residuals.append(dict(start=t*kt,end=end,loss=float(loss.detach()),maximum=[float(r.detach().abs().max()) for r in rr]))
 profile.append_window(net,dt);t+=dt
 if end>=args.end:break
if not rows:raise RuntimeError('Requested trained interval is not available')
rho=np.concatenate(rows);times=np.array(times)
times,indices=np.unique(times,return_index=True);rho=rho[indices]
np.savez_compressed(d/'cold_neural_density.npz',time=times,z=z[:,0].cpu().numpy(),rho=rho)
(d/'extra_time_residuals.json').write_text(json.dumps(residuals,indent=2))
fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
im=axes[0].pcolormesh(times,z[:,0].cpu().numpy(),rho.T,shading='auto',cmap='viridis')
fig.colorbar(im,ax=axes[0],label='Плотность, кг/м³')
trend=np.vander(times-times[0],3)@np.polyfit(times-times[0],rho,2)
delta=rho-trend
im=axes[1].pcolormesh(times,z[:,0].cpu().numpy(),delta.T,shading='auto',cmap='RdBu_r')
fig.colorbar(im,ax=axes[1],label='Плотность после удаления медленного тренда, кг/м³')
for ax in axes:ax.set(xlabel='Время от начала рампы, с',ylabel='z/L')
axes[0].set_title('Плотность из непрерывной нейронной функции: 193 произвольные координаты')
axes[1].set_title('Диагностика распространяющейся плотностной волны; тренд удалён только при анализе')
fig.savefig(d/'cold_density_wave.png',dpi=170)
print('FIELD_CHECK',dict(start=float(times[0]),end=float(times[-1]),max_extra_time_loss=max(r['loss'] for r in residuals)),flush=True)
