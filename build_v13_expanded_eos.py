"""Extend v13's cold density/viscosity tables using IAPWS-IF97 and R12-08.
Original hot polynomial coefficients and original viscosity nodes are preserved.
"""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import CubicSpline,PPoly
from iapws import IAPWS97
import iapws
from v13_parametric_neural import Physics
source=Path('v13_parametric_physics.npz');old=np.load(source)
data={k:old[k].copy() for k in old.files};meta=json.loads(str(data['meta']))
knots=data['h_grid'];co=data['rho_coeffs'];join=float(knots[0]);hmin=300000.
newh=np.linspace(hmin,join,int((join-hmin)/1000)+1)
states=[IAPWS97(P=25,h=float(h)/1000) for h in newh]
rho=np.array([s.rho for s in states]);deriv=np.array([-s.rho*s.alfav/(s.cp*1000) for s in states])
rho[-1]=co[3,0]
spline=CubicSpline(newh,rho,bc_type=((1,float(deriv[0])),(1,float(co[2,0]))))
data['h_grid']=np.r_[newh[:-1],knots]
data['rho_coeffs']=np.concatenate([spline.c,co],axis=1)
mu0=float(data['mu_h'][0]);muh=np.linspace(hmin,mu0,int((mu0-hmin)/1000)+1)
muv=np.array([IAPWS97(P=25,h=float(h)/1000).mu for h in muh])
data['mu_h']=np.r_[muh[:-1],data['mu_h']]
data['mu_v']=np.r_[muv[:-1],data['mu_v']]
scale=meta['Cp_pc']/meta['beta_pc']
meta['h_lo']=(hmin-meta['h_pc'])/scale
meta['rho_lo']=float(rho[0]/meta['rho_pc'])
meta['chi_lo']=float(deriv[0]*scale/meta['rho_pc'])
data['meta']=np.array(json.dumps(meta))
target=Path('v13_parametric_physics_iapws_cold.npz');np.savez_compressed(target,**data)
ph=Physics(target);before=Physics(source)
# Independent off-grid validation in the newly physical cold interval.
testh=np.linspace(hmin+333,900000-271,607)
test=[IAPWS97(P=25,h=float(h)/1000) for h in testh]
hs=torch.tensor((testh-meta['h_pc'])/scale,requires_grad=True)
r,ch=ph.rho_chi(hs)
rref=np.array([s.rho/meta['rho_pc'] for s in test]);cref=np.array([-s.rho*s.alfav/(s.cp*1000)*scale/meta['rho_pc'] for s in test])
rerr=float(np.max(np.abs(r.detach().numpy()/rref-1)))
cerr=float(np.max(np.abs(ch.detach().numpy()/cref-1)))
derivative_error=float((torch.autograd.grad(r.sum(),hs)[0]-ch).abs().max().detach())
muinterp=np.interp(testh,data['mu_h'],data['mu_v']);muref=np.array([s.mu for s in test]);muerr=float(np.max(np.abs(muinterp/muref-1)))
# No modifications to the old active hot EOS, including its high-h tail.
hot=torch.linspace(before.c['h_lo'],8,5001)
a=before.rho_chi(hot);b=ph.rho_chi(hot)
hot_error=max(float((x-y).abs().max()) for x,y in zip(a,b))
friction_hot_error=float((before.friction(torch.ones_like(hot)*2,hot)-ph.friction(torch.ones_like(hot)*2,hot)).abs().max())
join_r=float(abs(spline(join)-co[3,0]));join_d=float(abs(spline(join,1)-co[2,0]));join_d2=float(abs(spline(join,2)-2*co[1,0]))
assert rerr<1e-7 and cerr<1e-5 and muerr<1e-4
assert derivative_error<1e-12 and hot_error<1e-12 and friction_hot_error<1e-12
assert bool((r>0).all()) and bool((ch<0).all())
report=dict(formulations={'density':'IAPWS-IF97 R7-97(2012)','viscosity':'IAPWS R12-08 industrial use (as in IAPWS97.mu)'},
 sources=['https://www.iapws.org/relguide/IF97-Rev.html','https://www.iapws.org/relguide/viscosity.html'],
 package_version=iapws.__version__,pressure_MPa=25,h_min_J_kg=hmin,h_star_min=meta['h_lo'],T_min_K=states[0].T,
 old_boundary_h_star=before.c['h_lo'],old_boundary_T_K=IAPWS97(P=25,h=(meta['h_pc']+scale*before.c['h_lo'])/1000).T,
 max_relative_rho_error=rerr,max_relative_chi_error=cerr,max_relative_mu_error=muerr,
 rho_autograd_error=derivative_error,old_hot_density_chi_absolute_error=hot_error,old_hot_friction_absolute_error=friction_hot_error,
 join_rho_jump=join_r,join_drho_dh_jump=join_d,join_d2rho_dh2_jump=join_d2,
 original_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),expanded_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
 note='Physical range expanded downwards; old h_hi and high tail unchanged. A numerical guard tail still exists below h*=h_star_min, outside configured inlet range.')
Path('expanded_eos_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
# Focused plots of the old artificial boundary and newly covered cold states.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
hh=torch.linspace(-2.65,-1.9,1501);rr0,cc0=before.rho_chi(hh);rr1,cc1=ph.rho_chi(hh)
fig,ax=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
for axis,oldv,newv,label in zip(ax,[rr0,cc0,before.friction(torch.ones_like(hh)*2.7,hh)],[rr1,cc1,ph.friction(torch.ones_like(hh)*2.7,hh)],['Плотность ρ*','Производная dρ*/dh*','Коэффициент трения Λ']):
 axis.plot(-hh,oldv,label='Прежняя таблица и продолжение',ls='--');axis.plot(-hh,newv,label='Расширение по IAPWS')
 axis.axvline(-before.c['h_lo'],color='gray',lw=.8);axis.set(xlabel='−h* (на холодном входе = Nspc)',ylabel=label);axis.grid(alpha=.2)
ax[0].legend(fontsize=7)
fig.savefig('expanded_eos_cold_comparison.png',dpi=170)
