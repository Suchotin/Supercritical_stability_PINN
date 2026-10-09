import json,itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
r=json.loads(Path('churkin_domain_proposal.json').read_text());p=np.array(r['benchmarks']);bounds=np.array(r['bounds']);u=(p-bounds[:,0])/(bounds[:,1]-bounds[:,0]);h=ConvexHull(u)
r['triangles']=h.simplices.tolist();r['status']='approved_not_yet_applied';Path('churkin_domain_proposal.json').write_text(json.dumps(r,indent=2))
physical=p.copy();physical[:,2]/=1000
bad=np.array([.8892719928920269,19.28181994218379,106540.36858608127]);badplot=bad.copy();badplot[2]/=1000
blue='#6486a8';green='#13856b';red='#c34839';ink='#263442'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':15,'axes.labelsize':13,'axes.edgecolor':'#bdc6ce','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'figure.facecolor':'white','savefig.facecolor':'white'})
vertices=np.array(list(itertools.product([.5,2.5],[2,20],[21.336,106.680])))
faces=[]
for axis in range(3):
 for val in np.unique(vertices[:,axis]):
  ids=np.where(vertices[:,axis]==val)[0];other=[j for j in range(3) if j!=axis];vv=vertices[ids];center=vv[:,other].mean(0);angle=np.arctan2(vv[:,other[1]]-center[1],vv[:,other[0]]-center[0]);faces.append(vv[np.argsort(angle)])
fig=plt.figure(figsize=(13,6.3))
for i,title in enumerate(['Раньше: весь прямоугольный диапазон','Выбрано: область между 8 случаями']):
 ax=fig.add_subplot(1,2,i+1,projection='3d');ax.set_title(title,pad=17)
 ax.add_collection3d(Poly3DCollection(faces,facecolor=blue,alpha=.055 if i==0 else .018,edgecolor=blue,linewidth=.65))
 if i:ax.add_collection3d(Poly3DCollection([physical[s] for s in h.simplices],facecolor=green,alpha=.28,edgecolor=green,linewidth=1.1))
 ax.scatter(*physical.T,color=ink,s=43,edgecolors='white',linewidths=.65,depthshade=False)
 ax.scatter(*badplot,color=red,marker='x',s=125,linewidths=2.5,depthshade=False)
 ax.set(xlim=(.5,2.5),ylim=(2,20),zlim=(21.336,106.68));ax.set_xlabel('N_SPC',labelpad=10);ax.set_ylabel('K_out',labelpad=10);ax.set_zlabel('Q₁₀, кВт',labelpad=10)
 ax.set_xticks([.5,1,1.5,2,2.5]);ax.set_yticks([2,10,20]);ax.set_zticks([21,43,64,85,107]);ax.tick_params(labelsize=11,pad=2);ax.view_init(elev=23,azim=-56);ax.set_box_aspect((1,1,1))
 for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.pane.fill=False
legend=[plt.Line2D([],[],color=blue,lw=4,label='Прежняя область'),plt.Line2D([],[],color=green,lw=4,label='Новая область'),plt.Line2D([],[],color=ink,marker='o',ls='',label='8 случаев Чуркина'),plt.Line2D([],[],color=red,marker='x',ls='',markersize=9,label='Проблемный режим')]
fig.legend(handles=legend,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.02),fontsize=12)
fig.subplots_adjust(left=.015,right=.945,top=.91,bottom=.18,wspace=.10)
fig.savefig('churkin_domain_before_after.png',dpi=170);fig.savefig('churkin_domain_before_after.pdf');plt.close(fig)

def section(k):
 poly=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
 for a,b,c,d in h.equations:
  n=np.array([a,c]);const=b*(k-2)/18+d;new=[]
  if not len(poly):break
  for s,e in zip(poly,np.roll(poly,-1,axis=0)):
   fs=s@n+const;fe=e@n+const
   if fs<=1e-10:new.append(s)
   if (fs<=1e-10)!=(fe<=1e-10):new.append(s+(e-s)*fs/(fs-fe))
  poly=np.array(new)
 return poly*np.array([2,85.344])+np.array([.5,21.336])
fig,axs=plt.subplots(1,2,figsize=(13,5.6),sharex=True,sharey=True)
for ax,k in zip(axs,[20.,bad[1]]):
 ax.fill([.5,2.5,2.5,.5],[21.336,21.336,106.68,106.68],color=blue,alpha=.12)
 poly=section(k);ax.fill(poly[:,0],poly[:,1],color=green,alpha=.3);ax.plot(*np.vstack([poly,poly[:1]]).T,color=green,lw=2)
 pts=physical[np.isclose(physical[:,1],k,atol=1e-10)];ax.scatter(pts[:,0],pts[:,2],color=ink,s=45,zorder=5)
 ax.set_title(f'Сечение при K_out = {k:.2f}'.replace('.',','));ax.set_xlabel('N_SPC');ax.set_xlim(.43,2.57);ax.set_ylim(17,113);ax.set_xticks([.5,1,1.5,2,2.5]);ax.set_yticks([21.336,42.672,64.008,85.344,106.680],['21,3','42,7','64,0','85,3','106,7']);ax.grid(alpha=.18)
 if k==20:
  for j,(nn,_,qq) in enumerate(pts):ax.annotate(f'{qq:.1f}'.replace('.',','),(nn,qq),xytext=(7,-19 if nn in [1.5,2.5] else 9),textcoords='offset points',fontsize=11)
 else:
  ax.scatter(bad[0],bad[2]/1000,marker='x',color=red,s=115,lw=2.5,zorder=7)
  ax.annotate('N ≈ 0,89; Q₁₀ ≈ 106,5 кВт',(bad[0],bad[2]/1000),xytext=(1.2,98),arrowprops=dict(arrowstyle='-',color=red),fontsize=11)
  un=(bad-bounds[:,0])/(bounds[:,1]-bounds[:,0]);lo,hi=0.,1.
  for a,b,c,d in h.equations:
   if c>1e-12:hi=min(hi,-(a*un[0]+b*un[1]+d)/c)
   elif c< -1e-12:lo=max(lo,-(a*un[0]+b*un[1]+d)/c)
  qlo,qhi=np.array([lo,hi])*85.344+21.336
  ax.plot([bad[0],bad[0]],[qlo,qhi],color=green,lw=5,zorder=6)
  ax.annotate(f'В новой области здесь:\n{qlo:.1f}–{qhi:.1f} кВт'.replace('.',','),(bad[0],qhi),xytext=(.52,64),arrowprops=dict(arrowstyle='-',color=green),fontsize=11)
axs[0].set_ylabel('Q₁₀, кВт')
fig.legend(handles=legend,loc='lower center',ncol=2,frameon=False,fontsize=12,bbox_to_anchor=(.5,.0))
fig.subplots_adjust(left=.09,right=.98,top=.88,bottom=.25,wspace=.1)
fig.savefig('churkin_domain_slices.png',dpi=170);fig.savefig('churkin_domain_slices.pdf');plt.close(fig)
print({'volume_fraction':h.volume,'bad_slice_Q10_kW':[qlo,qhi]})
