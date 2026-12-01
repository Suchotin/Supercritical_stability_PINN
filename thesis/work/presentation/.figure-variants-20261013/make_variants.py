"""Варианты подписей научного рисунка по исходным массивам расчётов. Кривые и диапазоны осей сохранены."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
BASE=Path('/Users/suchotin/pinn/thesis/work/presentation')
sys.path.insert(0,str(BASE/'significance'))
import make_pinn_result_figure as orig
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
OUT=BASE/'output'/'figure_variants_2026-10-13'

plt.rcParams.update({'font.family':'Arial','mathtext.fontset':'custom','mathtext.rm':'Arial',
                    'mathtext.it':'Arial:italic','axes.unicode_minus':True})
variants=[
 ('variant_1_compact', r'$d\dot Q/dt>0$',
  r'$\dot Q=\dot Q_{\mathrm{s}},\ t\geq t_{\mathrm{p}}$', ['Числ.','PINN'], 'outside'),
 ('variant_2_symbolic', r'$\dot Q\uparrow$',
  r'$\dot Q=\dot Q_{\mathrm{s}},\ t\geq t_{\mathrm{p}}$',
  [r'$G_{\mathrm{in}}^{\mathrm{числ}}$',r'$G_{\mathrm{in}}^{\mathrm{PINN}}$'], 'outside'),
 ('variant_3_inside', r'$d\dot Q/dt>0$',
  r'$\dot Q=\dot Q_{\mathrm{s}},\ t\geq t_{\mathrm{p}}$',
  [r'$G_{\mathrm{in}}^{\mathrm{числ}}$',r'$G_{\mathrm{in}}^{\mathrm{PINN}}$'], 'inside'),
]
# Read only the exact arrays used by the original scientific figure.
tna,gna=orig.rb.integ('K20_N1p5',128)
tpa,gpa=orig.rb.pinn('K20_N1p5')
on=orig.rb.TAB['pinn_ramp']['rows']['K20_N1p5']['on_t']
g_on=np.interp(on,tpa,gpa)
tnb,ynb,tpb,ypb,m=orig.rb._fixed('K20_N0p5','2410')
gs=m['steady_mdot']
kn,kp=tnb<=12+1e-9,tpb<=12+1e-9
lo,hi=0.005*np.floor(gs*0.85/0.005),0.005*np.ceil(gs*1.15/0.005)
for filename,heat_a,heat_b,labels,legend_location in variants:
 fig,(a,b)=plt.subplots(2,1,figsize=orig.SIZE,constrained_layout=True)
 a.plot(tna,gna,**orig.NUM)
 a.plot(tpa,gpa,**orig.PINN)
 b.plot(tnb[kn],gs*(1+ynb[kn]),**orig.NUM)
 b.plot(tpb[kp],gs*(1+ypb[kp]),**orig.PINN)
 ylab=r'$G_{\mathrm{in}}$, кг/с'
 orig.style(a,np.arange(0,1201,200),np.arange(0,0.1001,0.02),0,2,r'$t$, с',ylab)
 orig.style(b,np.arange(0,12.01,2),np.arange(lo,hi+1e-9,0.005),0,3,r'$t$, с',ylab)
 # Two lines keep the symbolic regime and numerical parameters legible at slide size.
 a.set_title('а) '+heat_a+r', $K_{\mathrm{out}}=20$, $N_{\mathrm{SPC}}=1{,}5$',
             loc='left',fontsize=11.5,color=orig.INK,pad=7)
 b.set_title('б) '+heat_b+'\n'+r'$K_{\mathrm{out}}=20$, $N_{\mathrm{SPC}}=0{,}5$',
             loc='left',fontsize=11.5,color=orig.INK,pad=5)
 a.annotate(r'$t_{\mathrm{on}}$',xy=(on-8,g_on+0.004),xytext=(805,0.085),
            fontsize=12,color=orig.INK,ha='center',va='top',
            arrowprops=dict(arrowstyle='-|>',color=orig.GRAY,lw=1,shrinkA=2,shrinkB=2))
 handles=[Line2D([],[],**orig.NUM),Line2D([],[],**orig.PINN)]
 if legend_location=='inside':
  b.legend(handles,labels,loc='lower left',ncol=2,fontsize=11.5,frameon=False,
           handlelength=2.5,columnspacing=1.1,borderaxespad=0.5)
 else:
  fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=12,
             frameon=False,handlelength=3.0,columnspacing=1.6)
 for ext in ['png','svg','pdf']:
  fig.savefig(OUT/f'{filename}.{ext}',dpi=300,facecolor='white')
 plt.close(fig)
 print(filename)
# Numerical values and curve arrays are unchanged in every variant.
print('arrays preserved',len(tna),len(tpa),int(kn.sum()),int(kp.sum()),'onset',on)
