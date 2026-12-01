"""Новая валидация сохранённых восьми траекторий; только чтение исходных данных.

Запуск: /Users/suchotin/pinn/.venv/bin/python validate_series.py
Нормировка фиксирована для режима; никакой фильтрации или требования числа циклов.
Формулы интегрирования точны для кусочно-линейного представления сохранённых данных.
"""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'cookbook_revalidation_20261007'
sys.path.insert(0,str(OLD))
from revalidate import load,CASES,HASHES,CP,BETA,DATA
H_SCALE=CP/BETA

def moments(t,e):
    """Exact mean, mean square and L1 for piecewise-linear scalar/vector e."""
    t=np.asarray(t);e=np.asarray(e);h=np.diff(t)
    if e.ndim>1:h=h[:,None]
    u,v=e[:-1],e[1:];T=t[-1]-t[0]
    avg=np.sum(h*(u+v)/2,axis=0)/T
    sq=np.sum(h*(u*u+u*v+v*v)/3,axis=0)/T
    same=u*v>=0
    ab=np.where(same,(abs(u)+abs(v))/2,
                np.divide(u*u+v*v,2*(abs(u)+abs(v)),out=np.zeros_like(u),where=(abs(u)+abs(v))>0))
    l1=np.sum(h*ab,axis=0)/T
    return avg,sq,l1

def knots(A,B,a,b):
    assert a>=max(A['t'][0],B['t'][0])-1e-8 and b<=min(A['t'][-1],B['t'][-1])+1e-8
    return np.unique(np.r_[a,A['t'][(A['t']>a)&(A['t']<b)],B['t'][(B['t']>a)&(B['t']<b)],b])

def metrics(A,B,a,b,scale,field='m',pchip=False):
    t=knots(A,B,a,b)
    if pchip:
        # Refined comparison grid for sensitivity; PCHIP is not claimed as truth.
        t=np.unique(np.r_[t,(t[:-1]+t[1:])/2])
        x=PchipInterpolator(A['t'],A[field])(t);y=PchipInterpolator(B['t'],B[field])(t)
    else:x=np.interp(t,A['t'],A[field]);y=np.interp(t,B['t'],B[field])
    e=x-y;mean,sq,mae=moments(t,e);rms=np.sqrt(sq);center=np.sqrt(max(0,sq-mean**2));k=abs(e).argmax()
    return dict(a=float(a),b=float(b),seconds=float(b-a),scale_kg_s=float(scale),
        bias_kg_s=float(mean),rms_kg_s=float(rms),centered_rms_kg_s=float(center),mae_kg_s=float(mae),
        max_abs_kg_s=float(abs(e[k])),t_max_abs=float(t[k]),rms_percent=float(100*rms/scale),
        bias_percent=float(100*mean/scale),centered_rms_percent=float(100*center/scale),
        max_percent=float(100*abs(e[k])/scale),identity_roundoff=float(sq-mean**2-center**2))

def events(A,a,b,prominence=1e-5,mode='linear'):
    t=A['t'];m=A['m'];ix=(t>=a)&(t<=b);t=t[ix];m=m[ix]
    rows=[]
    for s,kind in [(1,'maximum'),(-1,'minimum')]:
        ids,_=find_peaks(s*m,prominence=prominence)
        for j in ids:
            tx,v=t[j],m[j]
            # Native samples are primary; pchip and parabola only sensitivity.
            if mode=='pchip':
                p=PchipInterpolator(t[j-1:j+2],m[j-1:j+2]);r=minimize_scalar(lambda q:-s*float(p(q)),bounds=(t[j-1],t[j+1]),method='bounded')
                tx,v=r.x,float(p(r.x))
            elif mode=='parabola':
                u=t[j-1:j+2]-t[j];coef=np.polyfit(u,m[j-1:j+2],2)
                off=-coef[1]/(2*coef[0])
                if u[0]<=off<=u[-1] and s*coef[0]<0:tx=t[j]+off;v=np.polyval(coef,off)
            rows.append(dict(kind=kind,t=float(tx),flow_kg_s=float(v),native_dt_left=float(t[j]-t[j-1]),native_dt_right=float(t[j+1]-t[j])))
    return sorted(rows,key=lambda x:x['t'])

def field_metrics(c,d):
    p=DATA/'ramp_modal_all'/f'{c}.npz'
    if not p.exists():return {'available':False,'reason':'В локальном архиве отсутствует PINN state export; это не положительный результат проверки.'}
    HASHES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    z=np.load(p);t=z['tau']+2;valid=np.isfinite(z['U_P']).all(1)&np.isfinite(z['U_int']).all(1)&np.isfinite(z['R']).all(1)
    tt=t[valid];E=z['U_P'][valid]-z['U_int'][valid];R=z['R'][valid]/float(z['K_TIME']);K=float(z['K_FLOW'])
    eend=tt[-1];rows=[]
    for name,start in [('all_available',tt[0]),('last_60',max(tt[0],eend-60)),('last_30',max(tt[0],eend-30))]:
        k=tt>=start-1e-8;tx=tt[k];er=E[k];rr=R[k];_,esq,_=moments(tx,er);_,rsq,_=moments(tx,rr)
        rows.append(dict(interval=name,a=float(tx[0]),b=float(tx[-1]),n=len(tx),
            h_rms_kJ_kg=float(np.sqrt(esq[:-1].mean())*H_SCALE/1000),
            h_max_kJ_kg=float(abs(er[:,:-1]).max()*H_SCALE/1000),
            channel_mean_flow_rms_kg_s=float(np.sqrt(esq[-1])*K),
            h_defect_rms_kJ_kg_s=float(np.sqrt(rsq[:-1].mean())*H_SCALE/1000),
            h_defect_max_kJ_kg_s=float(abs(rr[:,:-1]).max()*H_SCALE/1000),
            mean_flow_defect_rms_kg_s2=float(np.sqrt(rsq[-1])*K)))
    return dict(available=True,rows=rows,units='h* to J/kg: cp_pc/beta_pc; last state mean G* to mean massflow: K_FLOW; R divided by K_TIME',source=str(p))

def savecsv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    D=load();report={'protocol':dict(series='fixed unified v2',time='TEMPA t = cold-start tau + 2 s',
        scale='mean reference inlet flow on 20–600 s, fixed for all intervals/pairs within each case',
        norm='exact piecewise-linear time integration on union of native sample knots',
        decomposition='RMS^2 = bias^2 + centered_RMS^2; centered part includes trend and oscillations',
        intervals='startup[2,20], early[20,600], entire common, final120/60/30 seconds of three-source common interval',
        events='native extrema with prominence >=1e-5 kg/s; only individual events, no onset/stability inference',
        restriction='all comparisons use only stored overlap, no extrapolation or fitted phase shift'), 'cases':{}}
    rows=[];sens=[];fieldrows=[];outrows=[]
    for c,_,_ in CASES:
        d=D[c];P,R,T=[d[x] for x in ['pinn','reference','tempa']]
        common=min(x['t'][-1] for x in [P,R,T]);tr=np.unique(np.r_[20,R['t'][(R['t']>20)&(R['t']<600)],600]);scale=float(moments(tr,np.interp(tr,R['t'],R['m']))[0])
        intervals=[('startup',2.,20.),('early',20.,600.),('common',2.,common)]+[(f'last_{L}',common-L,common) for L in [120,60,30]]
        case={'common_end':float(common),'scale_kg_s':scale,'ends':{k:float(d[k]['t'][-1]) for k in ['pinn','reference','tempa']},'comparisons':[]}
        for pair,A,B in [('pinn_reference',P,R),('reference_tempa',R,T),('pinn_tempa',P,T)]:
            for w,a,b in intervals:
                r=dict(case=c,pair=pair,interval=w,**metrics(A,B,a,b,scale));case['comparisons'].append(r);rows.append(r)
                if w=='last_60':
                    q=metrics(A,B,a,b,scale,pchip=True);sen=dict(case=c,pair=pair,linear_rms=r['rms_kg_s'],pchip_rms=q['rms_kg_s'],relative_rms_change=float(abs(q['rms_kg_s']-r['rms_kg_s'])/max(r['rms_kg_s'],1e-20)),linear_max=r['max_abs_kg_s'],pchip_max=q['max_abs_kg_s']);sens.append(sen)
        for pair,A,B in [('pinn_reference',P,R),('reference_tempa',R,T),('pinn_tempa',P,T)]:
            for w,a,b in intervals:
                outrows.append(dict(case=c,pair=pair,interval=w,**metrics(A,B,a,b,scale,field='out')))
        case['fields']=field_metrics(c,d)
        if case['fields']['available']:fieldrows.extend(dict(case=c,**x) for x in case['fields']['rows'])
        report['cases'][c]=case
        print(c,'last60',next(r for r in case['comparisons'] if r['pair']=='pinn_reference' and r['interval']=='last_60')['rms_percent'],flush=True)
    c='K20_N2p5';d=D[c];detail={'events':{},'events_sensitivity':{},'grids':{},'common_checkpoints':[]}
    erows=[]
    for name,A in [('PINN',d['pinn']),('TEMPA',d['tempa'])]+[(f'grid{n}',a) for n,a in d['grids'].items()]:
        ev=events(A,1400,A['t'][-1]);detail['events'][name]=ev;erows.extend(dict(source=name,**x) for x in ev)
        detail['events_sensitivity'][name]={mode:events(A,1400,A['t'][-1],mode=mode) for mode in ['pchip','parabola']}
        if name.startswith('grid'):
            detail['grids'][name]={'status':A['meta']['status'],'event_stop_t':A['meta']['t_stop_tempa_axis'],'last_trace_t':float(A['t'][-1]),'last_trace_flow_kg_s':float(A['m'][-1])}
    # Equal physical checkpoints, including close-to-reversal segment.
    for t in [1400,1420,1428.46,1433.12,1439.23,1443.95,1448,1449,1449.4,1449.8]:
        vals={name:float(np.interp(t,d[k]['t'],d[k]['m'])) for name,k in [('pinn','pinn'),('reference','reference'),('tempa','tempa')]}
        vals.update(t=t,pinn_minus_reference=vals['pinn']-vals['reference'],reference_minus_tempa=vals['reference']-vals['tempa']);detail['common_checkpoints'].append(vals)
    # Richardson for early event values only; no reverse-time extrapolation because n512 has different stop criterion.
    conv=[]
    for kind in ['maximum','minimum']:
        for k in [0,1]:
            series=[([e for e in detail['events'][f'grid{n}'] if e['kind']==kind][k]) for n in [128,256,512]]
            for field in ['t','flow_kg_s']:
                vals=np.array([e[field] for e in series]);a,b=np.diff(vals)
                item=dict(kind=kind,number=k+1,quantity=field,n128=vals[0],n256=vals[1],n512=vals[2],monotone=bool(a*b>0))
                if a*b>0:
                    p=np.log2(abs(a/b));item['observed_order']=float(p)
                    if p>0:item['richardson_limit']=float(vals[-1]+(vals[-1]-vals[-2])/(2**p-1))
                conv.append(item)
    detail['event_grid_convergence']=conv
    # Mathematically correct half-height only for a peak between minima; final peak has no following min => report unsupported amplitude.
    envelopes=[]
    for source,ev in detail['events'].items():
        for i,e in enumerate(ev):
            if e['kind']!='maximum':continue
            x=dict(source=source,peak_t=e['t'],peak_flow_kg_s=e['flow_kg_s'],halfheight_kg_s=None)
            if 0<i<len(ev)-1 and ev[i-1]['kind']==ev[i+1]['kind']=='minimum':
                l,r=ev[i-1],ev[i+1];base=l['flow_kg_s']+(r['flow_kg_s']-l['flow_kg_s'])*(e['t']-l['t'])/(r['t']-l['t']);x.update(left_min_t=l['t'],right_min_t=r['t'],halfheight_kg_s=(e['flow_kg_s']-base)/2)
            envelopes.append(x)
    detail['single_peak_halfheights']=envelopes
    for h in [120,60,30,10,5,2]:
        b=report['cases'][c]['common_end'];detail.setdefault('terminal_error',[]).append(dict(requested_seconds=h,**metrics(d['pinn'],d['reference'],b-h,b,report['cases'][c]['scale_kg_s'])))
    report['outlet_errors']=outrows;report['N2p5']=detail;report['interpolation_sensitivity']=sens;report['provenance']=HASHES
    # Analytic tests for the integration and bias/variance identity.
    test=[]
    for e in [np.array([2.,2.]),np.array([-1.,1.]),np.array([0.,1.])]:
        avg,sq,l1=moments(np.array([0.,1.]),e);test.append(dict(values=e.tolist(),mean=float(avg),mean_square=float(sq),mean_abs=float(l1)))
    assert np.allclose([test[0]['mean_square'],test[1]['mean_square'],test[2]['mean_square']],[4,1/3,1/3])
    assert np.allclose([test[0]['mean_abs'],test[1]['mean_abs'],test[2]['mean_abs']],[2,.5,.5])
    assert max(abs(r['identity_roundoff']) for r in rows)<1e-14
    report['analytic_self_checks']=test
    (HERE/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    savecsv(HERE/'all_case_errors.csv',rows);savecsv(HERE/'all_case_outlet_errors.csv',outrows);savecsv(HERE/'interpolation_sensitivity.csv',sens);savecsv(HERE/'field_errors.csv',fieldrows)
    savecsv(HERE/'N2p5_events.csv',erows);savecsv(HERE/'N2p5_event_grid_convergence.csv',conv);savecsv(HERE/'N2p5_common_checkpoints.csv',detail['common_checkpoints'])
    savecsv(HERE/'N2p5_halfheights.csv',envelopes)
    print('Saved',HERE/'metrics.json',flush=True)
if __name__=='__main__':main()
