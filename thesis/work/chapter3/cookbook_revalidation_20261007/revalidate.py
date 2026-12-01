"""Read-only revalidation of the eight unified PINN trajectories.

New output is confined to this directory. No import of legacy reporting modules;
the old onset detector, smoothing filter, and cycle tables are not used.
"""
from pathlib import Path
import json, sys, hashlib
import numpy as np
from scipy.signal import find_peaks
ROOT=Path('/Users/suchotin/pinn')
HERE=Path(__file__).resolve().parent
DATA=ROOT/'thesis/work/chapter3/verification/report_fk/data'
PROJ=ROOT/'Supercritical_stability_PINN'
sys.path.insert(0,str(PROJ))
from read_strict_xlsx import read_strict_xlsx
CASES=[('K20_N0p5',20,.5),('K20_N1p0',20,1.),('K20_N1p5',20,1.5),('K20_N2p0',20,2.),
       ('K20_N2p5',20,2.5),('K10_N1p5',10,1.5),('K05_N1p5',5,1.5),('K02_N1p5',2,1.5)]
BETA,CP,HPC=.1285075,76444.66,2152539.
TAG='Radau_rtol1e-10_atol1e-12_ms0.05'
HASHES={}
def record(path):
    path=Path(path); HASHES[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return path
def js(path): return json.load(open(record(path)))
def npz(path): return np.load(record(path),allow_pickle=False)
def unique(t,*ys):
    t=np.asarray(t,float); ids=np.argsort(t,kind='stable');t=t[ids]
    _,ii=np.unique(t,return_index=True);ii=ids[ii]
    return (np.asarray(t)[np.unique(t,return_index=True)[1]],*[np.asarray(y)[ii] for y in ys])
def load():
    result={}
    for c,K,N in CASES:
        sub='results_v2_fresh' if c in ('K20_N2p0','K20_N2p5') else 'results_v2'
        d=DATA/'pinn_ramp'/c/sub;man=js(d/'manifest.json');dg=js(d/'diagnostics.json')
        z=npz(d/'trace.npz');tr=z['trace'];tp,mp,op=unique(tr[:,0]+2,tr[:,1],tr[:,2]);z.close()
        xlsx=PROJ/f'Churkin-Kout{K:02d}-Nspc{N:.1f}-Transient-Water-Vertical.xlsx'
        sha=hashlib.sha256(record(xlsx).read_bytes()).hexdigest()
        assert man['source_signature'][xlsx.name]==sha, (c,'XLSX mismatch')
        frame=read_strict_xlsx(xlsx)
        raw=frame[['Time [s]','Flow-in [kg/s]','Flow-out [kg/s]','Power [W]','NTPC']].to_numpy(float)
        raw=raw[np.isfinite(raw).all(1)];tt,mt,ot,powr,ntpc=unique(*raw.T)
        ht=float(frame['h-in [J/(kgK)]'].iloc[0]);ntest=np.divide(BETA/CP*powr,mt,out=np.zeros_like(mt),where=abs(mt)>1e-15)
        grids={}
        for n in [64,128,256,512]:
            z=npz(DATA/'grid'/f'FK_{c}_n{n}_{TAG}.npz')
            grids[n]=dict(t=z['grid_tau']+2,m=z['grid_mdot_in'],out=z['grid_mdot_out'],meta=json.loads(str(z['meta'])))
            z.close()
        ref=grids[128]
        assert man['physics_id']==ref['meta']['physics_id'],(c,'physics mismatch')
        assert man['active_friction_model']=='filonenko_kirillov74_db_fast'
        assert ref['meta']['plena']=='on'
        for f in ['run_cold.py','full_momentum.py','physical_eos.py']:
            assert ref['meta']['bundle_sha256'][f]==man['source_signature'][f],(c,f)
        eigs={n:js(DATA/'eigs'/f'FK_{c}{"" if n==128 else f"_n{n}"}.json') for n in [64,128,256,512]}
        acc=[x for x in dg if x.get('accepted')]
        assert abs(acc[-1]['t1']+2-tp[-1])<1e-6
        assert acc[0]['t0']==0 and all(abs(a['t1']-b['t0'])<1e-8 for a,b in zip(acc,acc[1:]))
        assert all(np.isfinite(y).all() for y in [tp,mp,op,tt,mt,ot,powr])
        checks=[x.get('fresh_audit') or {} for x in acc]
        cfg=js(PROJ/'filonenko_kirillov_20261004'/c/'case_config.json')
        result[c]=dict(K=K,N=N,sub=sub,manifest=man,diagnostics=dg,config=cfg,
            pinn=dict(t=tp,m=mp,out=op),reference=ref,tempa=dict(t=tt,m=mt,out=ot,power=powr,ntpc=ntpc),
            grids=grids,eigs=eigs,h_in=ht,
            checks=dict(windows=len(acc),attempts=len(dg),last_accepted_t=tp[-1],max_loss=max(x['loss'] for x in acc),
                max_audit=max(x['loss'] for x in checks),all_finite=all(x.get('finite',False) for x in checks),
                all_eos=all(x.get('inside_tabulated_EOS',False) for x in checks),
                all_forward=all(x.get('forward_flow',False) for x in checks),
                all_wall=all(x.get('wall_closure',{}).get('valid',False) for x in checks),
                continuity=max(x.get('continuity_max',0.) for x in acc),
                ntpc_formula_max_abs=float(abs(ntest-ntpc).max()),
                physics_signatures_match=True,source_subdir=sub))
    return result
def compare(A,B,ta,tb,dt=.1):
    ta=max(ta,A['t'][0],B['t'][0]);tb=min(tb,A['t'][-1],B['t'][-1])
    t=np.arange(ta,tb+1e-9,dt);x=np.interp(t,A['t'],A['m']);y=np.interp(t,B['t'],B['m']);delta=x-y
    rel=100*delta/y
    return dict(from_s=ta,to_s=tb,n=len(t),mean_signed_pct=float(rel.mean()),mae_pct=float(abs(rel).mean()),
        max_abs_pct=float(abs(rel).max()),rms_g_s=float(1000*np.sqrt(np.mean(delta**2))),
        nrms_pct=float(100*np.sqrt(np.mean(delta**2))/np.mean(y)))
def richardson(vals):
    x,y,z=map(float,vals);d1=x-y;d2=y-z
    if d1*d2<=0 or abs(d2)<1e-16:return dict(monotone=False,values=vals)
    p=float(np.log2(abs(d1/d2)))
    if p<=0:return dict(monotone=False,values=vals,p=p)
    limit=z+(z-y)/(2**p-1)
    return dict(monotone=True,p=p,limit=limit,error128_pct=100*abs(x-limit)/abs(limit),values=vals)
def peak_refine(t,y,i):
    # Vertex of the parabola through three uniformly spaced samples.
    if i==0 or i==len(t)-1:return t[i],y[i]
    den=y[i-1]-2*y[i]+y[i+1]
    off=0.5*(y[i-1]-y[i+1])/den if den else 0.
    off=float(np.clip(off,-.5,.5))
    return float(t[i]+off*(t[1]-t[0])),float(y[i]-.25*(y[i-1]-y[i+1])*off)
def cycles(A,dt=.05):
    """Trend-independent peak/trough amplitudes; no eigenfrequency fed to detector.

    A peak is measured above a linear interpolation of the two surrounding
    troughs. Half that height is an amplitude estimate, exact for a sinusoid
    with a constant envelope and a constant baseline. A sloping baseline
    also shifts extrema; variable envelopes/trends introduce estimator error.
    Very small extrema are removed using a fixed
    0.001% prominence floor, well below the reported 0.1--1% thresholds.
    """
    t=np.arange(max(20.,A['t'][0]),A['t'][-1]+1e-9,dt);y=np.interp(t,A['t'],A['m'])
    floor=1e-5*np.median(y)
    pp,_=find_peaks(y,prominence=floor,distance=max(1,round(.3/dt)))
    mm,_=find_peaks(-y,prominence=floor,distance=max(1,round(.3/dt)))
    ext=[]
    for idx,kind in sorted([(i,1) for i in pp]+[(i,-1) for i in mm]):
        tx,v=peak_refine(t,y,idx)
        if ext and ext[-1][2]==kind:
            if kind*v>kind*ext[-1][1]: ext[-1]=(tx,v,kind)
        else:ext.append((tx,v,kind))
    rows=[]
    for j in range(1,len(ext)-1):
        a,b,c=ext[j-1:j+2]
        if (a[2],b[2],c[2])!=(-1,1,-1):continue
        baseline=a[1]+(c[1]-a[1])*(b[0]-a[0])/(c[0]-a[0]);amp=(b[1]-baseline)/2;mean=b[1]-amp
        if amp<=0 or mean<=0:continue
        rows.append(dict(t=b[0],left=a[0],right=c[0],peak=b[1],amplitude=amp,mean=mean,relative=amp/mean))
    for a,b in zip(rows,rows[1:]):
        period=b['t']-a['t'];a.update(period=period,sigma_abs=float(np.log(b['amplitude']/a['amplitude'])/period),
            sigma_relative=float(np.log(b['relative']/a['relative'])/period))
    return rows
def detection(rows,threshold):
    for i in range(len(rows)-2):
        seq=rows[i:i+3];P=[seq[1]['t']-seq[0]['t'],seq[2]['t']-seq[1]['t']]
        if min(x['relative'] for x in seq)>=threshold and max(P)/min(P)<=1.25 and .6<min(P) and max(P)<30:
            return dict(t=seq[0]['t'],confirmed_at=seq[-1]['right'],period=float(np.mean(P)),
                amplitudes_pct=[100*x['relative'] for x in seq],cycle_times=[x['t'] for x in seq])
    return None
def main():
    all_data=load();report=dict(protocol=dict(date='2026-10-07',series='filonenko_kirillov_20261004 unified v2',
        axes='TEMPA t = PINN tau + 2 seconds',early_interval=[20,600],transient_interval=[2,20],
        grid_dt=.1,cycle_dt=.05,onset_thresholds=[.001,.003,.01],confirmation_peaks=3,
        minimum_peak_separation_s=.3,prominence_fraction=1e-5,period_regularity_max_ratio=1.25,
        method='Half peak height above line between adjacent troughs; no eigenfrequency in detector'),cases={})
    for c,d in all_data.items():
        P,R,T=d['pinn'],d['reference'],d['tempa'];th=d['eigs'][128].get('threshold')
        q0=float(np.interp(12,T['t'],T['power']));qend=float(T['power'][-1])
        row=dict(K=d['K'],N=d['N'],checks=d['checks'],end={x:float(d[x]['t'][-1]) for x in ['pinn','reference','tempa']},
            target=d['manifest']['target'],pressure_drop_Pa=d['config']['pressure_drop_Pa'],
            reference_status=R['meta']['status'],q12_kW=q0/1000,qend_kW=qend/1000,h_in=d['h_in'],
            early={'pinn_vs_reference':compare(P,R,20,600),'reference_vs_tempa':compare(R,T,20,600),
                   'pinn_vs_tempa':compare(P,T,20,600)},startup=compare(P,R,2,20),
            common=compare(P,R,2,min(P['t'][-1],R['t'][-1],T['t'][-1])),threshold=th,
            events={},cycles={},sampling={},
            space_flow=richardson([float(np.mean(np.interp(np.arange(20,600.0001,.1),d['grids'][n]['t'],d['grids'][n]['m']))) for n in [128,256,512]]))
        if all(d['eigs'][n].get('threshold') for n in [128,256,512]):
            row['space_ntpc_threshold']=richardson([d['eigs'][n]['threshold']['ntpc'] for n in [128,256,512]])
        else:row['space_ntpc_threshold']=None
        for name,A in [('pinn',P),('reference',R),('tempa',T)]:
            cyc=cycles(A);row['cycles'][name]=cyc
            events={str(f):detection(cyc,f) for f in [.001,.003,.01]}
            for f,e in events.items():
                if e:
                    e['ntpc_transient']=float(BETA/CP*np.interp(e['t'],T['t'],T['power'])/np.interp(e['t'],A['t'],A['m']))
                    e['after_power_table']=e['t']>T['t'][-1]
                    e['confirmation_crosses_power_end']=e['t']<T['t'][-1]<e['confirmed_at']
            row['events'][name]=events
            later=np.diff(A['t'][A['t']>20]);row['sampling'][name]=np.quantile(later,[0,.5,1]).tolist()
            # Sampling sensitivity of the same explicit detection procedure.
            row.setdefault('detection_sensitivity',{})[name]={str(dt):detection(cycles(A,dt),.01) for dt in [.1,.025]}
        report['cases'][c]=row
        print(c,'ends',row['end'],'early PINN/ref MAE%',row['early']['pinn_vs_reference']['mae_pct'],
              '1% peaks',{k:None if not v['0.01'] else round(v['0.01']['t'],2) for k,v in row['events'].items()},flush=True)
    fixed={}
    z=npz(DATA/'fixed/FK_K20_N1p5_960_n128.npz');us=z['u_s'];w=z['yl_re']+1j*z['yl_im'];z.close()
    store={}
    for name in ['p0','p5e-5','p5e-5_w0.5','p5e-5_w0.25','p5e-5_zero','p0.005']:
        z=npz(DATA/'pinn_fixed_960'/name/'state_trace.npz');t,ix=np.unique(z['t'],return_index=True)
        modal=(np.c_[z['h'][ix],z['G'][ix].mean(1)]-us)@w.conj();z.close();store[name]=(t,modal)
        k=(t>=2)&(t<=12);fixed[name]=dict(growth_2_12=float(np.polyfit(t[k],np.log(np.maximum(abs(modal[k]),1e-30)),1)[0]),
            t_end=float(t[-1]),max_amplitude=float(abs(modal).max()))
    t,a=store['p5e-5'];t0,a0=store['p0'];corrected=a-(np.interp(t,t0,a0.real)+1j*np.interp(t,t0,a0.imag));k=(t>=2)&(t<=12)
    fixed['paired_growth_2_12']=float(np.polyfit(t[k],np.log(abs(corrected[k])),1)[0])
    fresh0=np.load(HERE/'fresh_checks/fixed_amp5e-05_step0.05.npz');fresh1=np.load(HERE/'fresh_checks/fixed_amp5e-05_step0.025.npz')
    fixed['fresh_time_step_change_relative']=float(np.linalg.norm(fresh0['a']-fresh1['a'])/np.linalg.norm(fresh1['a']))
    fresh0.close();fresh1.close();report['fixed_power']=fixed
    report['provenance']=HASHES
    def convert(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    (HERE/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False,default=convert))
    print('Saved',HERE/'results.json')
if __name__=='__main__':main()
