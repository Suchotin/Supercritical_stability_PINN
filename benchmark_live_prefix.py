import os,json,time,sys
from pathlib import Path
import torch
base=Path('/home/suchotin/pinn/Supercritical_stability_PINN');os.chdir(base)
nb=json.loads((base/'pinn_v13_cold_ramp.ipynb').read_text());ns={'__name__':'benchmark'}
for cell in nb['cells'][:21]:
 if cell['cell_type']=='code':exec(''.join(cell['source']),ns)
from v13_exact_profile_cache import install_exact_profile_cache
ck=torch.load(base/'acceleration_probe/source.pt',map_location=ns['device'],weights_only=True)
if sys.argv[1]=='cached':install_exact_profile_cache(ns['NeuralProfile'])
p=ns['NeuralProfile'](ns['cold_profile'](ns));p.ns=ns
for weights,factor in zip(ck['windows'],ck['factors']):
 net=ns['SeparableMLP'](16,2).to(device=ns['device'],dtype=ns['dtype']);net.load_state_dict(weights);p.append_window(net,factor)
t=sum(ck['factors']);ns['physics'].forcing=ns['forcing']
results=[]
for i in range(2):
 torch.cuda.synchronize();start=time.perf_counter()
 model=ns['WindowPINN'](p,t,8/ns['K_TIME'],16,2,net,ns,'separable')
 stats=ns['train_window'](ns,model,nt=256,adam=0,lbfgs=1500,rounds=2,target=1e-8)
 p.append_window(model.correction,model.dt);net=model.correction;t+=model.dt
 z=torch.linspace(0,1,257,device=ns['device'],dtype=ns['dtype']).reshape(-1,1)
 with torch.no_grad():end=p(z)
 torch.cuda.synchronize();stats['total_seconds']=time.perf_counter()-start;results.append(stats)
 print('BENCH',sys.argv[1],i,stats,flush=True)
 torch.save(end,base/f'acceleration_probe/{sys.argv[1]}_end_{i}.pt')
(base/f'acceleration_probe/{sys.argv[1]}.json').write_text(json.dumps(results,indent=2))
