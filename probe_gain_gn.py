import argparse,json,time
from pathlib import Path
import torch
from v13_parametric_verified import *
from v13_neural_gn import gn_polish
parser=argparse.ArgumentParser();parser.add_argument('--source',default='results_expanded_eos_dense');parser.add_argument('--iterations',type=int,default=20);parser.add_argument('--pool',type=int,default=128);parser.add_argument('--compile',action='store_true');parser.add_argument('--cg',type=int,default=50);parser.add_argument('--warm',action='store_true');a=parser.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
ph=Physics('v13_parametric_physics_iapws_cold.npz',device='cuda');rows,_=read_benchmarks();src=Path(a.source)
fam=load_family(ph,src/'family.pt') if (src/'family.pt').exists() else NeuralFamily(ph,width=48,rank=16);ck=torch.load(src/'rejected_window.pt',map_location='cpu',weights_only=True)
if ck['t0']==0: fam=NeuralFamily(ph,**fam.arch)
assert abs(fam.elapsed-ck['t0'])<1e-10, 'Rejected window and prefix must share the same start time'
net=ConditionalNet(**fam.arch).to(ph.z);net.load_state_dict(torch.load(src/'gn_polished.pt',map_location='cpu',weights_only=True) if a.warm else ck['weights'])
b=WindowBatch(fam,parameters(ph,rows,a.pool,1301),ck['t0'],ck['duration'],torch.linspace(0,1,17,device=ph.z.device))
validation=WindowBatch(fam,parameters(ph,rows,256,77199,False),ck['t0'],ck['duration'],torch.linspace(0,1,23,device=ph.z.device))
def audit():
 with torch.no_grad():return {'train':float(case_loss(b.parts(ph,net)).max()),'unseen':float(case_loss(validation.parts(ph,net)).max())}
print('BEFORE',audit(),flush=True);start=time.perf_counter()
h=gn_polish(ph,net,b,iterations=a.iterations,cg_steps=a.cg,compiled=a.compile,weighted=True)
print('AFTER',audit(),'seconds',time.perf_counter()-start,flush=True)
torch.save(net.state_dict(),src/'gn_polished.pt');(src/'gn_polish.json').write_text(json.dumps({'metrics':audit(),'history':h},indent=2))
