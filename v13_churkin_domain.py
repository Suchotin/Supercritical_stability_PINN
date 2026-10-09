"""Approved continuous convex hull; original normalization and physics unchanged."""
import hashlib,json
from pathlib import Path
import torch
import v13_parametric_verified as c

class Domain:
 def __init__(self,path='churkin_domain_proposal.json'):
  path=Path(path)
  if not path.is_absolute() and not path.exists():path=Path(__file__).parent/path
  raw=json.loads(path.read_text())
  self.spec={k:raw[k] for k in ('benchmarks','bounds','normalized_halfspaces','triangles')}
  self.digest=hashlib.sha256(json.dumps(self.spec,sort_keys=True).encode()).hexdigest()
 def contains(self,p):
  b=p.new_tensor(self.spec['bounds']);eq=p.new_tensor(self.spec['normalized_halfspaces'])
  u=(p-b[:,0])/(b[:,1]-b[:,0])
  return torch.isfinite(p).all(-1)&((u@eq[:,:3].T+eq[:,3])<=1e-10).all(-1)
 def sample(self,ph,count,seed,level):
  vertices=torch.tensor(self.spec['benchmarks'],dtype=torch.float64)
  anchors=[vertices]
  for tri in self.spec['triangles']:
   w=torch.tensor([(i/level,j/level,(level-i-j)/level) for i in range(level+1) for j in range(level+1-i)],dtype=torch.float64)
   anchors.append(w@vertices[tri])
  boundary=torch.unique(torch.cat(anchors),dim=0)
  if len(boundary)>count:raise ValueError('Boundary budget exceeds total')
  engine=torch.quasirandom.SobolEngine(3,scramble=True,seed=seed)
  bounds=torch.tensor(self.spec['bounds'],dtype=torch.float64);samples=[boundary];remaining=count-len(boundary)
  while remaining:
   u=engine.draw(max(1024,remaining*16)).double();p=bounds[:,0]+u*(bounds[:,1]-bounds[:,0]);p=p[self.contains(p)][:remaining]
   samples.append(p);remaining-=len(p)
  p=torch.cat(samples).to(ph.z)
  # Remove roundoff outside the original box at face anchors.
  p=p.maximum(ph.bounds[:,0]).minimum(ph.bounds[:,1])
  assert bool(self.contains(p).all())
  return p

class Physics(c.Physics):
 def __init__(self,*args,domain=None,**kwargs):
  super().__init__(*args,**kwargs);self.domain=domain or Domain()
 def validate_parameters(self,p):
  super().validate_parameters(p)
  if not bool(self.domain.contains(p).all()):raise ValueError('Parameters outside the approved Churkin convex hull')
