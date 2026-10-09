"""GPU parity check of the production helper, using an isolated accepted prefix."""
import copy
import json
from pathlib import Path
import sys
import torch
import v13_parametric_verified as core
import v13_resume_family as mixed
from v13_churkin_domain import Domain, Physics
from run_resumed_robust import batch
from v13_multi_gpu import ParallelLoss

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
source, output = map(Path, sys.argv[1:3])
ph = Physics(device='cuda:0', domain=Domain())
family, ck = mixed.load_family(ph, source / 'family.pt')
master = copy.deepcopy(family.nets[-1]).requires_grad_(True)
pool = torch.load(source / 'counterexamples.pt', map_location=ph.z.device, weights_only=True)
pool = pool[ph.domain.contains(pool)][:1536]
p = torch.cat([ph.domain.sample(ph, 684, ck['config']['seed'], 5), pool, pool[:128]])
s = torch.linspace(0, 1, 33, device=ph.z.device)
records = []
for count, sharp in [(len(p), 100.), (len(p), 1000.), (len(p)-1, 1000.)]:
    data = batch(family, p[:count], family.elapsed, .025, s)
    sharpness = ph.z.new_tensor(sharp)
    fn = torch.compile(lambda: torch.logsumexp(core.case_loss(data.parts(ph, master)) * (sharpness / 1e-7), 0) / sharpness, fullgraph=True)
    master.zero_grad(set_to_none=True)
    reference = fn(); reference.backward()
    ref_loss = float(reference.detach())
    ref_grad = torch.cat([v.grad.reshape(-1) for v in master.parameters()]).clone()
    parallel = ParallelLoss(ph, master, data, sharpness, 1e-7, count=2)
    value = parallel()
    gradient = torch.cat([v.grad.reshape(-1) for v in master.parameters()])
    result = dict(cases=count, sharpness=sharp, loss_absolute_difference=abs(float(value.detach())-ref_loss),
                  gradient_relative_l2=float((gradient-ref_grad).norm()/ref_grad.norm()),
                  partitions=[len(x.p) for x in parallel.batches])
    assert result['gradient_relative_l2'] < 1e-9, result
    assert result['loss_absolute_difference'] < 1e-10, result
    records.append(result); print(json.dumps(result), flush=True)
    del parallel, value, gradient, fn, reference
    torch._dynamo.reset()
output.write_text(json.dumps(dict(passed=True, source=str(source), records=records), indent=2))
