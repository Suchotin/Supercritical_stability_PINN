"""Continuous neural time-polynomial correction and diverse constrained training helpers."""
import math
import torch
import v13_parametric_verified as c

class FixedTimeNet(c.ConditionalNet):
    """Trainable spatial/parameter NN, fixed orthonormal Legendre time basis."""
    def __init__(self,width=288,depth=2,rank=4):
        super().__init__(width,depth,rank)
        del self.time
    def basis(self,s):
        x=2*s-1;vs=[torch.ones_like(x)];ds=[torch.zeros_like(x)]
        if self.rank>1:vs.append(x);ds.append(torch.ones_like(x)*2)
        for k in range(2,self.rank):
            vs.append(((2*k-1)*x*vs[-1]-(k-1)*vs[-2])/k)
            ds.append(((2*k-1)*(2*vs[-2]+x*ds[-1])-(k-1)*ds[-2])/k)
        scale=s.new_tensor([math.sqrt(2*k+1) for k in range(self.rank)])
        return torch.stack(vs,-1)*scale,torch.stack(ds,-1)*scale
    def grid(self,z,s,pn,context):
        a=self.features(z,pn,context);b,bd=self.basis(s)
        return (torch.einsum('bzcr,tr->btzc',a,v)/math.sqrt(self.rank) for v in (b,bd))
    def terminal(self,z,pn,context):
        a=self.features(z,pn,context);b=self.basis(z.new_ones(1))[0][0]
        return (a*b).sum(-1)/math.sqrt(self.rank)


def unique_parameters(p):
    # Exact duplicates removed. Near points remain distinct physical regimes.
    return torch.unique(p,dim=0)


def loss_statistics(parts):
    losses=c.case_loss(parts)
    components=torch.stack([2*parts[0].square().mean((1,2)),.5*parts[1].square().mean((1,2)),20*parts[2].square().mean(1)],-1)
    return losses,components


def constrained_objective(losses,dual,penalty,scale=1e-7):
    normalized=losses/scale
    violation=normalized-1.
    # Powell-Hestenes-Rockafellar augmented Lagrangian for inequalities.
    # Every unique regime contributes; no softmax winner-take-all weighting.
    active=(dual+penalty*violation).clamp_min(0)
    return normalized.mean()+((active.square()-dual.square())/(2*penalty)).mean()
