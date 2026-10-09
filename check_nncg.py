"""Numerical checks on a known Hessian and rollback; no PINN training."""
import torch
from v13_nncg import NysNewtonCG,NNCGConfig,nystrom,precondition


def main():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(914)
    q=torch.linalg.qr(torch.randn(24,24))[0]
    h=q@torch.diag(torch.logspace(-3,3,24))@q.T
    b=torch.randn(24)
    class Quadratic:
        def value(self,x):return .5*x@h@x-b@x
        def value_grad(self,x):return self.value(x),h@x-b
        def hvp(self,x,v):return h@v
    oracle=Quadratic();x=torch.randn(24);mu=.1
    opt=NysNewtonCG(oracle,x,NNCGConfig(rank=24,damping=mu,cg_rtol=1e-10,cg_max=100))
    new,row=opt.step(x)
    expected=x-torch.linalg.solve(h+mu*torch.eye(24),h@x-b)
    assert row['accepted'] and row['alpha']==1.,row
    torch.testing.assert_close(new,expected,atol=2e-8,rtol=2e-8)
    assert oracle.value(new)<oracle.value(x)
    orthogonality=(opt.u.T@opt.u-torch.eye(24)).abs().max()
    assert orthogonality<1e-12
    # Armijo failure must leave x exactly unchanged and terminate in budget.
    class Reject(Quadratic):
        def value(self,xx):return xx.new_tensor(float('inf'))
        def value_grad(self,xx):return xx.new_ones(()),h@xx-b
    reject=NysNewtonCG(Reject(),x,NNCGConfig(rank=8,line_search_max=3,damping_retries=2))
    unchanged,failed=reject.step(x)
    assert not failed['accepted'] and torch.equal(unchanged,x)
    assert failed['line_search_evaluations']<=6
    # Indefinite sketch is stabilized, and negative curvature cannot pass CG.
    class Indefinite:
        def value(self,x):return .5*(-x[0]**2+2*x[1]**2)
        def value_grad(self,x):return self.value(x),x*x.new_tensor([-1.,2.])
        def hvp(self,x,v):return v*v.new_tensor([-1.,2.])
    ini=torch.tensor([1.,0.]);ind=NysNewtonCG(Indefinite(),ini,NNCGConfig(rank=2,damping=.1,damping_retries=4))
    result,rec=ind.step(ini)
    assert rec['damping']>1 and rec['accepted'] and torch.isfinite(result).all()
    print({'quadratic_relative_step_error':float((new-expected).norm()/expected.norm()),
           'orthogonality_max':float(orthogonality),'rollback':True,'negative_curvature_guard':True})


if __name__=='__main__':main()
