"""Representation checks independent of optimization convergence."""
import json
import torch
import v13_parametric_verified as v13
import v13_equilibrium_neural as eq


def check(device='cpu'):
    torch.manual_seed(17)
    ph = v13.Physics(device=device)
    steady = eq.Equilibrium(ph).requires_grad_(False)
    p = ph.z.new_tensor([[.5, 2., 21336.], [1.3, 7., 77777.], [2.5, 20., 106680.]])
    z = ph.z.new_tensor([0., .017, .27, .72, 1.])
    family = eq.Family(ph, steady)
    cold_error = float((steady(z,p,torch.zeros_like(p[:,0]))-ph.initial(z,p)).abs().max())
    results = []
    for index, duration in enumerate([.25, .3]):
        t0 = family.elapsed
        net = v13.ConditionalNet(**family.arch).to(ph.z)
        batch = eq.Batch(family, p, t0, duration, ph.z.new_tensor([.13,.57,.91]))
        y, yt = batch.states(ph, net)
        # Every transient weight participates in the original residual loss.
        loss = v13.case_loss(batch.parts(ph, net)).sum()
        grads = torch.autograd.grad(loss, tuple(net.parameters()))
        assert all(bool(torch.isfinite(g).all()) and bool((g != 0).any()) for g in grads)
        left = family.profile(z,p)
        family.nets.append(net); family.durations.append(duration); family.elapsed += duration
        t = t0+duration*batch.s
        actual, actual_dt = torch.func.jvp(lambda tt:family.states(ph.zg,tt,p), (t,), (torch.ones_like(t),))
        value_error = float((actual-y).detach().abs().max())
        derivative_error = float((actual_dt*ph.c['K_TIME']-yt).detach().abs().max())
        seam_error = float((family.states(z,ph.z.new_tensor([t0]),p)[:,0]-left).detach().abs().max())
        endpoint_error = float((family.states(z,ph.z.new_tensor([family.elapsed]),p)[:,0]-family.profile(z,p)).detach().abs().max())
        # Central finite differences check the complete evaluated function too.
        eps=1e-6
        fd=(family.states(ph.zg,t+eps,p)-family.states(ph.zg,t-eps,p))/(2*eps)*ph.c['K_TIME']
        finite_difference_error=float((fd-yt).detach().abs().max())
        assert max(value_error,derivative_error,seam_error,endpoint_error)<1e-11
        assert finite_difference_error<1e-7
        results.append(dict(window=index,value_error=value_error,derivative_error=derivative_error,
                            seam_error=seam_error,endpoint_error=endpoint_error,finite_difference_error=finite_difference_error))
    assert cold_error<1e-14
    return dict(cold_error=cold_error,windows=results,all_transient_parameter_tensors_have_gradients=True,
                note='Checks representation and chain rule, not physical convergence or DWO.')

if __name__=='__main__':
    print(json.dumps(check(),indent=2))
