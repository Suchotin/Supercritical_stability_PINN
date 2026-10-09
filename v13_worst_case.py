"""Train all NN weights against difficult regimes; no state/time integrator."""
import itertools,math,time
import torch


def polish_window(ph, family, net, train_batch, validation_batch, checks, duration, rows, cfg):
    from v13_parametric_verified import WindowBatch, case_loss, parameters, BOUNDS
    started=time.perf_counter()
    old={k:v.detach().clone() for k,v in net.state_dict().items()}
    with torch.no_grad():
        losses=case_loss(validation_batch.parts(ph,net))
        hard=validation_batch.p[losses.topk(min(cfg.worst_case_points,len(losses))).indices].clone()
        initial=max(float(case_loss(b.parts(ph,net)).max()) for b in checks)
    p=torch.cat([train_batch.p,hard])
    batch=WindowBatch(family,p,family.elapsed,duration,validation_batch.s,cfg.hold_time)
    # Smooth approximation to the maximum ORIGINAL case loss. Scaling sets the
    # smooth-max resolution to 0.1 times the unchanged physical acceptance gate.
    loss_fn=lambda:torch.logsumexp(case_loss(batch.parts(ph,net))*(10/cfg.target),dim=0)
    if cfg.compile:loss_fn=torch.compile(loss_fn,fullgraph=True)
    optimizer=torch.optim.LBFGS(net.parameters(),max_iter=100,history_size=100,
        tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad(set_to_none=True);loss=loss_fn();loss.backward();return loss
    best=initial;best_weights=old;steps=0
    for step in range(0,cfg.worst_case_steps,100):
        optimizer.step(closure);steps=step+100
        with torch.no_grad():
            value=max(float(case_loss(b.parts(ph,net)).max()) for b in checks)
            if math.isfinite(value) and value<best:
                best=value;best_weights={k:v.detach().clone() for k,v in net.state_dict().items()}
        if step%500==0:print({'worst_case_steps':steps,'validation_max':value},flush=True)
        if best<=cfg.target*.7:break
    net.load_state_dict(best_weights)
    fresh_max=None;eos_ok=True
    if best<=cfg.target:
        # These points are never added to the optimizer batch. Check the new NN
        # at a denser independent time grid before allowing the rescue to commit.
        fresh=parameters(ph,rows,8192,cfg.seed+900000+len(family.nets),False)
        lattice=torch.cartesian_prod(*[torch.linspace(*lim,17,device=ph.z.device,dtype=ph.z.dtype) for lim in BOUNDS])
        fresh=torch.cat([fresh,lattice]);fresh_max=0.
        with torch.no_grad():
            for pp in fresh.split(64):
                audit=WindowBatch(family,pp,family.elapsed,duration,torch.linspace(0,1,31,device=ph.z.device,dtype=ph.z.dtype),cfg.hold_time)
                parts=audit.parts(ph,net);fresh_max=max(fresh_max,float(case_loss(parts).max()))
                eos_ok=eos_ok and bool(((parts[3]>=ph.c['h_lo']) & (parts[3]<=ph.c['h_hi'])).all())
    used=best<=cfg.target and fresh_max is not None and math.isfinite(fresh_max) and fresh_max<=cfg.target and eos_ok
    if not used:net.load_state_dict(old)
    report=dict(used=used,steps=steps,initial_max=initial,validation_max=best,fresh_max=fresh_max,
                fresh_cases=13105 if fresh_max is not None else 0,added_training_cases=len(hard),inside_EOS=eos_ok,seconds=time.perf_counter()-started)
    print({'worst_case_polish':report},flush=True)
    return report
