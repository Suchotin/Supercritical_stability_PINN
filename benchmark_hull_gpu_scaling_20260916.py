"""Bounded, isolated FP64 timing probe; never writes to production run directories."""
import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import torch
import v13_parametric_verified as core
import v13_resume_family as mixed
from v13_churkin_domain import Domain, Physics
from run_resumed_robust import batch, base_bulk


def emit(value):
    print(json.dumps(value), flush=True)


def synchronize(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def timed(fn, devices, count=5):
    samples = []
    for _ in range(count):
        synchronize(devices)
        start = time.perf_counter()
        fn()
        synchronize(devices)
        samples.append(time.perf_counter() - start)
    return dict(median_seconds=statistics.median(samples), samples_seconds=samples)


def clone_batch(source, indices, device):
    target = object.__new__(core.WindowBatch)
    varying = {'p', 'pn', 'base', 'context', 'dp', 'rho_in', 'q'}
    for key, value in vars(source).items():
        if key in varying:
            value = value[indices]
        setattr(target, key, value.detach().to(device) if torch.is_tensor(value) else value)
    return target


def make_fn(ph, net, data, sharpness, loss_scale):
    def local_logsumexp():
        return torch.logsumexp(core.case_loss(data.parts(ph, net)) * (sharpness / loss_scale), 0)
    return torch.compile(local_logsumexp, fullgraph=True)


def flat_grad(net):
    return torch.cat([p.grad.reshape(-1) for p in net.parameters()])


def copy_vector(vector, parameters, gradients=False):
    offset = 0
    for parameter in parameters:
        destination = parameter.grad if gradients else parameter
        destination.copy_(vector[offset:offset + parameter.numel()].view_as(parameter))
        offset += parameter.numel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--reuse-audit')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    out = Path(args.output).resolve()
    out.mkdir(exist_ok=False)
    source = Path(args.source).resolve()
    assert out != source and source not in out.parents
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1301)
    assert torch.cuda.device_count() == 4, 'Expose four cards, free GPU first'
    for i in range(4):
        torch.cuda.set_per_process_memory_fraction(.4, i)

    # Atomically published manifest plus immutable accepted window files.
    snapshot = out / 'snapshot'
    snapshot.mkdir()
    raw = (source / 'family.pt').read_bytes()
    checkpoint = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    (snapshot / 'family.pt').write_bytes(raw)
    for name in checkpoint['network_files']:
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        (snapshot / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, snapshot / relative)
    pool_raw = (source / 'counterexamples.pt').read_bytes()
    (snapshot / 'counterexamples.pt').write_bytes(pool_raw)
    pool_cpu = torch.load(io.BytesIO(pool_raw), map_location='cpu', weights_only=True)

    domain = Domain()
    ph = Physics(device='cuda:0', domain=domain)
    family, ck = mixed.load_family(ph, snapshot / 'family.pt')
    net = copy.deepcopy(family.nets[-1]).requires_grad_(True)
    initialization = 'last accepted correction'
    try:
        candidate_path = source / 'rejected_window.pt'
        if not candidate_path.exists():
            candidate_path = source / 'candidate.pt'
        candidate_raw = candidate_path.read_bytes()
        candidate = torch.load(io.BytesIO(candidate_raw), map_location='cpu', weights_only=True)
        if abs(candidate['t0'] - family.elapsed) < 1e-9:
            net.load_state_dict(candidate['weights'])
            (snapshot / 'candidate.pt').write_bytes(candidate_raw)
            initialization = 'unaccepted candidate at the same t0; benchmark only'
    except (OSError, RuntimeError, EOFError, KeyError) as exc:
        emit(dict(candidate_fallback=str(exc)))
    weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    cfg = core.TrainConfig(**ck['config'])
    t0, dt = family.elapsed, .025
    s = torch.linspace(0, 1, 33, device=ph.z.device)
    sv = torch.cat([ph.z.new_zeros(1), (torch.arange(29, device=ph.z.device) + .371) / 29, ph.z.new_ones(1)])
    vp = domain.sample(ph, 5427, cfg.seed + 1, 10)
    pool = pool_cpu.to(ph.z)
    pool = pool[domain.contains(pool)]
    with torch.no_grad():
        vl = torch.cat([core.case_loss(batch(family, p, t0, dt, sv).parts(ph, net)) for p in vp.split(512)])
        hard = vp[vl.topk(128).indices]
        if len(pool) > 1536:
            pl = torch.cat([core.case_loss(batch(family, p, t0, dt, sv).parts(ph, net)) for p in pool.split(512)])
            pool = pool[pl.topk(1536).indices]
        trainp = torch.cat([domain.sample(ph, 684, cfg.seed, 5), hard, pool])
        data = batch(family, trainp, t0, dt, s)
    arch = dict(family.network_arches[-1])
    report = dict(source=str(source), source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  elapsed=t0, window=dt, architecture=arch, initialization=initialization,
                  train_cases=len(trainp), time_points=len(s), space_points=len(ph.zg),
                  parameters=sum(p.numel() for p in net.parameters()), dtype='float64',
                  acceptance_target=cfg.target, optimizer_loss_scale=ck.get('optimizer_loss_scale', cfg.target),
                  visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), torch_version=torch.__version__,
                  training={}, audit={}, source_modified_by_probe=False,
                  limitations='Fixed batch and initial weights; short optimizer probe, not time to pass a window. GPUs 0/1 also run production jobs.')
    report['hardware_before'] = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv'], capture_output=True, text=True).stdout
    def save():
        (out / 'report.json').write_text(json.dumps(report, indent=2))
    save()
    emit(dict(stage='prepared', elapsed=t0, cases=len(trainp), architecture=arch))

    # More memory through larger audit batches, with exactly the same points.
    auditp = domain.sample(ph, 13105, 9071626, 18)
    reference = None
    values = None
    chunks = (1024, 4096, 13105)
    if args.reuse_audit:
        prior = json.loads(Path(args.reuse_audit).read_text())
        assert prior['source_manifest_sha256'] == report['source_manifest_sha256']
        report['audit'] = prior['audit']
        report['audit_reused_from'] = args.reuse_audit
        chunks = ()
        save()
    for chunk in chunks:
        @torch.no_grad()
        def audit():
            return torch.cat([core.case_loss(batch(family, pp, t0, dt, s).parts(ph, net)) for pp in auditp.split(chunk)])
        torch.cuda.reset_peak_memory_stats(0)
        values = audit()
        if reference is None:
            reference = values.clone()
        metric = timed(audit, [0], count=2)
        metric.update(peak_allocated_GiB=torch.cuda.max_memory_allocated(0) / 2**30,
                      max_loss=float(values.max()), max_abs_loss_difference=float((values - reference).abs().max()))
        report['audit'][str(chunk)] = metric
        emit(dict(stage='audit', chunk=chunk, **metric))
        save()
    del family, pool, vp, auditp, reference, values, net
    torch.cuda.empty_cache()

    reference_grad = None
    reference_loss = None
    for world in (1, 2, 4):
        devices = list(range(world))
        phs = [ph] + [Physics(device=f'cuda:{d}', domain=domain) for d in devices[1:]]
        nets, batches, funcs = [], [], []
        for device, indices in zip(devices, torch.tensor_split(torch.arange(len(trainp)), world)):
            replica = core.ConditionalNet(**arch).to(phs[device].z)
            replica.load_state_dict(weights)
            replica.requires_grad_(True)
            local = clone_batch(data, indices.to(data.p.device), phs[device].z.device)
            nets.append(replica)
            batches.append(local)
            funcs.append(make_fn(phs[device], replica, local, 1000., report['optimizer_loss_scale']))
        master = nets[0]
        master_parameters = list(master.parameters())
        calls = 0
        def closure():
            nonlocal calls
            calls += 1
            for replica in nets:
                replica.zero_grad(set_to_none=True)
            if world > 1:
                with torch.no_grad():
                    vector = torch.cat([p.reshape(-1) for p in master_parameters])
                    for device, replica in zip(devices[1:], nets[1:]):
                        copy_vector(vector.to(f'cuda:{device}'), replica.parameters())
            # Enqueue all local work before collecting outputs on the master.
            local_values = [fn() for fn in funcs]
            loss = torch.logsumexp(torch.stack([value.to(ph.z.device) for value in local_values]), 0) / 1000.
            loss.backward()
            if world > 1:
                with torch.no_grad():
                    gradient = flat_grad(master)
                    for replica in nets[1:]:
                        gradient.add_(flat_grad(replica).to(ph.z.device))
                    copy_vector(gradient, master_parameters, gradients=True)
            return loss
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(devices)
        start = time.perf_counter()
        # Compile each backward separately: concurrent first backward compilation
        # across devices races inside the installed PyTorch metrics context.
        for device, fn, replica in zip(devices, funcs, nets):
            with torch.cuda.device(device):
                (fn() / 1000.).backward()
                torch.cuda.synchronize(device)
                replica.zero_grad(set_to_none=True)
        value = closure()
        synchronize(devices)
        compile_seconds = time.perf_counter() - start
        gradient = flat_grad(master).detach().clone()
        if reference_grad is None:
            reference_grad, reference_loss = gradient, float(value.detach())
        parity = dict(loss_abs_difference=abs(float(value.detach()) - reference_loss),
                      gradient_relative_l2=float((gradient - reference_grad).norm() / reference_grad.norm().clamp_min(1e-30)),
                      gradient_max_abs=float((gradient - reference_grad).abs().max()))
        assert parity['gradient_relative_l2'] < 1e-6, parity
        closure(); synchronize(devices)
        metric = dict(compile_first_seconds=compile_seconds, **timed(closure, devices, count=8), **parity)
        metric['peak_allocated_GiB'] = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devices]
        opt = torch.optim.LBFGS(master_parameters, max_iter=20, max_eval=25, history_size=100,
                               tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')
        blocks = []
        for _ in range(3):
            before = calls
            niter = opt.state[master_parameters[0]].get('n_iter', 0)
            synchronize(devices); start = time.perf_counter()
            opt.step(closure)
            synchronize(devices)
            blocks.append(dict(seconds=time.perf_counter()-start, closures=calls-before,
                               actual_iterations=opt.state[master_parameters[0]].get('n_iter', 0)-niter))
        metric['lbfgs_blocks'] = blocks
        with torch.no_grad():
            metric['fixed_training_max_after_probe'] = float(core.case_loss(data.parts(ph, master)).max())
        report['training'][str(world)] = metric
        emit(dict(stage='training', gpus=world, **metric))
        save()
        del opt, nets, funcs, batches, master, master_parameters, phs, replica, local, value, gradient
        torch._dynamo.reset()
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    report['hardware_after'] = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv'], capture_output=True, text=True).stdout
    report['finished'] = time.time()
    save()
    emit(dict(stage='complete', report=str(out / 'report.json')))


if __name__ == '__main__':
    main()
