"""Стационарная 1D-адаптация Type-B LSFVP, без донорного переключения.

Это не точная копия кода Zhang et al.: он не предоставлен. Геометрия
локальных объемов и сопряжение с интегральным импульсом заданы здесь явно.
Эталон используется только после обучения, ни в loss, ни в инициализации.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reference import build_context, numerical_reference

HERE = Path(__file__).resolve().parent


def geometry(n=129, irregular=False):
    """Узлы включают границы. Локальная ширина h; крайние объемы обрезаны.

    На регулярных узлах это разбиение. На смещенных узлах — локальные
    перекрывающиеся/разнесенные объемы, НЕ разбиение физического канала.
    Эта геометрическая адаптация не специфицирована в исходной статье.
    """
    step = 1.0 / (n - 1)
    z = np.linspace(0.0, 1.0, n)
    if irregular:
        z[1:-1] += np.random.default_rng(71015).uniform(-0.2, 0.2, n - 2) * step
    faces = np.column_stack([np.maximum(0, z - step / 2),
                             np.minimum(1, z + step / 2)])
    return z, faces, step


def type_b(z, faces, step):
    """Значение a0 квадратичного МНК на КАЖДОЙ локальной грани.

    re=3.1h, rs=.2h, omega=(1-r/re)^2. SVD-решение взвешенного МНК
    эквивалентно полному Type-B при полном ранге и не добавляет ridge.
    Строки для совпадающих граней независимо строятся одинаковым правилом.
    """
    re, rs = 3.1 * step, 0.2 * step
    rows, conds = [], []
    for f in faces.ravel():
        d = z - f
        ids = np.flatnonzero(abs(d) < re)
        w = (1 - abs(d[ids]) / re) ** 2
        eta = d[ids] / rs
        p = np.column_stack([np.ones_like(eta), eta, eta**2])
        b = np.sqrt(w)[:, None] * p
        if np.linalg.matrix_rank(b) != 3:
            raise ValueError('Недостаточный ранг Type-B')
        coeff = np.linalg.pinv(b, rcond=1e-14)[0] * np.sqrt(w)
        row = np.zeros(len(z)); row[ids] = coeff
        rows.append(row); conds.append(float(np.linalg.cond(b)))
    W = np.asarray(rows)
    reproduction = {str(k): float(np.max(abs(W @ z**k - faces.ravel()**k)))
                    for k in range(3)}
    if max(reproduction.values()) > 1e-11:
        raise ValueError(reproduction)
    return W, dict(polynomial_reproduction_max=reproduction,
                   max_weighted_design_condition=max(conds))


class Net(nn.Module):
    """4×60 SiLU из статьи; 1D-вход и два поля нашей системы.

    Входная энтальпия выполнена точно. Постоянный G и линейный h не заданы:
    оба выхода зависят от z через обучаемую сеть. Смещения 1 — единицы
    безразмерных переменных, а не данные стационарного эталона.
    """
    def __init__(self, h_in):
        super().__init__()
        layers, d = [], 1
        for _ in range(4):
            layers.extend([nn.Linear(d, 60), nn.SiLU()]); d = 60
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers).double()
        self.h_in = h_in

    def forward(self, z):
        x = self.net(2 * z.reshape(-1, 1) - 1)
        return 1 + x[:, 0], self.h_in + z.reshape(-1) * (1 + x[:, 1])


class Experiment:
    def __init__(self, ctx, irregular=False, n=129, nq=128):
        self.ctx = ctx
        z, faces, step = geometry(n, irregular)
        W, checks = type_b(z, faces, step)
        self.z = torch.tensor(z)
        self.faces = torch.tensor(faces)
        self.length = self.faces[:, 1] - self.faces[:, 0]
        self.W = torch.tensor(W)
        self.zq, self.wq = ctx.gauss(nq)
        self.checks = checks
        self.checks['max_adjacent_face_gap'] = float(np.max(abs(faces[:-1, 1] - faces[1:, 0])))
        self.checks['sum_local_lengths'] = float(self.length.sum())
        # Тест на известной форме стационарного баланса, без подбора расхода.
        g = torch.full_like(self.z, 1.25)
        h = ctx.h_in + ctx.q / 1.25 * self.z
        rm, re = self.transport(g, h)
        self.checks['linear_profile_mass_residual'] = float(rm.abs().max())
        self.checks['linear_profile_energy_residual'] = float(re.abs().max())
        assert self.checks['linear_profile_mass_residual'] < 1e-10
        assert self.checks['linear_profile_energy_residual'] < 1e-10

    def transport(self, g, h):
        gf = (self.W @ g).reshape(-1, 2)
        hf = (self.W @ h).reshape(-1, 2)
        # Условия на физических границах: значения сети; h(0)=h_in точно.
        # Внутренние грани полностью Type-B, без выбора донорной стороны.
        gf = torch.cat([g[:1], gf.reshape(-1)[1:-1], g[-1:]]).reshape(-1, 2)
        hf = torch.cat([h[:1], hf.reshape(-1)[1:-1], h[-1:]]).reshape(-1, 2)
        ef = gf * hf
        rm = (gf[:, 1] - gf[:, 0]) / self.length
        re = ((ef[:, 1] - ef[:, 0]) / self.length - self.ctx.q) / self.ctx.q
        return rm, re

    def loss(self, model):
        g, h = model(self.z)
        rm, re = self.transport(g, h)
        gq, hq = model(self.zq)
        dp = self.ctx.pressure(gq, hq, g[0], g[-1], h[-1], self.wq)
        rp = dp / self.ctx.c.dpi_star - 1
        # Ограждение пробных значений. У принятого решения должно быть нулевым.
        lo, hi = self.ctx.system.h_lo, self.ctx.system.h_hi
        bounds = (torch.relu(lo - h).square().mean()
                  + torch.relu(h - hi).square().mean()
                  + torch.relu(0.05 - g).square().mean())
        terms = torch.stack([rm.square().mean(), re.square().mean(), rp.square(), bounds])
        return terms[:3].sum() + 100 * terms[3], terms

    def evaluate(self, model, ref):
        ctx = self.ctx
        z = torch.linspace(0, 1, 2049, requires_grad=True)
        g, h = model(z)
        gz = torch.autograd.grad(g.sum(), z, create_graph=False, retain_graph=True)[0]
        ez = torch.autograd.grad((g * h).sum(), z, create_graph=False)[0]
        with torch.no_grad():
            loss, terms = self.loss(model)
            zq, wq = ctx.gauss(1024)
            gq, hq = model(zq)
            dp = ctx.pressure(gq, hq, g[0], g[-1], h[-1], wq)
            gs = ref['continuous']['g_star']
            hs = ctx.h_in + ctx.q / gs * z
            mass_defect = (g[-1] - g[0]) / gs
            energy_defect_shifted = (g[-1] * h[-1] - g[0] * h[0] - ctx.q) / ctx.q
            h_phys = ctx.c.h_pc + h * ctx.c.Cp_pc / ctx.c.beta_pc
            energy_defect_W = ((g[-1] * h_phys[-1] - g[0] * h_phys[0])
                               * ctx.system.kflow - ctx.power_W)
            m = dict(loss=float(loss), terms=terms.tolist(),
                     flow_mean_kg_s=float(g.mean()) * ctx.system.kflow,
                     flow_in_kg_s=float(g[0]) * ctx.system.kflow,
                     flow_out_kg_s=float(g[-1]) * ctx.system.kflow,
                     flow_rms_relative=float(((g / gs - 1).square().mean()).sqrt()),
                     flow_max_relative=float((g / gs - 1).abs().max()),
                     enthalpy_rms_over_rise=float(((h - hs).square().mean()).sqrt() / (ctx.q / gs)),
                     enthalpy_max_over_rise=float((h - hs).abs().max() / (ctx.q / gs)),
                     mass_global_relative=float(mass_defect),
                     energy_global_relative=float(energy_defect_W / ctx.power_W),
                     energy_global_defect_W=float(energy_defect_W),
                     energy_shifted_global_relative=float(energy_defect_shifted),
                     pressure_global_relative=float(dp / ctx.c.dpi_star - 1),
                     continuous_mass_rms=float(gz.square().mean().sqrt()),
                     continuous_energy_rms_relative=float(((ez - ctx.q) / ctx.q).square().mean().sqrt()),
                     h_star_min=float(h.min()), h_star_max=float(h.max()),
                     g_star_min=float(g.min()),
                     inside_eos=bool((h >= ctx.system.h_lo).all() and (h <= ctx.system.h_hi).all()),
                     quadrature_inside_eos=bool((hq >= ctx.system.h_lo).all() and (hq <= ctx.system.h_hi).all()),
                     quadrature_g_star_min=float(gq.min()),
                     admissibility_penalty=float(terms[3]))
            zsmall, wsmall = self.zq, self.wq
            gsmall, hsmall = model(zsmall)
            dpsmall = ctx.pressure(gsmall, hsmall, g[0], g[-1], h[-1], wsmall)
            m['pressure_quadrature_difference_relative'] = float((dp - dpsmall) / ctx.c.dpi_star)
            arrays = dict(z=z.detach().numpy(), g=g.detach().numpy(), h=h.detach().numpy(),
                          g_reference=np.full(len(z), gs), h_reference=hs.detach().numpy(),
                          particle_z=self.z.numpy(), faces=self.faces.numpy())
        return m, arrays


def run(ctx, reference, geometry_name, seed, steps, polish, output):
    torch.manual_seed(seed)
    exp = Experiment(ctx, geometry_name == 'irregular_local')
    net = Net(ctx.h_in)
    out = output / f'{geometry_name}_seed{seed}'
    out.mkdir(parents=True, exist_ok=False)
    initial_hash = hashlib.sha256(b''.join(x.detach().numpy().tobytes()
                              for x in net.state_dict().values())).hexdigest()
    history, stages = [], {}
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best = float('inf'); best_state = None; best_step = 0
    start = time.perf_counter()
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, terms = exp.loss(net)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at {i}')
        if i % 50 == 0 or i == steps:
            value = float(loss.detach())
            history.append(dict(stage='adam', step=i, loss=value, terms=terms.detach().tolist()))
            if value < best:
                best = value; best_step = i; best_state = copy.deepcopy(net.state_dict())
        if i % 2000 == 0 or i == steps:
            print(json.dumps(dict(geometry=geometry_name, seed=seed, stage='adam', step=i,
                                  loss=float(loss.detach()), seconds=time.perf_counter()-start)), flush=True)
        if i == steps:
            break
        loss.backward(); opt.step()
    net.load_state_dict(best_state)
    adam_seconds = time.perf_counter()-start
    stages['adam'], arrays = exp.evaluate(net, reference)
    stages['adam'].update(seconds=adam_seconds, steps=steps, selected_step=best_step)
    np.savez_compressed(out/'adam_profile.npz', **arrays)
    torch.save(net.state_dict(), out/'adam_state.pt')
    if polish:
        # Дополнительный опыт; L-BFGS не приписывается Adam-эксперименту статьи.
        start2 = time.perf_counter()
        opt2 = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=polish,
                               max_eval=polish*2, history_size=100,
                               tolerance_grad=1e-12, tolerance_change=1e-15,
                               line_search_fn='strong_wolfe')
        evaluations = 0
        def closure():
            nonlocal evaluations
            opt2.zero_grad(set_to_none=True)
            l, tr = exp.loss(net); l.backward(); evaluations += 1
            if evaluations % 25 == 0:
                history.append(dict(stage='lbfgs', step=evaluations,
                                    loss=float(l.detach()), terms=tr.detach().tolist()))
            return l
        opt2.step(closure)
        polish_seconds = time.perf_counter()-start2
        stages['lbfgs'], arrays = exp.evaluate(net, reference)
        stages['lbfgs'].update(seconds=polish_seconds, evaluations=evaluations,
                               iterations=int(opt2.state[next(iter(net.parameters()))].get('n_iter', 0)))
        np.savez_compressed(out/'lbfgs_profile.npz', **arrays)
        torch.save(net.state_dict(), out/'lbfgs_state.pt')
    report = dict(geometry=geometry_name, seed=seed, initial_state_sha256=initial_hash,
                  checks=exp.checks, stages=stages)
    (out/'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out/'history.json').write_text(json.dumps(history, indent=1))
    print(json.dumps(dict(finished=str(out), metrics=stages), ensure_ascii=False), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--polish', type=int, default=1000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--geometries', nargs='+', default=['regular', 'irregular_local'])
    p.add_argument('--output', type=Path, default=HERE/'results')
    args = p.parse_args()
    torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
    ctx = build_context()
    reference = numerical_reference(ctx, include_donor=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'reference.json').write_text(json.dumps(reference, ensure_ascii=False, indent=2))
    # Эталон в run передается ТОЛЬКО evaluate: в вычислении loss его нет.
    runs = []
    for geom in args.geometries:
        for seed in args.seeds:
            runs.append(run(ctx, reference, geom, seed, args.steps, args.polish, args.output))
            (args.output/'summary.json').write_text(json.dumps(runs, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
