"""Causal neural windows with exact value AND time-slope transfer.

The s**2 factor imposes two initial constraints. The remaining function is the
same trainable spatial/temporal tanh network, not a temporal polynomial basis.
Versioned replay is mandatory: legacy windows and C1 windows differ.
"""
import copy
import math

import numpy as np
import torch
from torch import nn

FORMAT = 'causal-separable-c1-v1'


class BoundedWeight(nn.Module):
    def __init__(self, limit):
        super().__init__()
        self.limit = float(limit)

    def forward(self, weight):
        return self.limit*torch.tanh(weight/self.limit)


def bound_temporal_hidden(net):
    # Window-local time should not acquire arbitrarily narrow tanh transitions.
    # Output amplitudes remain unrestricted; all underlying weights still train.
    from torch.nn.utils.parametrize import register_parametrization
    for layer in net.time[:-1]:
        if isinstance(layer, nn.Linear):
            register_parametrization(layer, 'weight', BoundedWeight(3/math.sqrt(layer.in_features)))
            register_parametrization(layer, 'bias', BoundedWeight(4.))


def context(ns, value, slope=None, net=None):
    h = ns['h_in'] + ns['case_fv'].nspc * value[:, 1:]
    rho, chi = ns['rho_chi'](h)
    result = torch.cat([value[:, 1:], rho / 2, chi / 2], 1)
    if net is not None and net.space[0].in_features == 6:
        result = torch.cat([result, torch.asinh(slope)], 1)
    return result


def endpoint(net, z, x):
    s = torch.ones_like(z)
    return torch.func.jvp(lambda u: net(z, u, x), (s,), (s,))


class Profile(nn.Module):
    def __init__(self, initial, ns):
        super().__init__()
        if ns.get('nodal_fields', False) or ns.get('flux_coordinates', False):
            raise ValueError('This version uses the original v13 residual coordinates')
        self.initial, self.ns = initial, ns
        self.terms = nn.ModuleList()
        self.factors, self.modes = [], []
        self._cache = []

    def pair(self, z):
        # Exact repeated-coordinate cache; no interpolation or nodal output model.
        if not z.requires_grad:
            unique, inverse = torch.unique(z.detach().reshape(-1), sorted=True, return_inverse=True)
            zz = unique.reshape(-1, 1)
            for key, value, slope in self._cache:
                if torch.equal(key, zz):
                    return value[inverse], slope[inverse]
            value, slope = self._evaluate(zz)
            value, slope = value.detach(), slope.detach()
            self._cache = (self._cache + [(zz.clone(), value, slope)])[-8:]
            return value[inverse], slope[inverse]
        return self._evaluate(z)

    def _evaluate(self, z):
        value = self.initial(z)
        slope = torch.zeros_like(value)
        for i, (factor, mode, net) in enumerate(zip(self.factors, self.modes, self.terms)):
            x = context(self.ns, value, slope, net)
            need_slope = mode == FORMAT or i == len(self.terms)-1 or self.modes[i+1] == FORMAT
            if need_slope:
                end, deriv = endpoint(net, z, x)
            else:
                end, deriv = net(z, torch.ones_like(z), x), 0.
            if mode == 'legacy':
                value = value + factor * end
                slope = end + deriv
            elif mode == FORMAT:
                value = value + factor * (slope + end)
                slope = slope + 2 * end + deriv
            else:
                raise ValueError('Unknown window representation')
        return value, slope

    def forward(self, z):
        return self.pair(z)[0]

    def append(self, net, factor, mode):
        frozen = copy.deepcopy(net).eval().requires_grad_(False)
        updated = []
        # Advance exact cached functions at already queried coordinates. Otherwise
        # each window would replay the entire frozen past just to refill its cache.
        with torch.no_grad():
            for z, value, slope in self._cache:
                end, deriv = endpoint(frozen, z, context(self.ns, value, slope, frozen))
                if mode == 'legacy':
                    updated.append((z, value+factor*end, end+deriv))
                elif mode == FORMAT:
                    updated.append((z, value+factor*(slope+end), slope+2*end+deriv))
                else:
                    raise ValueError('Unknown window representation')
        self.terms.append(frozen)
        self.factors.append(float(factor))
        self.modes.append(mode)
        self._cache = updated


class Window(nn.Module):
    def __init__(self, profile, t0, dt, previous=None, curvature=False, rich=False, bounded=False):
        super().__init__()
        self.profile, self.ns = profile, profile.ns
        self.t0, self.dt = float(t0), float(dt)
        self.correction = self.ns['SeparableMLP'](32 if rich else 16, 2).to(
            device=self.ns['device'], dtype=self.ns['dtype'])
        if rich:
            layer = nn.Linear(6, 32).to(device=self.ns['device'], dtype=self.ns['dtype'])
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.correction.space[0] = layer
        if bounded:
            bound_temporal_hidden(self.correction)
        # Keep useful spatial features; do not inherit saturated temporal weights.
        compatible = previous is not None and previous.space[0].weight.shape == self.correction.space[0].weight.shape
        if compatible:
            self.correction.space.load_state_dict(previous.space.state_dict())
        with torch.no_grad():
            self.correction.time[-1].weight.mul_(.001)
            self.correction.time[-1].bias.zero_()
            if curvature and compatible:
                s = torch.ones(1, 1, device=self.ns['device'], dtype=self.ns['dtype'])
                def temporal(x):
                    return previous.time(2*x-1)
                def first(x):
                    return torch.func.jvp(temporal, (x,), (torch.ones_like(x),))[1]
                b, bd = torch.func.jvp(temporal, (s,), (s,))
                _, bdd = torch.func.jvp(first, (s,), (s,))
                second = (2*bd+bdd if profile.modes[-1] == 'legacy' else 2*b+4*bd+bdd)
                tangent_curvature = .5*self.dt/profile.factors[-1]*second
                self.correction.time[-1].bias.copy_(tangent_curvature.flatten())
        self.correction.requires_grad_(True)

    def forward(self, z, t):
        s = (t - self.t0) / self.dt
        base, slope = self.profile.pair(z)
        correction = self.correction(z, s, context(self.ns, base, slope, self.correction))
        y = base + self.dt * (s * slope + s.square() * correction)
        return y[:, :1], y[:, 1:], 0 * t


class ResidualVector:
    """Same FV equations/weights as the active notebook, factorized evaluation.

    Spatial and temporal branches are each evaluated once on their own grid,
    instead of repeating both on the Cartesian product. All weights train.
    """
    def __init__(self, ns, model, nt=32, unit=None):
        self.ns, self.model, self.n = ns, model, ns['N_P']
        self.named = list(model.correction.named_parameters())
        self.shapes = [p.shape for _, p in self.named]
        self.sizes = [p.numel() for _, p in self.named]
        self.initial = torch.cat([p.detach().reshape(-1) for _, p in self.named])
        dev, dtype = ns['device'], ns['dtype']
        if unit is None:
            unit = np.r_[0., (np.polynomial.legendre.leggauss(nt-2)[0]+1)/2, 1.]
        self.s = torch.as_tensor(unit, device=dev, dtype=dtype).reshape(-1, 1)
        forcing = ns['physics'].forcing
        # np.interp is correct for values, but detaches time and cannot enter JVP.
        # Store the identical piecewise-linear ramp as Torch arrays for dR/dt.
        keep = np.r_[np.diff(forcing.tau) != 0, True]
        self.power_time = torch.as_tensor(forcing.tau[keep], device=dev, dtype=dtype)
        self.power_values = torch.as_tensor(forcing.power[keep], device=dev, dtype=dtype)
        if len(self.power_time) < 2 or not bool(torch.all(self.power_time[1:] > self.power_time[:-1])):
            raise ValueError('Power ramp must contain at least two ordered times')
        self.z = torch.cat([torch.zeros(1, 1, device=dev, dtype=dtype), ns['zp_t']])
        with torch.no_grad():
            self.base, self.slope = (x.detach() for x in model.profile.pair(self.z))
            self.x = torch.cat([2*torch.log1p(64*self.z)/np.log(65)-1,
                                context(ns, self.base, self.slope, model.correction)], 1).detach()
            self.q = ns['physics'].NQ_prime(model.t0 + model.dt*self.s).detach()
            self.power = ns['physics'].forcing.power_torch(
                (model.t0 + model.dt*self.s)*ns['K_TIME']).detach()

    def unpack(self, flat):
        return {name: p.reshape(shape) for (name, _), p, shape in
                zip(self.named, flat.split(self.sizes), self.shapes)}

    def fields(self, flat, unit=None):
        params = self.unpack(flat)
        sp = {k[6:]: v for k, v in params.items() if k.startswith('space.')}
        tp = {k[5:]: v for k, v in params.items() if k.startswith('time.')}
        net = self.model.correction
        a = torch.func.functional_call(net.space, sp, (self.x,)).reshape(-1, 2, net.rank)
        unit = self.s if unit is None else unit
        b, bd = torch.func.jvp(
            lambda s: torch.func.functional_call(net.time, tp, (2*s-1,)),
            (unit,), (torch.ones_like(unit),))
        value = torch.einsum('ncr,tr->tnc', a, b) / math.sqrt(net.rank)
        ds = torch.einsum('ncr,tr->tnc', a, bd) / math.sqrt(net.rank)
        s = unit[:, None, :]
        y = self.base[None] + self.model.dt*(s*self.slope[None]+s.square()*value)
        yt = self.slope[None] + 2*s*value + s.square()*ds
        return y, yt

    def components(self, flat, unit=None):
        ns, c = self.ns, self.ns['case_fv']
        y, yt = self.fields(flat, unit)
        if unit is None:
            q, power = self.q, self.power
        else:
            # Differentiate the forcing too, not just the neural fields.
            t = self.model.t0+self.model.dt*unit
            tau = (t*ns['K_TIME']).clamp(self.power_time[0], self.power_time[-1])
            j = torch.searchsorted(self.power_time, tau.contiguous(), right=True).clamp(1, len(self.power_time)-1)
            slope = (self.power_values[j]-self.power_values[j-1])/(self.power_time[j]-self.power_time[j-1])
            power = self.power_values[j-1]+slope*(tau-self.power_time[j-1])
            c_forcing = ns['physics'].case
            q = c_forcing.beta_pc/c_forcing.Cp_pc*power/(c_forcing.rho_pc*c_forcing.w0*c_forcing.A)
        g, h = c.G0_star*y[:, :, 0], ns['h_in']+c.nspc*y[:, :, 1]
        gd, hd = c.G0_star*yt[:, :, 0], c.nspc*yt[:, :, 1]
        gi = g[:, 0]
        g, h, gd, hd = g[:, 1:], h[:, 1:], gd[:, 1:], hd[:, 1:]
        rho, chi = ns['rho_chi'](h)
        v = ns['Vi_t'].T
        gf, gh = ns['transport_face_fluxes'](g, h, gi[:, None], ns['h_in'],
            ns['A_C'], ns['A_L'], ns['A_R'], ns['UPWIND'])
        rm = (chi*hd+(gf[:, 1:]-gf[:, :-1])/v)/c.mass_scale
        re = ((rho+h*chi)*hd+(gh[:, 1:]-gh[:, :-1])/v-q)/c.energy_scale
        friction = (ns['Lambda_dyn'](g, h, power_W=power) if 'kirillov74' in ns
                    else ns['Lambda_dyn'](g, h))
        dpc = ns['pressure_terms'](g, rho, friction, v, gi, gf[:, -1],
                                 ns['rho_in'], c.Fr, c.kin, c.kout)['total']
        rp = ((gd*v).sum(1)+dpc-c.dpi_star)/c.dpi_star
        return rm, re, rp

    def __call__(self, flat):
        rm, re, rp = self.components(flat)
        nt, n = len(self.s), self.n
        return torch.cat([(2/(nt*n))**.5*rm.reshape(-1),
                          (.5/(nt*n))**.5*re.reshape(-1), (20/nt)**.5*rp])

    def install(self, flat):
        params = self.unpack(flat)
        with torch.no_grad():
            for name, p in self.named:
                p.copy_(params[name])


def replay(ns, ck):
    modes = ck.get('window_modes', ['legacy']*len(ck['windows']))
    if ck.get('network_format', FORMAT) != FORMAT:
        raise ValueError('Unsupported neural checkpoint format')
    if FORMAT in modes and ck.get('network_format') != FORMAT:
        raise ValueError('C1 checkpoint must declare its representation')
    if len(modes) != len(ck['windows']) or len(modes) != len(ck['factors']):
        raise ValueError('Inconsistent window metadata')
    initial = ns['SteadyProfile'](ck['initial_g'], ck['initial_q'], ns)
    initial.shift = ck['initial_shift']
    profile = Profile(initial, ns).to(device=ns['device'], dtype=ns['dtype'])
    for weights, factor, mode in zip(ck['windows'], ck['factors'], modes):
        width = weights['space.0.weight'].shape[0]
        inputs = weights['space.0.weight'].shape[1]
        net = ns['SeparableMLP'](width, 2).to(device=ns['device'], dtype=ns['dtype'])
        if inputs != 4:
            net.space[0] = nn.Linear(inputs, width).to(device=ns['device'], dtype=ns['dtype'])
        if any('parametrizations' in key for key in weights):
            bound_temporal_hidden(net)
        net.load_state_dict(weights)
        profile.append(net, factor, mode)
    return profile


def assert_checkpoint(core, ck):
    if ck.get('network_format') == FORMAT:
        expected = ck.get('base_physics_id', '') + '::' + FORMAT
        if ck.get('physics_id') != expected:
            raise ValueError('C1 checkpoint representation guard is missing')
        core.assert_checkpoint_physics(dict(ck, physics_id=ck['base_physics_id']))
    else:
        core.assert_checkpoint_physics(ck)
