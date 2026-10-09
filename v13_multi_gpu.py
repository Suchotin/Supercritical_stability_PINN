"""Exact parameter-batch parallelism for the causal v13 neural correction."""
import copy
import torch
import v13_parametric_verified as core


def _flat_grad(net):
    return torch.cat([parameter.grad.reshape(-1) for parameter in net.parameters()])


def _copy_vector(vector, parameters, gradients=False):
    offset = 0
    for parameter in parameters:
        destination = parameter.grad if gradients else parameter
        destination.copy_(vector[offset:offset + parameter.numel()].view_as(parameter))
        offset += parameter.numel()


def _partition(source, selection, device):
    target = object.__new__(core.WindowBatch)
    varying = {'p', 'pn', 'base', 'context', 'dp', 'rho_in', 'q'}
    for key, value in vars(source).items():
        if key in varying:
            value = value[selection]
        setattr(target, key, value.detach().to(device) if torch.is_tensor(value) else value)
    return target


def _compile_part(physics, net, data, sharpness, loss_scale):
    def part():
        return torch.logsumexp(core.case_loss(data.parts(physics, net)) * (sharpness / loss_scale), dim=0)
    return torch.compile(part, fullgraph=True)


class ParallelLoss:
    """L-BFGS owns only master weights; replicas contribute to the same loss.

    No averaging of local objectives: logsumexp over partitions equals the
    original global logsumexp. Replica parameter gradients are summed only
    after differentiation of that global objective.
    """
    def __init__(self, physics, master, batch, sharpness, loss_scale, count=2):
        if count < 2 or count > torch.cuda.device_count():
            raise ValueError('Requested training GPU count is unavailable')
        self.device = next(master.parameters()).device
        if self.device != torch.device('cuda:0'):
            raise ValueError('ParallelLoss expects the master on visible cuda:0')
        self.master = master
        self.devices = [torch.device('cuda', i) for i in range(count)]
        self.nets = [master] + [copy.deepcopy(master).to(d) for d in self.devices[1:]]
        self.physics = [physics] + [copy.deepcopy(physics).to(d) for d in self.devices[1:]]
        self.sharpness = sharpness
        self.functions = []
        self.batches = []
        for ph, net, device, selection in zip(
            self.physics, self.nets, self.devices,
            torch.tensor_split(torch.arange(len(batch.p), device=self.device), count),
        ):
            if not len(selection):
                raise ValueError('Training batch is smaller than GPU count')
            local = _partition(batch, selection, device)
            self.batches.append(local)
            self.functions.append(_compile_part(ph, net, local, sharpness.to(device), loss_scale))
        self.warmed = False
        self.calls = 0

    def warmup(self):
        # First AOT backward compilation must be serial with PyTorch 2.9.1.
        # Once compiled, the backward graphs may execute concurrently.
        for device, net, fn in zip(self.devices, self.nets, self.functions):
            with torch.cuda.device(device):
                net.zero_grad(set_to_none=True)
                (fn() / self.sharpness.to(device)).backward()
                torch.cuda.synchronize(device)
                net.zero_grad(set_to_none=True)
        self.warmed = True

    def __call__(self):
        if not self.warmed:
            self.warmup()
        self.calls += 1
        for net in self.nets:
            net.zero_grad(set_to_none=True)
        with torch.no_grad():
            vector = torch.cat([p.reshape(-1) for p in self.master.parameters()])
            for device, net in zip(self.devices[1:], self.nets[1:]):
                _copy_vector(vector.to(device), net.parameters())
        local_values = [fn() for fn in self.functions]
        loss = torch.logsumexp(torch.stack([v.to(self.device) for v in local_values]), dim=0) / self.sharpness
        loss.backward()
        with torch.no_grad():
            gradient = _flat_grad(self.master)
            for net in self.nets[1:]:
                gradient.add_(_flat_grad(net).to(self.device))
            _copy_vector(gradient, self.master.parameters(), gradients=True)
        return loss
