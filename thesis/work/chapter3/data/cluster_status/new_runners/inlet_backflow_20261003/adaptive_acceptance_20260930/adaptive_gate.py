"""Unbounded 1-2-5 residual tolerance ladder; physical gates are never relaxed."""
import ast
import hashlib
import inspect
import math
from pathlib import Path


def next_target(value):
    exponent = math.floor(math.log10(value))
    for decade in [exponent, exponent + 1]:
        for mantissa in [1., 2., 5.]:
            candidate = mantissa * 10.**decade
            if candidate > value * (1. + 1e-12):
                if not math.isfinite(candidate):
                    raise OverflowError('Residual tolerance is no longer representable')
                return candidate
    raise OverflowError('Could not represent the next residual tolerance')


def physical_failure(audit, require_wall=False):
    for key in ['finite', 'inside_tabulated_EOS', 'boundary_flow_supported']:
        if audit.get(key) is not True:
            return key
    if require_wall or 'wall_closure' in audit:
        if audit.get('wall_closure', {}).get('valid') is not True:
            return 'wall_closure'
    return None


def checked_loss(metrics, audit):
    values = [metrics.get('loss'), audit.get('loss')]
    if any(v is None or not math.isfinite(v) for v in values):
        return None
    return max(values)


class AdaptiveAcceptance:
    def __init__(self, target=1e-7, attempts=5, require_wall=False, saved=None, failed=None):
        if not math.isfinite(target) or target <= 0 or attempts < 1:
            raise ValueError('Invalid initial target or number of attempts')
        self.current = target
        self.initial = target
        self.attempts = attempts
        self.require_wall = require_wall
        self.failures = 0
        self.total_failures = 0
        self.promotions = 0
        self.stop_reason = None
        self.window_t0 = None
        self.failed = failed
        self.emit = lambda event: None
        self.persist = lambda: None
        self.provenance = {}
        if saved:
            if saved.get('name') != 'five-failures-unbounded-125-v1':
                raise ValueError('Unsupported saved acceptance policy')
            self.current = max(target, saved['current_target'])
            self.initial = saved['initial_target']
            self.failures = saved['consecutive_failures']
            self.total_failures = saved['total_residual_failures']
            self.promotions = saved['promotions']
            self.window_t0 = saved.get('window_t0')

    def consider(self, metrics, audit, t0, dt):
        if self.window_t0 is None or abs(t0-self.window_t0) > 1e-8:
            self.window_t0, self.failures = t0, 0
        self.stop_reason = physical_failure(audit, self.require_wall)
        loss = checked_loss(metrics, audit)
        if self.stop_reason is None and loss is None:
            self.stop_reason = 'nonfinite_residual'
        if self.stop_reason is not None:
            self.failures = 0
        elif loss > self.current:
            self.failures += 1
            self.total_failures += 1
            if self.failures >= self.attempts:
                previous = self.current
                self.current = next_target(previous)
                self.failures = 0
                self.promotions += 1
                self.emit(dict(event='acceptance_threshold_raised', t0=t0, dt=dt,
                               previous_target=previous, current_target=self.current,
                               checked_loss=loss, attempts_before_raise=self.attempts,
                               ceiling=None))
        else:
            self.failures = 0
        self.persist()
        return self.current

    def accepted(self):
        self.failures = 0
        self.stop_reason = None
        self.persist()

    def can_retry_at_minimum(self, metrics, audit):
        loss = checked_loss(metrics, audit)
        return (physical_failure(audit, self.require_wall) is None and
                loss is not None and loss > self.current)

    def resume_window(self, proposed, t):
        if self.failed is not None and abs(self.failed['t0']-t) < 1e-7:
            return float(self.failed['dt'])
        return proposed

    def snapshot(self):
        return dict(name='five-failures-unbounded-125-v1', initial_target=self.initial,
                    current_target=self.current, attempts_before_raise=self.attempts,
                    ceiling=None, sequence='1, 2, 5 times powers of ten',
                    consecutive_failures=self.failures, total_residual_failures=self.total_failures,
                    promotions=self.promotions, window_t0=self.window_t0,
                    physical_failure=self.stop_reason, **self.provenance)

    def row_metadata(self):
        return dict(acceptance_target=self.current, acceptance_ceiling=None,
                    residual_failures_since_raise=self.failures,
                    total_tolerance_promotions=self.promotions,
                    physical_failure_reason=self.stop_reason)


def instrument_train(source):
    """Insert policy hooks without changing the original loss or physical gate."""
    tree = ast.parse(source)
    original_gate = [ast.dump(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'accepted' for t in n.targets)]
    counts = dict(audit=0, row=0, minimum=0, accepted=0, resume=0)

    class Hooks(ast.NodeTransformer):
        def visit_Assign(self, node):
            self.generic_visit(node)
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names == ['audit']:
                counts['audit'] += 1
                return [node, *ast.parse('target = adaptive_acceptance.consider(metrics, audit, t, ds)').body]
            if names == ['row']:
                counts['row'] += 1
                return [node, *ast.parse('row.update(adaptive_acceptance.row_metadata())').body]
            if names == ['proposed'] and ast.unparse(node.value) == "ck['next_window']":
                counts['resume'] += 1
                return [node, *ast.parse('proposed = adaptive_acceptance.resume_window(proposed, t)').body]
            return node

        def visit_If(self, node):
            self.generic_visit(node)
            if isinstance(node.test, ast.Name) and node.test.id == 'accepted':
                counts['accepted'] += 1
                node.body.insert(0, ast.parse('adaptive_acceptance.accepted()').body[0])
            if ast.unparse(node.test) == 'ds / 2 < min_window - 1e-12':
                counts['minimum'] += 1
                node.body = ast.parse('''if adaptive_acceptance.can_retry_at_minimum(metrics, audit):
    guess = model.correction
    attempt += 1
    continue
''').body + node.body
            return node

    result = Hooks().visit(tree)
    ast.fix_missing_locations(result)
    if counts != dict(audit=1, row=1, minimum=1, accepted=1, resume=1):
        raise ValueError(f'Unexpected training loop structure: {counts}')
    transformed_gate = [ast.dump(n.value) for n in ast.walk(result) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'accepted' for t in n.targets)]
    if original_gate != transformed_gate or len(original_gate) != 1:
        raise ValueError('Physical acceptance expression changed')
    return ast.unparse(result)+'\n'


def install(core, gate, output):
    """Persist exact effective runner and policy alongside immutable physics hashes."""
    output = Path(output)
    effective = instrument_train(inspect.getsource(core._train))
    target_file = output/'effective_adaptive_train.py'
    target_file.write_text(effective)
    gate.provenance = dict(policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           effective_train_sha256=hashlib.sha256(effective.encode()).hexdigest())
    old_json = core.atomic_json
    old_save = core.save_physics_checkpoint
    gate.emit = lambda event: print(__import__('json').dumps(event), flush=True)
    gate.persist = lambda: old_json(output/'acceptance_policy.json', gate.snapshot())

    def write_json(path, value):
        path = Path(path)
        if path.name in ['manifest.json', 'state.json']:
            value = dict(value, acceptance_policy=gate.snapshot(), acceptance_target=gate.current)
        return old_json(path, value)

    def save_checkpoint(value, path):
        return old_save(dict(value, acceptance_policy=gate.snapshot()), path)

    core.atomic_json = write_json
    core.save_physics_checkpoint = save_checkpoint
    core.adaptive_acceptance = gate
    exec(compile(effective, str(target_file), 'exec'), core.__dict__)
    gate.persist()
