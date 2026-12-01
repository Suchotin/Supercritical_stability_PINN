"""Reproducible analytical checks of the new cycle estimator."""
import json
import numpy as np
from revalidate import cycles, detection, HERE

t=np.arange(0.,100.00001,.01)
constant=cycles(dict(t=t,m=.05+.005*np.cos(2*np.pi*t/4)))
growth=cycles(dict(t=t,m=.05+.0005*np.exp(.03*(t-20))*np.cos(2*np.pi*t/4)))
flat=cycles(dict(t=t,m=np.full_like(t,.05)))
monotone=cycles(dict(t=t,m=.05-1e-4*t))
small=cycles(dict(t=t,m=.05+.0001*np.cos(2*np.pi*t/4)))
result=dict(
    constant_period_max_error_s=max(abs(r['period']-4) for r in constant[:-1]),
    constant_amplitude_max_error_kg_s=max(abs(r['amplitude']-.005) for r in constant),
    exponential_growth_max_error_per_s=max(abs(r['sigma_abs']-.03) for r in growth[:-1]),
    constant_1pct_detected=detection(constant,.01) is not None,
    flat_no_cycles=len(flat)==0,
    monotone_no_cycles=len(monotone)==0,
    small_oscillation_no_1pct_detection=detection(small,.01) is None)
assert result['constant_period_max_error_s']<1e-10
assert result['constant_amplitude_max_error_kg_s']<1e-12
assert result['exponential_growth_max_error_per_s']<1e-9
assert all(result[k] for k in ['constant_1pct_detected','flat_no_cycles','monotone_no_cycles','small_oscillation_no_1pct_detection'])
(HERE/'fresh_checks/estimator_checks.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
