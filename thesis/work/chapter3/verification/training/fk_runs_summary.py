"""Сводка прогонов PINN «Филоненко × Кириллов + ±1» (filonenko_kirillov_20261004) по журналам попыток.

Рабочий скрипт (не текст ВКР). Запускать на cvh100 (читает <режим>/<каталог>/state.json, diagnostics.json,
launch*.json); печатает JSON. Пример: python fk_runs_summary.py results launch.json > fk_runs_v1.json
"""
import datetime
import json
import sys
from pathlib import Path

B = Path.home()/'pinn/Supercritical_stability_PINN/filonenko_kirillov_20261004'
CASES = ['K20_N0p5', 'K20_N1p0', 'K20_N1p5', 'K20_N2p0', 'K20_N2p5', 'K10_N1p5', 'K05_N1p5', 'K02_N1p5']
sub = sys.argv[1] if len(sys.argv) > 1 else 'results'
launch_name = sys.argv[2] if len(sys.argv) > 2 else 'launch.json'


def reasons(x):
    a = x.get('fresh_audit') or {}
    w = a.get('wall_closure') or {}
    out = []
    if not a.get('finite', True):
        out.append('nonfinite')
    L, La = x.get('loss'), a.get('loss')
    if L is None or La is None or max(L, La) > 1e-7:
        out.append('loss')
    if not a.get('inside_tabulated_EOS', True):
        out.append('eos')
    if not a.get('forward_flow', True):
        out.append('reverse_flow')
    if w and not w.get('valid', True):
        out.append('wall')
    return out


res = {}
for c in CASES:
    r = B/c/sub
    st = json.loads((r/'state.json').read_text())
    la = json.loads((B/c/launch_name).read_text())
    d = json.loads((r/'diagnostics.json').read_text())
    t0 = datetime.datetime.fromisoformat(la['started']).timestamp()
    acc = [x for x in d if x.get('accepted')]
    rej = [x for x in d if not x.get('accepted')]
    sec = sum(x.get('seconds') or 0 for x in d)
    sec_rej = sum(x.get('seconds') or 0 for x in rej)
    last_fail = [x for x in d[-3:] if not x.get('accepted')]
    res[c] = dict(status=st['status'], failure=st.get('failure') or st.get('error'), started=la['started'],
                  stopped_unix=st['updated_unix'], wall_h=(st['updated_unix'] - t0)/3600,
                  t_reached=st['accepted_churkin_s'], windows=len(acc), attempts=len(d), rejected=len(rej),
                  accepted_after_random=sum(1 for x in acc if x.get('start') == 'random'),
                  opt_h=sec/3600, rejected_time_share=sec_rej/max(sec, 1e-9),
                  last_failure_reasons=sorted({k for x in last_fail for k in reasons(x)}),
                  last_window_s=(acc[-1]['t1'] - acc[-1]['t0']) if acc else None)
print(json.dumps(res, ensure_ascii=False, indent=1))
