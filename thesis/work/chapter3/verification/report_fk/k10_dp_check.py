"""K_out = 10, N_SPC = 1,5: как изменится расход квазистационарных режимов, если перепад давления увеличить так, чтобы
расход через необогреваемый канал совпал с расчётом по программе ТЕМПА-СК (−1,1668 % при Δp табл. 2.1)."""
import contextlib, dataclasses, io, sys
import numpy as np
sys.path.insert(0, '.')
from v5_system import BUNDLES, V5System, load_namespace
from stability_eigs import steady_state
with contextlib.redirect_stdout(io.StringIO()):
    ns = load_namespace(BUNDLES['FK_K10_N1p5'], 128)
c0 = ns['case_fv']
dp0, dpch0 = float(c0.dpi_star), float(c0.dp_ch)
print('Δp_ch =', dpch0, 'Па; Δπ* =', dp0)
def g_at(t, scale):
    ns['case_fv'] = dataclasses.replace(c0, dpi_star=dp0*scale, dp_ch=dpch0*scale)
    try:
        s = V5System(ns)
        with contextlib.redirect_stdout(io.StringIO()):
            u, q, pw, J, r0, r1, g = steady_state(s, ns, t)
    finally:
        ns['case_fv'] = c0
    return g, pw
g_cold0, _ = g_at(1.0, 1.0)
print('проверка: g при Δp×1,01 / g при Δp:', g_at(1.0, 1.01)[0]/g_cold0)
target = 1/(1 - 0.011668)
lo, hi = 1.0, 1.08
for _ in range(40):
    mid = 0.5*(lo + hi)
    g, _ = g_at(1.0, mid)
    if g/g_cold0 < target: lo = mid
    else: hi = mid
sc = 0.5*(lo + hi)
print(f'масштаб перепада {sc:.5f}: Δp = {dpch0*sc:.0f} Па вместо {dpch0:.0f}; расход через необогреваемый канал ×{g_at(1.0, sc)[0]/g_cold0:.5f}')
for t in [1, 20, 200, 400, 600, 800, 900, 1000, 1050]:
    g1, pw = g_at(float(t), 1.0)
    g2, _ = g_at(float(t), sc)
    print(f't={t:5.0f} с  Q={pw/1e3:7.2f} кВт  Δṁ/ṁ = {100*(g2/g1 - 1):+.3f} %')
