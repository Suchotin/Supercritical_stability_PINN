"""Диагностика v20: α(t) по режимам при разных Δt линеаризации, без эталонного прогона TempaFV.
Собирает .py из тех же исходников, что и ноутбук (base v19b 0..20 + C_REG + C_CLOUD + операторы)."""
import json, re, importlib.util, sys

spec = importlib.util.spec_from_file_location("b", "build_v20.py")
# build_v20.py пишет ноутбук при импорте — читаем его как текст и достаём строки ячеек
src = open("build_v20.py").read()

def grab(name):
    m = re.search(rf"^{name} = r'''(.*?)'''", src, re.S | re.M)
    if m is None:
        m = re.search(rf'^{name} = r"""(.*?)"""', src, re.S | re.M)
    return m.group(1)

C_REG, C_CLOUD, C_OP = grab("C_REG"), grab("C_CLOUD"), grab("C_OP")
C_BRANCH = grab("C_BRANCH")

nb = json.load(open("pinn_v19b_subspace_power.ipynb"))
base = "\n\n".join("".join(c["source"]) for c in nb["cells"][:21] if c["cell_type"] == "code")

# режимы без эталонного прогона TempaFV
C_CLOUD_D = C_CLOUD.replace('ref=R["ref"]', 'ref=None').replace(
    'onset_fv=R["onset_fv"], ntpc_fv=R["ntpc_fv"]', 'onset_fv=float("nan"), ntpc_fv=float("nan")')

# из ветви — только классы и загрузка чекпоинта, без обучения
i_tr = C_BRANCH.index("branch = BranchNetP()")
C_BRANCH_D = C_BRANCH[:i_tr] + '''
branch = BranchNetP().to(device=device, dtype=dtype)
ck = torch.load("v20_branch_param.pt", map_location=device, weights_only=False)
branch.load_state_dict(ck["model"]); branch = branch.double().eval()
for p_ in branch.parameters(): p_.requires_grad_(False)
print(f"ветвь v20 загружена: {len(ck['history'])} итераций, режимы {ck['regimes']}")

@torch.no_grad()
def branch_state(reg, t_sec, cl, model=None):
    model = branch if model is None else model
    Z = cl.zp.reshape(-1, 1); T = torch.full_like(Z, float(t_sec))
    P1 = torch.full_like(Z, reg.p1); P2 = torch.full_like(Z, reg.p2)
    G_hat, h_hat, _ = model(Z, T, P1, P2)
    G = (reg.G0_star * G_hat).reshape(-1); hh = (reg.h_in + reg.ns * Z * h_hat).reshape(-1)
    return torch.cat([hh, G[:1], (G * cl.Vi).sum().reshape(1)])
'''

# из операторной ячейки — только определения (до запуска свипа)
C_OP_D = C_OP[:C_OP.index("t0 = time.time(); log(")]

DIAG = r'''
# ================== диагностика: α(t) при разных Δt ==================
print("\nмаксимум инкремента ведущей моды по окну и порог, при разных Δt линеаризации")
print(f"{'Kout':>4} {'Nspc':>5} | " + " ".join(f"{('Δt=%.3f: max α / t*' % d):>26}" for d in (0.02, 0.05, 0.1)))
for reg in REG:
    ts = np.linspace(0.30 * reg.T_end_s, reg.T_end_s, 40)
    cells = []
    for dts in (0.02, 0.05, 0.1):
        al, om = [], []
        for t in ts:
            lam, _, _ = exact_spectrum(reg, float(t), cloud, dt_sec=dts)
            al.append(float(lam[0].real)); om.append(abs(float(lam[0].imag)))
        al = np.array(al); om = np.array(om)
        tstar = first_crossing(ts, al)
        per = 2*np.pi/np.interp(tstar, ts, om) if np.isfinite(tstar) else 2*np.pi/om[int(np.argmax(al))]
        cells.append(f"{al.max():+8.4f} / {tstar if np.isfinite(tstar) else float('nan'):7.1f} (T={per:.2f})")
    print(f"{reg.K:4d} {reg.ns:5.1f} | " + " ".join(f"{c:>26}" for c in cells), flush=True)

print("\nоценка демпфирования BE: α_Δt ≈ α − ω²Δt/2  (по периоду ведущей моды у максимума α)")
for reg in REG:
    ts = np.linspace(0.30 * reg.T_end_s, reg.T_end_s, 25)
    res = [exact_spectrum(reg, float(t), cloud, dt_sec=0.02)[0][0] for t in ts]
    al = np.array([float(x.real) for x in res]); om = np.array([abs(float(x.imag)) for x in res])
    k = int(np.argmax(al)); w = om[k]
    print(f"{reg.K:4d} {reg.ns:5.1f} | период {2*np.pi/w:5.2f} s, ω={w:5.2f} рад/с -> ω²Δt/2 = {w*w*0.1/2:6.3f} 1/с при Δt=0.1; max α(Δt=0.02) = {al[k]:+.4f}")
'''

open("v20_diag.py", "w").write("\n\n".join([base, C_REG, C_CLOUD_D, C_BRANCH_D, C_OP_D, DIAG]))
print("v20_diag.py собран")
