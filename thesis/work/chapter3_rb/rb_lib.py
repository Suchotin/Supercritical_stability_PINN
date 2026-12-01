"""Общие функции оценки погрешности по РБ-166-20 (приложение № 4) для документа «Глава 3 по РБ-166-20»
(07.10.2026; рабочий сценарий, не текст ВКР).

  gci        — коэффициент сходимости по сетке GCI по трём сеткам (РБ-166-20, формулы (8)–(12); Celik и др., 2008):
               порядок p итерационно, GCI для результата на сетке 128 объёмов и стандартная неопределённость
               u_num = GCI / k, k = 1,15;
  aggregate  — среднее относительное отклонение и полная неопределённость по совокупности режимов
               (РБ-166-20, формулы (16)–(21));
  peaks      — экстремумы ряда с параболическим уточнением; период и коэффициент затухания за период
               по соседним максимумам и минимумам (логарифмический декремент).
"""
from __future__ import annotations

import numpy as np

FS = 1.25      # коэффициент надёжности (РБ-166-20, пояснение к (11), три и более сеток)
K_COV = 1.15   # коэффициент охвата (РБ-166-20, пояснение к (12))


def observed_order(e21, e32, r21=2.0, r32=2.0, it=200):
    """Порядок p по (8)–(10) РБ-166-20: p = |ln|e32/e21| + q(p)| / ln r21, q(p) = ln((r21^p − s)/(r32^p − s)),
    s = sign(e32/e21). Возвращает (p, s); None, если одна из разностей равна нулю."""
    if e21 == 0 or e32 == 0:
        return None, 0.0
    s = float(np.sign(e32/e21))
    p = 1.0
    for _ in range(it):
        q = np.log((r21**p - s)/(r32**p - s))
        pn = abs(np.log(abs(e32/e21)) + q)/np.log(r21)
        if abs(pn - p) < 1e-12:
            p = pn
            break
        p = pn
    return float(p), s


def gci(S_fine, S_mid, S_coarse, target="coarse", r=2.0, r21=None, r32=None, p_formal=1.0, p_range=(0.5, 2.0)):
    """GCI по трём сеткам (S_fine — самая подробная; r21 = N_fine/N_mid, r32 = N_mid/N_coarse, по умолчанию оба r).
    target — сетка, для которой нужна оценка: 'coarse' (самая грубая), 'mid' (средняя как грубая сетка пары
    fine–mid) или 'fine' (самая подробная, GCI_fine). Для результата на более грубой сетке пары используется
    множитель r^p (Roache, 1998): GCI = F_s |ε| r^p / (r^p − 1). Если наблюдаемый порядок вне p_range, сходимость
    немонотонна или разность на подробной паре больше, берётся формальный порядок схемы p_formal и большая из двух
    разностей (оценка сверху)."""
    r21 = r if r21 is None else r21
    r32 = r if r32 is None else r32
    e21 = S_mid - S_fine
    e32 = S_coarse - S_mid
    p_obs, s = observed_order(e21, e32, r21, r32)
    monotone = s > 0
    converging = (p_obs is not None) and abs(e32) > abs(e21)
    ok = monotone and converging and p_range[0] <= p_obs <= p_range[1]
    p = p_obs if ok else p_formal
    ext = S_fine + (S_fine - S_mid)/(r21**p - 1)
    if target == "coarse":
        eps, S, rr, coarse = e32, S_coarse, r32, True
    elif target == "mid":
        eps, S, rr, coarse = e21, S_mid, r21, True
    else:
        eps, S, rr, coarse = e21, S_fine, r21, False
    if not ok:
        eps = max(abs(e21), abs(e32))
    rp = rr**p
    g = FS*abs(eps)*(rp if coarse else 1.0)/(rp - 1)
    return dict(S_fine=S_fine, S_mid=S_mid, S_coarse=S_coarse, e21=e21, e32=e32, p_obs=p_obs, s=s,
                monotone=bool(monotone), converging=bool(converging), p=float(p), p_used_observed=bool(ok),
                ext=float(ext), S=float(S), err_ext=float(S - ext), gci=float(g), u_num=float(g/K_COV),
                gci_rel=float(g/abs(S)) if S else None, u_rel=float(g/K_COV/abs(S)) if S else None)


def aggregate(E, u):
    """РБ-166-20, (16)–(21): E — отклонения по режимам, u — неопределённости по режимам (в одних единицах).
    Возвращает среднее отклонение, среднюю неопределённость, их разбросы, полную неопределённость и интервал."""
    E = np.asarray(E, float)
    u = np.asarray(u, float)
    n = len(E)
    Eb, ub = float(E.mean()), float(u.mean())
    uE = float(np.sqrt(((E - Eb)**2).sum()/(n - 1))) if n > 1 else 0.0
    uu = float(np.sqrt(((u - ub)**2).sum()/(n - 1))) if n > 1 else 0.0
    U = float(np.sqrt(ub**2 + uE**2 + uu**2))
    return dict(n=n, E_mean=Eb, u_mean=ub, u_E=uE, u_u=uu, U=U, lo=Eb - U, hi=Eb + U,
                E_min=float(E.min()), E_max=float(E.max()))


def extrema(t, y, t0=None, t1=None):
    """Локальные экстремумы с параболическим уточнением по трём точкам. Возвращает список (вид, t, y),
    вид = +1 для максимума, −1 для минимума; соседние экстремумы одного вида объединяются (берётся больший
    по модулю)."""
    i = np.arange(1, len(y) - 1)
    mx = i[(y[i] > y[i - 1]) & (y[i] >= y[i + 1])]
    mn = i[(y[i] < y[i - 1]) & (y[i] <= y[i + 1])]
    out = []
    for k, idx in ((1, mx), (-1, mn)):
        for j in idx:
            y0, y1, y2 = y[j - 1], y[j], y[j + 1]
            den = y0 - 2*y1 + y2
            dt = t[j + 1] - t[j]
            x = 0.5*(y0 - y2)/den if den != 0 else 0.0
            x = float(np.clip(x, -1, 1))
            te = t[j] + x*dt
            ye = y1 - 0.25*(y0 - y2)*x
            if (t0 is None or te >= t0) and (t1 is None or te <= t1):
                out.append((k, float(te), float(ye)))
    out.sort(key=lambda z: z[1])
    clean = []
    for e in out:
        if clean and clean[-1][0] == e[0]:
            if abs(e[2]) > abs(clean[-1][2]):
                clean[-1] = e
            continue
        clean.append(e)
    return clean


def half_waves(t, y, t0, t1, floor, rel=0.05):
    """Полуволны отклонения y(t) от стационарного значения между соседними переходами через нуль.
    Переход учитывается, если после него |y| достигает порога h = max(floor, rel·A_пред), где A_пред — амплитуда
    предыдущей полуволны (иначе малые колебания около нуля дают ложные переходы). Возвращает список полных
    полуволн (t_начала, t_конца, t_экстремума, амплитуда A = max|y|, знак)."""
    k = (t >= t0) & (t <= t1)
    t, y = t[k], y[k]
    if len(t) < 3:
        return []
    cr = []                     # моменты переходов (линейная интерполяция)
    sgn = 0
    A_prev = 0.0
    seg_max = 0.0
    for i in range(1, len(t)):
        s = 1 if y[i] > 0 else -1
        if sgn == 0:
            if abs(y[i]) >= floor:
                sgn = s
            continue
        seg_max = max(seg_max, abs(y[i])) if s == sgn else seg_max
        if s != sgn:
            # проверка гистерезиса: дойдёт ли новая полуволна до порога
            h = max(floor, rel*max(seg_max, A_prev))
            j = i
            while j < len(t) and (1 if y[j] > 0 else -1) == s and abs(y[j]) < h:
                j += 1
            if j < len(t) and (1 if y[j] > 0 else -1) == s:
                tc = t[i - 1] - y[i - 1]*(t[i] - t[i - 1])/(y[i] - y[i - 1])
                cr.append(float(tc))
                A_prev = seg_max
                seg_max = abs(y[i])
                sgn = s
    out = []
    for a, b in zip(cr[:-1], cr[1:]):
        m = (t >= a) & (t <= b)
        if m.sum() < 3:
            continue
        j = np.argmax(np.abs(y[m]))
        out.append((a, b, float(t[m][j]), float(np.abs(y[m][j])), int(np.sign(y[m][j]))))
    return out


def decay_by_halfwaves(t, y, t0, t1, floor, min_half=3, reg=0.2):
    """Период P = 2·(средняя длительность полуволны) и коэффициент затухания за период DR = exp(λP), где λ —
    наклон прямой по ln A_k (амплитуды полных полуволн) от моментов их экстремумов, метод наименьших квадратов.
    Оценка считается определённой, если полных полуволн с A ≥ floor не меньше min_half, а их длительности
    отличаются от средней не больше чем на reg."""
    hw = [w for w in half_waves(t, y, t0, t1, floor) if w[3] >= floor]
    res = dict(n_half=len(hw), half=hw)
    if len(hw) < 2:
        res["ok"] = False
        return res
    dur = np.array([w[1] - w[0] for w in hw])
    tk = np.array([w[2] for w in hw])
    A = np.array([w[3] for w in hw])
    P = float(2*dur.mean())
    lam = float(np.polyfit(tk, np.log(A), 1)[0])
    regular = bool(np.all(np.abs(dur/dur.mean() - 1) <= reg))
    res.update(P=P, lam=lam, DR=float(np.exp(lam*P)), A_first=float(A[0]), A_last=float(A[-1]),
               t_first=float(hw[0][0]), t_last=float(hw[-1][1]), regular=regular,
               ok=bool(len(hw) >= min_half and regular))
    return res


def decay_by_peaks(t, y, t0, t1, floor):
    """Период и коэффициент затухания за период по соседним экстремумам отклонения y(t) от стационарного
    значения (y — относительное отклонение расхода). Полуамплитуды A_k = |y_{k+1} − y_k|/2 между соседними
    экстремумами относятся к серединам полупериодов; коэффициент затухания за период DR = exp(λ P), где λ —
    наклон прямой, проведённой по ln A_k методом наименьших квадратов (средний логарифмический декремент),
    P — среднее расстояние между соседними максимумами и между соседними минимумами. Учитываются экстремумы,
    у которых |y| ≥ floor."""
    ex = [e for e in extrema(t, y, t0, t1) if abs(e[2]) >= floor]
    res = dict(n_ext=len(ex), ext=ex)
    if len(ex) < 3:
        return res
    tm = np.array([0.5*(a[1] + b[1]) for a, b in zip(ex[:-1], ex[1:])])
    A = np.array([0.5*abs(b[2] - a[2]) for a, b in zip(ex[:-1], ex[1:])])
    tmax = np.array([e[1] for e in ex if e[0] == 1])
    tmin = np.array([e[1] for e in ex if e[0] == -1])
    sp = np.r_[np.diff(tmax), np.diff(tmin)]
    if len(sp) == 0:
        return res
    P = float(sp.mean())
    lam = float(np.polyfit(tm, np.log(A), 1)[0]) if len(A) >= 2 else None
    res.update(P=P, n_P=int(len(sp)), lam=lam, DR=float(np.exp(lam*P)) if lam is not None else None,
               A_first=float(A[0]), A_last=float(A[-1]), t_first=float(ex[0][1]), t_last=float(ex[-1][1]),
               n_half=int(len(A)))
    return res
