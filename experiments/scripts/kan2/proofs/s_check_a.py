"""S-a, часть 1 (mpmath, s_core): S1-a знаки знаменателей, S1-b сдвиг, S2-b обусловленность.
Статус draft. Запуск из корня: python3 experiments/scripts/kan2/proofs/s_check_a.py"""
import sys, random, numpy as np, mpmath as mp
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from s_core import MPSpline, mpfam, dot
mp.mp.dps = 80
CAT = ['link', 'dk.ak', 'dk-1.ak-1', 'dk+1.ak-2']


def build(fam, par, steps, x0=0):
    x = [mp.mpf(x0)]
    for h in steps:
        x.append(x[-1] + mp.mpf(h))
    h0, hn = x[1] - x[0], x[-1] - x[-2]
    X = [x[0] - 2 * h0, x[0] - h0] + x + [x[-1] + hn, x[-1] + 2 * hn]
    phi, dphi = mpfam(fam, **par)
    return MPSpline(phi, dphi, X)


def signs(S):
    n, out = S.n, []
    for j in range(-2, n):
        out.append(mp.sign(dot(S.D[j + 4], S.Q[j + 3])))
    for k in range(n):
        out += [mp.sign(S.link(k)), mp.sign(dot(S.d(k), S.a(k))),
                mp.sign(dot(S.d(k - 1), S.a(k - 1))), mp.sign(dot(S.d(k + 1), S.a(k - 2)))]
    return out


def first_diff(a, b, n):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return 'D.Q' if i < n + 2 else CAT[(i - n - 2) % 4]
    return None


def boundary(fam, par, shape, smax=3.5):
    ref = signs(build(fam, par, [0.02 * g for g in shape]))
    ok = lambda s: signs(build(fam, par, [s * g for g in shape])) == ref
    prev, s = 0.02, 0.05
    while s <= smax:
        if not ok(s):
            lo, hi = prev, s
            for _ in range(30):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if ok(m) else (lo, m)
            S = build(fam, par, [hi * 1.0000001 * g for g in shape])
            return hi, first_diff(signs(S), ref, len(shape))
        prev, s = s, s + 0.05
    return None, None


print('== T check: link(2) / (-8 sin^3(h/2)/cos(h/2)), uniform, gamma=1')
for h in (0.5, 1.0, 2.0, 3.0):
    L = build('T', {'g': 1}, [h] * 6).link(2)
    print(f'h={h}: ratio={mp.nstr(L / (-8 * mp.sin(h / 2) ** 3 / mp.cos(h / 2)), 12)}')

print('== S1-a ET (beta=1): first sign change along scale s, shape max step=1')
random.seed(1)
shapes = [[1.0] * 6] + [[random.uniform(1, 3) for _ in range(6)] for _ in range(11)]
shapes = [[g / max(sh) for g in sh] for sh in shapes]
for al in (0.0, 0.5, 2.0):
    rows = []
    for sh in shapes:
        s, cat = boundary('ET', {'al': al, 'be': 1}, sh)
        if s is None:
            rows.append('none')
            continue
        hm = max(s * g for g in sh)
        pair = max(s * (sh[i] + sh[i + 1]) / 2 for i in range(len(sh) - 1))
        rows.append(f'{float(hm):.6f}/{float(pair):.4f}/{cat}')
    print(f'alpha={al}: beta*max h / beta*max pair-mean / first flipped:')
    print('  ' + '; '.join(rows))

print('== S1-a EP(1,2.5), TE(1): random grids, steps log-uniform, sign mismatches vs tiny scale')
for fam, par, hmax in (('EP', {'p': 1, 'q': 2.5}, 20.0), ('TE', {'lam': 1}, 30.0)):
    bad, zs = 0, []
    for _ in range(60):
        sh = [float(np.exp(random.uniform(np.log(1e-2), np.log(hmax)))) for _ in range(6)]
        ref = signs(build(fam, par, [g * 1e-3 / max(sh) for g in sh]))
        bad += signs(build(fam, par, sh)) != ref
        zs.append(max(sh) / min(sh))
    print(f'{fam}: grids=60 mismatches={bad} max step ratio={max(zs):.1e}')

print('== S1-b shift: max |omega(X+c) - omega(X)|, c=0.7')
for fam, par in (('EP', {'p': 1, 'q': 3}), ('TE', {'lam': 7}), ('ET', {'al': 1, 'be': 4})):
    st = [0.2, 0.35, 0.15, 0.3, 0.25, 0.2]
    S0, S1 = build(fam, par, st), build(fam, par, st, x0=0.7)
    d = 0
    for k in range(6):
        for th in (0.1, 0.5, 0.9):
            t0 = S0.X[k + 2] + th * mp.mpf(st[k])
            w0, w1 = S0.local(k, t0), S1.local(k, t0 + mp.mpf('0.7'))
            d = max(d, max(abs(a - b) for a, b in zip(w0, w1)))
    print(f'{fam}: {mp.nstr(d, 3)}')

print('== S2-b cond of rows a_j (uniform [0,1], n=16): raw / column-scaled')
for fam, par in (('TE', {'lam': 1}), ('TE', {'lam': 10}), ('TE', {'lam': 50}),
                 ('EP', {'p': 1, 'q': 3}), ('EP', {'p': 5, 'q': 10}), ('ET', {'al': 1, 'be': 6})):
    S = build(fam, par, [1 / 16] * 16)
    A = np.array([[float(v) for v in S.a(j)] for j in range(-2, 16)])
    As = A / np.linalg.norm(A, axis=0)
    print(f'{fam}{par}: {np.linalg.cond(A):.2e} / {np.linalg.cond(As):.2e}')
