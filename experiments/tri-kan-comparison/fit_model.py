"""Frozen targets, selection and replay for the ML-R29 finite-sample comparison."""
import math
import time

import numpy as np
import quadratic as q
import screen

C = q.c
KS, SEEDS = screen.KS, tuple(range(29001, 29011))
WIDTHS = (8, 12, 16, 24, 32, 48, 64)
SIZES = (512, 512, 4096)
METHODS = ('b2', 'ms', 'tri81', 'tri297')


def groups(profile):
    if profile not in ('primary', 'full'):
        raise ValueError('unknown frozen profile')
    widths = WIDTHS if profile == 'full' else (16,)
    return [('balanced', k, m) for k in KS for m in widths] + [
        ('original', k, 16) for k in KS]


def scales():
    osc_sd = math.sqrt((1 + .25**2) / 2)
    _, info = screen.targets(np.array([0.]))
    def integral(s):
        return -math.expm1(-s) / s
    result = {}
    for row in info:
        rates = 4 * np.array(row['rates_t'])
        weights = 2 * np.array(row['normalized_modal_weights'])
        mean = math.fsum(c * integral(r) for c, r in zip(weights, rates))
        moment2 = math.fsum(c*d*integral(r+s) for c, r in zip(weights, rates)
                            for d, s in zip(weights, rates))
        result[row['k']] = osc_sd / math.sqrt(moment2 - mean**2)
    return result


def sample(seed, split):
    if seed not in SEEDS or split not in (0, 1, 2):
        raise ValueError('outside frozen data namespace')
    return np.random.default_rng(np.random.SeedSequence([seed, split])).uniform(
        -1, 1, size=(SIZES[split], 2))


def target(x, k, scale):
    osc, _ = screen.targets(x[:, 0])
    thermal, _ = screen.targets(x[:, 1])
    return osc[:, 0] + scale * thermal[:, 1 + KS.index(k)]


def fit(tri, m, x, y, v, z):
    t0 = time.monotonic()
    specs = [('B2', ())] * 2
    a, b = (np.column_stack([C.basis(u[:, j], m, specs[j]) for j in range(2)])
            for u in (x, v))
    coef, rank, cond = C.solve(a, y)
    base = C.Fit(C.rmse(b @ coef, z), coef, rank, cond, specs, m, 1)
    t1 = time.monotonic()
    ms = C.ms_fit(x, y, v, z, m, C.CANDIDATES)
    t2 = time.monotonic()
    # The pinned helper references M in its constructor and rank check.
    # The runner is serial; restore the earlier constant even on failure.
    prev = q.M
    try:
        q.M = m
        short, long = q.fit(tri, x, y, v, z)
    finally:
        q.M = prev
    t3 = time.monotonic()
    if long.val > short.val:
        raise ValueError('nested Tri297 slice is weaker on validation')
    ans = {}
    for method, state, elapsed in zip(METHODS, (base, ms, short, long),
                                      (t1-t0, t2-t1, t3-t2, t3-t2), strict=True):
        if state.rank != 2*m-1 or not np.isfinite([state.condition, state.val]).all():
            raise ValueError(f'invalid selected matrix: m={m}, {method}')
        row = dict(vars(state), coef=state.coef.tolist(), diagnostic_seconds=elapsed)
        ans[method] = row, predict(tri, method, row, v)
        if not math.isclose(C.rmse(ans[method][1], z), state.val, rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f'cannot replay selected state: m={m}, {method}')
    return ans


def predict(tri, method, row, x):
    fields = {k: row[k] for k in C.Fit.__dataclass_fields__}
    state = C.Fit(**dict(fields, coef=np.asarray(fields['coef'])))
    if method in ('tri81', 'tri297'):
        return q.predict(tri, state, x)
    return C.predict(state, x, 'ms', tri)
