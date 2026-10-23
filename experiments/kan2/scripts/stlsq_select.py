"""A-22: validated threshold for STLSQ (ES2 baseline, plans/experiment-plan-ES2.md).

Columns of D are already scaled to unit l2 norm (es2_stlsq.stlsq). c_hat = ridge LSQ on D
(same alpha as the sweeps; smoke v1: plain min-norm LSQ gives max|c_hat| ~1e5-1e9 on the
near-collinear dictionary, every tau exceeds all ridge coefficients, empty model); thresholds tau = logspace(-4, 0, NTAU) * max|c_hat|; for each tau
STLSQ starting from c_hat until the support is stable (<= ITER sweeps), ridge ALPHA on the
sweeps, at most `cap` = K_fit-1 active terms (largest |xi|), final unregularized refit on
the support. Choice: among tau with validation error <= TOL*min, the sparsest model
(tie: smaller validation error).
"""
import numpy as np

NTAU, TLO, TOL, ITER = 13, 1e-4, 1.05, 20
FLOOR = 1e-10  # A-23: absolute floor on the validation error (round-off level)


def ridge(D, y, alpha):
    k = D.shape[1]
    A = np.vstack([D, np.sqrt(alpha) * np.eye(k)])
    return np.linalg.lstsq(A, np.concatenate([y, np.zeros(k)]), rcond=None)[0]


def sweep(D, y, tau, cap, c0, alpha):
    """STLSQ at threshold tau from c0; returns (xi, cap_triggered, sweeps)."""
    n, xi, und, prev, it = D.shape[1], c0.copy(), False, None, 0
    for it in range(1, ITER + 1):
        big = np.abs(xi) >= tau
        if big.sum() > cap:
            und, big = True, np.isin(np.arange(n), np.argsort(-np.abs(xi))[:cap])
        if prev is not None and np.array_equal(big, prev):
            break                                   # support stable: xi is its refit
        prev, xi = big, np.zeros(n)
        if not big.any():
            break
        xi[big] = ridge(D[:, big], y, alpha)
    big = xi != 0
    if big.any():
        xi[big] = np.linalg.lstsq(D[:, big], y, rcond=None)[0]
    return xi, und, it


def select(D, y, Dv, yv, cap, err, alpha):
    """Returns (xi, tau_sel, val_err, cap_triggered, info)."""
    c0 = ridge(D, y, alpha)
    cmax = max(float(np.abs(c0).max()), 1e-300)
    res = []
    for r in np.logspace(np.log10(TLO), 0, NTAU):
        xi, und, it = sweep(D, y, r * cmax, cap, c0, alpha)
        res.append((float(err(Dv @ xi, yv)), int(np.count_nonzero(xi)), float(r), xi, und, it))
    emin = np.nanmin([q[0] for q in res])
    ok = [q for q in res if q[0] <= TOL * emin + FLOOR] or res
    e, nt, r, xi, und, it = min(ok, key=lambda q: (q[1], q[0]))
    info = dict(tau_rel=r, c_max=cmax, n_tau_ok=len(ok), sweeps=it,
                path=[[q[2], q[1], q[0]] for q in res])     # [tau_rel, n_terms, val_err]
    return xi, r * cmax, e, und, info
