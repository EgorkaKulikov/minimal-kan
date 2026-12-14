"""Bounded SLSQP adapter for the unchanged alternating-space schedule."""
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

LIMIT = .99
ATOL = 1e-12
CAP = 1000


class EvaluationCap(RuntimeError):
    """The next new joint objective and gradient evaluation would exceed the cap."""


def sync_jsonl(path, row):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def sums(h, width):
    edges = h.reshape(2, 2, width)
    return (edges[:, 0, :, None] + edges[:, 1, None, :]).reshape(2, width * width)


def output_block(ev, i, x, deriv):
    left, right = x < -1., x > 1.
    exterior = left | right
    if not exterior.any():
        return ev(i, x, deriv)
    block = np.empty((x.size, ev(i, np.array([0.])).shape[1]))
    if (~exterior).any():
        block[~exterior] = ev(i, x[~exterior], deriv)
    for mask, end in ((left, -1.), (right, 1.)):
        if mask.any():
            point = np.array([end])
            slope = ev(i, point, 1)[0]
            block[mask] = slope if deriv else ev(i, point)[0] + (x[mask] - end)[:, None] * slope
    return block


class SeriesFit:
    def __init__(self, out, U, width, sample_count, rho, S, yt, yv,
                 design, hidden, linear_fit, outmat, rmse, init, xt, xv, check_time):
        self.out, self.U, self.width = Path(out), U, width
        self.n, self.rr, self.S = sample_count, sample_count * rho, S
        self.yt, self.yv, self.xt, self.xv = yt, yv, xt, xv
        self.design, self.hidden, self.linear_fit = design, hidden, linear_fit
        self.outmat, self.rmse, self.init, self.check_time = outmat, rmse, init, check_time
        edged = U.reshape(2, 2, width, -1)
        self.C = (edged[:, 0, :, None] + edged[:, 1, None, :]).reshape(2 * width**2, U.shape[1])
        self.dg = np.vstack((-self.C, self.C))
        self.dtype = np.dtype([('theta', '<f8', (U.shape[1],)), ('c', '<f8', (2 * width,)),
                               ('F', '<f8'), ('rmse', '<f8'), ('feasible', '?')])
        self.offsets = [0]

    def __call__(self, pair, alpha, start_label, spaces=(0, 0, 0, 0), raw0=None):
        self.check_time()
        fit_id, w = len(self.offsets) - 1, self.width
        D, Dv = self.design(self.xt, spaces), self.design(self.xv, spaces)
        v = (self.U @ (self.init(alpha) if raw0 is None else raw0)).reshape(2, 2 * w)
        radii = np.max(np.abs(sums(v, w)), axis=1)
        scales = np.ones(2)
        mask = radii > LIMIT - 1e-6
        scales[mask] = (LIMIT - 1e-6) / radii[mask]
        theta0 = self.U.T @ (v * scales[:, None]).ravel()
        if np.max(np.abs(self.C @ theta0)) > LIMIT - 5e-7:
            raise RuntimeError('initial retreat did not produce the required slack')
        records, cached, best = [], None, None
        selected_index = None
        extensions = 0

        def calc(theta):
            nonlocal cached, best, selected_index, extensions
            self.check_time()
            if cached is not None and np.array_equal(theta, cached[0]):
                return cached[1:]
            if len(records) >= CAP:
                raise EvaluationCap('1000 joint evaluations reached')
            h = self.U @ theta
            direct = sums(h, w).ravel()
            linear = self.C @ theta
            gauge = np.diff(h.reshape(2, 2, w).sum(axis=2), axis=1)
            if (not np.isfinite(h).all() or np.max(np.abs(direct - linear)) > ATOL
                    or np.max(np.abs(gauge)) > ATOL):
                raise RuntimeError('non-finite point or inconsistent range/gauge')
            feasible = bool(max(np.max(np.abs(direct)), np.max(np.abs(linear))) <= LIMIT + ATOL)
            z = self.hidden(D, h)
            if not np.isfinite(z).all():
                raise RuntimeError('non-finite hidden coordinates')
            extensions += int(np.any(np.abs(z) > 1.))
            A, _, _, c, _, r = self.linear_fit(h, pair, D)
            sh = self.S @ h
            value = float((r @ r + sh @ sh + self.rr * (theta @ theta)) / 2.)
            dB = self.outmat(z, pair, 1)
            reduced = np.concatenate([
                D[q].T @ (r[:self.n] * (dB[:, q*w:(q+1)*w] @ c[q*w:(q+1)*w]))
                for q in range(2)
            ])
            grad = self.U.T @ (reduced + self.S.T @ sh) + self.rr * theta
            val = math.nan
            if feasible:
                zv = self.hidden(Dv, h)
                if (not np.isfinite(zv).all()
                        or max(np.max(np.abs(z)), np.max(np.abs(zv))) > LIMIT + ATOL):
                    raise RuntimeError('feasible coefficients yielded invalid coordinates')
                val = self.rmse(self.yv, self.outmat(zv, pair) @ c)
                if not math.isfinite(val):
                    raise RuntimeError('non-finite validation loss')
                if best is None or val < best['val']:
                    selected_index = len(records)
                    best = dict(fit_id=fit_id, pair=list(pair), spaces=list(spaces), h=h.tolist(), c=c.tolist(),
                                val=val, train=self.rmse(self.yt, A[:self.n] @ c), eval=len(records) + 1,
                                start=start_label, alpha=alpha, bound=float(np.max(np.abs(direct))))
            if not math.isfinite(value) or not np.isfinite(c).all() or not np.isfinite(grad).all():
                raise RuntimeError('non-finite objective, coefficients or gradient')
            records.append((theta.copy(), c.copy(), value, val, feasible))
            cached = (theta.copy(), value, grad)
            return value, grad

        def slacks(theta):
            self.check_time()
            s = self.C @ theta
            if not np.isfinite(s).all():
                raise RuntimeError('non-finite constraint request')
            return np.r_[LIMIT - s, LIMIT + s]

        def constraint_jac(theta):
            self.check_time()
            return self.dg

        def persist():
            if records:
                with (self.out / 'probe-prefix.bin').open('ab') as stream:
                    np.asarray(records, dtype=self.dtype).tofile(stream)
                    stream.flush()
                    os.fsync(stream.fileno())

        state = None
        try:
            state = minimize(calc, theta0, method='SLSQP', jac=True, bounds=None,
                             constraints={'type': 'ineq', 'fun': slacks, 'jac': constraint_jac},
                             options={'ftol': 1e-12, 'maxiter': CAP})
        except EvaluationCap:
            status = 'evaluation_cap'
        except Exception as exc:
            persist()
            sync_jsonl(self.out / 'fit-prefix.jsonl', dict(fit_id=fit_id, complete=False,
                       start=start_label, offset=self.offsets[-1], processed=len(records), reason=repr(exc)))
            raise
        else:
            status = int(state.status)
        persist()
        if best is None or status not in (0, 8, 9, 'evaluation_cap'):
            sync_jsonl(self.out / 'fit-prefix.jsonl', dict(fit_id=fit_id, complete=False,
                       start=start_label, offset=self.offsets[-1], processed=len(records), status=status))
            raise RuntimeError(f'no valid result for fit {fit_id}: status={status}')
        end = self.offsets[-1] + len(records)
        best.update(nfev=len(records), njev=None if state is None else int(state.njev),
                    nit=None if state is None else int(state.nit), calls=len(records),
                    jcalls=None if state is None else int(state.njev), termination=status,
                    solver_nfev=None if state is None else int(state.nfev),
                    jac_error=None, extension_probes=extensions, selected_probe=selected_index)
        sync_jsonl(self.out / 'fit-prefix.jsonl', dict(fit_id=fit_id, complete=True,
                   offset=self.offsets[-1], end=end, candidate=best))
        self.offsets.append(end)
        self.check_time()
        return best

    def save(self):
        if len(self.offsets) != 194:
            raise RuntimeError(f'expected 193 fits, found {len(self.offsets) - 1}')
        source = self.out / 'probe-prefix.bin'
        if source.stat().st_size != self.offsets[-1] * self.dtype.itemsize:
            raise RuntimeError('inconsistent journal length')
        data = np.memmap(source, dtype=self.dtype, mode='r', shape=(self.offsets[-1],))
        with (self.out / 'trace.npz').open('xb') as stream:
            np.savez(stream, offsets=np.asarray(self.offsets), U=self.U, C=self.C,
                     **{name: data[name] for name in self.dtype.names})
            stream.flush()
            os.fsync(stream.fileno())
        self.check_time()
        return self.offsets[-1]
