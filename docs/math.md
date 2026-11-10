# Mathematics of the basis

This page summarises what the code implements. Proofs are in the companion paper of the authors;
admissible parameter ranges are the ones checked by the test suite.

## Quadratic minimal splines

Let `a = x_0 < x_1 < ... < x_n = b` be a grid (outer steps `h_{-1} = h_0`, `h_n = h_{n-1}`) and let
`phi = (1, rho, sigma)` be a generating vector function with nonzero Wronskian on the extended grid.
The minimal-spline basis `omega_j`, `j = -2, ..., n-1`, consists of `n + 2` functions such that

* on every cell `[x_k, x_{k+1}]` each `omega_j` lies in `span{1, rho, sigma}` (the *generating space*);
* `omega_j` is `C^1` and its support is three cells `[x_j, x_{j+3}]`, so at any point exactly three
  basis functions are nonzero;
* the basis reproduces the generating space: every `u` in `span{1, rho, sigma}` is a combination of
  `omega_j`; in particular `sum_j omega_j = 1` (partition of unity).

An edge of a KAN layer is `g(t) = sum_j c_j omega_j(t)` (plus an optional SiLU residual term).

## Generating spaces

| Family | `phi` | Shape parameter | Where |
|---|---|---|---|
| B (P) | `(1, t, t^2)` — quadratic B-splines | — | core, kan2 (`Poly`) |
| T | `(1, sin(gamma t), cos(gamma t))` | `gamma > 0` | core, kan2 (`Trig`) |
| H | `(1, sinh(p t), cosh(q t))`, `q >= p > 0` | `p, q` (`kappa = p = q`) | core, kan2 (`Hyp`) |
| EP | `(1, e^{l1 t}, e^{l2 t})` | `l1 != l2`, both nonzero | core, kan2 (`ExpPair`) |
| ET | `(1, e^{-mu t} cos(gamma t), e^{-mu t} sin(gamma t))` | `mu`, `gamma > 0` | core, kan2 (`ExpTrig`) |
| TExp | `(1, t, e^{-lambda t})` | `lambda` | kan2 |
| Custom | user-defined `rho, sigma` with derivatives | — | kan2 (`Custom`) |

The basis depends on the shape parameter only through the dimensionless product `lambda*h`
(`gamma*h`, `kappa*h`, ...).

## Admissible shape parameters

`minimal_kan.core` (uniform grid; details in [library.md](library.md)):

* T: the basis degenerates at `gamma*h = 2*pi*m`; at `gamma*h = pi*m` (odd `m`) the limit is regular
  but the computation is 0/0 in floating point, and `run_gate` rejects it. The working range of
  shape estimation is `gamma*h` in `[1e-2, 3]`. Default frames are well conditioned down to
  `lambda*h = 1e-6`.
* H with `p = q = kappa`: supported up to `kappa*h = 6` (`ValueError` above); `run_gate` rejects
  from about 5.

`minimal_kan.kan2` (arbitrary grids; details in [kan2.md](kan2.md)):

* `Trig`: `gamma*h_max <= 2*pi - 0.05`; accuracy `<= 1e-12` against the mpmath reference for
  `gamma*h` in `[1e-6, 2*pi - 0.1]`.
* `Hyp`, `p = q`: accurate (`<= 1e-14`) up to `kappa*h = 100` (tested).
* `Hyp`, `p < q`: accurate up to `q*h = 50` (tested), no overflow for `q*|x| > 700`.

## Grid refinement

For a fixed generating function and nested grids the spline spaces are nested: every minimal spline
on a coarse grid is a minimal spline on a refined grid, with explicit calibration (refinement)
relations for the coefficients (Yu. K. Dem'yanovich, *Matem. modelirovanie* 18(10), 2006, Theorem 4;
arbitrary refinement: *Doklady RAN* 401(4), 2005, Theorem 5). `minimal_kan.core.KANLinear.refine`
uses this: refining a uniform grid by an integer factor keeps every edge function exactly (residual
at rounding level, `tests/core/test_kanlinear_refine.py`); a non-nested grid is rejected.
