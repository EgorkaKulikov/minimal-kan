# Mathematics of the basis

This page summarises what the code implements. Proofs are in the companion paper of the authors;
admissible parameter ranges are the ones checked by the test suite.

## Minimal splines of order m

Here order means polynomial degree. Let φ = (1, φ₁, …, φₘ) have a nonvanishing
Wronskian det[φ⁽ʳ⁾] for r = 0,…,m. At knot xᵢ take the signed maximal minors dᵢ
of the matrix of derivatives of orders 0,…,m−1. Thus dᵢ annihilates each of those
derivatives. Define aⱼ by first coordinate one and dᵢ · aⱼ = 0 for i = j+1,…,j+m.
These systems and every consecutive block of m+1 chain vectors must be nonsingular.

On interval k expand φ(t) = Σ aⱼ ωⱼ(t) for j = k−m,…,k. Taking first coordinates
gives partition of unity. Each component of φ is reproduced by the corresponding
coordinates of the chain. At a shared knot the m common vectors span the hyperplane
orthogonal to dᵢ, so derivatives through m−1 agree by uniqueness in that space.
An edge function supported on at most m consecutive intervals would have to vanish
on the first interval by the same independence of consecutive knot normals, then
on each remaining interval. The minimal support is therefore m+1 intervals before
restriction to the domain. The restricted basis has n+m functions.

For monomials the r-th coordinate of aⱼ equals the elementary symmetric polynomial
of degree r in the m interior knots divided by binom(m,r). Subtracting the local
origin from those knots gives the coordinates for shifted monomials.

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

Classes of `minimal_kan.basis`:

| Family | `phi` | Shape parameter | Class |
|---|---|---|---|
| B (P) | `(1, t, t^2)` — quadratic B-splines | — | `Poly` |
| T | `(1, sin(gamma t), cos(gamma t))` | `gamma > 0` | `Trig`, `LocalTrig` |
| H | `(1, sinh(p t), cosh(q t))`, `q >= p > 0` | `p, q` (`kappa = p = q`) | `Hyp`, `LocalHyp` |
| EP | `(1, e^{-p t}, e^{-q t})` or span`{1, e^{l1 t}, e^{l2 t}}` | `0 < p < q`; `l1 != l2`, both nonzero | `ExpPair`, `ExpRates` |
| ET | `(1, e^{-mu t} cos(gamma t), e^{-mu t} sin(gamma t))` | `mu >= 0`, `gamma > 0` | `ExpTrig`, `DampedTrig` |
| TE | `(1, t, e^{-lambda t})` | `lambda` | `TExp` |
| Custom | user-defined `rho, sigma` with derivatives | — | `Custom` |

The basis depends on the shape parameter only through the dimensionless product `lambda*h`
(`gamma*h`, `kappa*h`, ...). `LocalTrig` and `LocalHyp` span the same spaces as `Trig` and `Hyp(kappa,
kappa)` in the frames `(1, s(gu)/g, 2 s^2(gu/2)/g^2)` (`s = sin`, `sinh`), which stay accurate as
`lambda*h -> 0`; `nn.make_generating` uses them for the families T and H.

## Admissible shape parameters

Every `MinimalSplineBasis` checks the Wronskian on the extended grid (analytically for the built-in
families, numerically for `Custom`) and the degenerate steps of the chain; a rejected configuration raises
`ValueError` (`check=False` skips the check).

* T: `Trig` and `LocalTrig` require `gamma*h_max <= 2*pi - 0.05` and reject local rank loss
  at `gamma*h = pi` on any cell.
  Accuracy against the mpmath reference `<= 1e-12` is tested for `Trig` at `gamma*h` = `1e-4`, `1`, `5` and for
  `LocalTrig` at `1e-6`, `1e-2`, `3` (`tests/library/basis/test_basis_package.py`).
* H, `p = q = kappa`: `Hyp` is tested at `kappa*h` = `1e-3`, `10`, `100`; `LocalHyp` is meant for small
  `kappa*h` (tested at `1e-6` and `1`) and is rejected by the Wronskian check from about `kappa*h = 4`.
* H, `p < q`: tested at `q*h` = `1e-3`, `5`, `50`.
* EP, TE, ET: overflow-free kernels in local coordinates
  ([algorithms/stable-chain-columns.md](algorithms/stable-chain-columns.md)); tested against mpmath in the same
  module.

## Grid refinement

For a fixed generating function and nested grids the spline spaces are nested: every minimal spline
on a coarse grid is a minimal spline on a refined grid, with explicit calibration (refinement)
relations for the coefficients (Yu. K. Dem'yanovich, *Matem. modelirovanie* 18(10), 2006, Theorem 4;
arbitrary refinement: *Doklady RAN* 401(4), 2005, Theorem 5). `minimal_kan.fit.refine` (and
`nn.KANLinear.refine`) use this: on a nested grid every edge function is kept exactly (residual at rounding
level, `tests/library/fit/test_fit_refine_shape.py`); a non-nested grid or a different generating space is
rejected.

The computation of the basis, the quasi-interpolation operators and the layer:
[algorithms/basis-algorithm.md](algorithms/basis-algorithm.md),
[algorithms/stable-chain-columns.md](algorithms/stable-chain-columns.md).
