# Stable chain columns

The chain columns a_j reproduce the generating space: on I_k, sum_i omega_{k-2+i} a_{k-2+i} = phi. They
are computed without cancellation of large exponentials; the formulas below are those of
`src/minimal_kan/basis/generating.py` and `_families.py`.

## Interface
`MinimalSplineBasis.chain_columns()` now returns `(A, c)`: `A[k,i] = a_{k-2+i}` in the frame with
origin `c[k]` (= x_k for shift-invariant families, 0 for H_{p!=q} and CUSTOM); on I_k
`sum_i omega_{k-2+i}^{(d)}(t) A[k,i] = phi^{(d)}(t - c[k])`. The generator method
`chain_column(s0, g)` (s0 = x_{j+1} - c, g = h_{j+1}) builds one column; columns are defined up to a
nonzero factor, first component normalized to 1.

## Forms (z = rate * g; no e^{+z} cancellation)
- Generic (B, T, ET): a_j = phi(s0) + (Q/Q') phi'(s0), Q = K_R(g) of I_{j+1} (local frame).
- TE(lam): a_j = (1, s0 + (1 - B(z))/lam, e^{-lam s0} B(z)), B(z) = z/(e^z - 1);
  computed as (1 - B(z))/lam = g z e^{-z}phi_2(z)/(1 - e^{-z}), e^{-lam s0}B(z) = z e^{-lam(s0+g)}/(1-e^{-z}).
- EP(p,q), dq = q - p: a_j ∝ d(x_{j+1}) x d(x_{j+2}), normalized:
  a_j = (1, dq e^{-p s0}(1-e^{-qg}) / (q(1-e^{-dq g})), dq e^{-q s0 - dq g}(1-e^{-pg}) / (p(1-e^{-dq g}))).
  All factors are expm1 of nonpositive arguments; growth only through e^{-p s0} with s0 = -h_{k-1}.
- H(p=q=k): a_j = (1, sh(k m), ch(k m))/ch(kg/2), m = s0 + g/2.
- Reference: `minimal_kan.basis.reference` (definition formulas d_j, alpha_j, Cramer; dps 50 + 3*rate*h_max/ln10).

## Overflow-free kernels of EP (`_families.py`)
- K_L' and K_R': the phi_1 form `u(q phi_1(-qu) - p phi_1(-pu))/dq` cancels 1/u - 1/u and loses the
  e^{-ph} tail (relative error 5e-8 of omega_{k-2} at ph = 20, 1.0 at ph = 50); the code uses
  -e^{-pu} expm1(-dq u)/dq and e^{pv-qh} expm1(dq v)/dq.
- K_L for p u >= 1: ((1-e^{-pu})/p - (1-e^{-qu})/q)/dq (the phi_2 form loses ~ p u digits).
