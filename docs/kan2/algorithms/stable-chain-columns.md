# Stable chain columns (kan2, step 2) — status: draft (role 10), validation — role 12

## Interface
`MinimalSplineBasis.chain_columns()` now returns `(A, c)`: `A[k,i] = a_{k-2+i}` in the frame with
origin `c[k]` (= x_k for shift-invariant families, 0 for H_{p!=q} and CUSTOM); on I_k
`sum_i omega_{k-2+i}^{(d)}(t) A[k,i] = phi^{(d)}(t - c[k])`. The generator method
`chain_column(s0, g)` (s0 = x_{j+1} - c, g = h_{j+1}) builds one column; columns are defined up to a
nonzero factor, first component normalized to 1. The TODO with global phi(x_{j+1}) is removed.

## Forms (z = rate * g; no e^{+z} cancellation)
- Generic (B, T, ET): a_j = phi(s0) + (Q/Q') phi'(s0), Q = K_R(g) of I_{j+1} (local frame).
- TE(lam): a_j = (1, s0 + (1 - B(z))/lam, e^{-lam s0} B(z)), B(z) = z/(e^z - 1);
  computed as (1 - B(z))/lam = g z e^{-z}phi_2(z)/(1 - e^{-z}), e^{-lam s0}B(z) = z e^{-lam(s0+g)}/(1-e^{-z}).
  With s0 = -h_{k-1}, 0, h_k this is the form of memory `tE-pair-chain-columns-bernoulli-form`.
- EP(p,q), dq = q - p: a_j ∝ d(x_{j+1}) x d(x_{j+2}), normalized:
  a_j = (1, dq e^{-p s0}(1-e^{-qg}) / (q(1-e^{-dq g})), dq e^{-q s0 - dq g}(1-e^{-pg}) / (p(1-e^{-dq g}))).
  All factors are expm1 of nonpositive arguments; growth only through e^{-p s0} with s0 = -h_{k-1}.
- H(p=q=k): a_j = (1, sh(k m), ch(k m))/ch(kg/2), m = s0 + g/2.
- Reference: `src/minimal_kan/kan2/reference_mp.py` (definition formulas d_j, alpha_j, Cramer; dps 50 + 3*rate*h_max/ln10).

## Kernel fixes found by the reference (families.py, ExpPair)
- K_L' and K_R': the phi_1 form `u(q phi_1(-qu) - p phi_1(-pu))/dq` cancels 1/u - 1/u and loses the
  e^{-ph} tail (relative error 5e-8 of omega_{k-2} at ph = 20, 1.0 at ph = 50); replaced by
  -e^{-pu} expm1(-dq u)/dq and e^{pv-qh} expm1(dq v)/dq.
- K_L for p u >= 1: ((1-e^{-pu})/p - (1-e^{-qu})/q)/dq (the phi_2 form loses ~ p u digits).

## Verification (n = 10, h = 1/n, uniform and random_perturbed(seed=11); `tests/raw/stability-table.txt`)
Basis error = max|omega - ref| / max|ref|, deriv 0 and 1; columns = componentwise relative error vs mp.

| family | rate*h | basis d0 max | basis d1 max | columns max |
|---|---|---|---|---|
| TE | 0.1 … 50 | 4.8e-16 | 4.4e-15 (λh=50) | 5.0e-14 (λh=50) |
| EP (p=λ, q=2λ) | 0.1 … 50 | 6.7e-16 | 5.8e-16 | 3.3e-14 (λh=50) |
| ET (β/2, β) | 0.1 … 3 | 5.4e-15 | 4.8e-15 | 3.5e-14 |

Before the EP kernel fixes: basis d0 1.05e-14 at ph = 20, chain-reproduction 1.0 at ph = 50.

## Open
- `test_chain_reproduction[EP-10/20-*]` fails in the componentwise metric (2e-10 at ph = 20):
  omega_{k-1} = 1 - omega_k - omega_{k-2} near x_{k+1} has absolute (not relative) accuracy
  (omega_{k-1} = 2.1e-9, relative error 5e-8, `tests/raw/ep-repr-diag.txt`); the component
  e^{-pu} ~ e^{-ph} of phi is then reproduced only to absolute 1e-16. The max-norm basis error is
  ≤ 6.7e-16. Fix candidate: a direct formula for the middle piece of omega_{k-1}; decision — supervisor.
- `wronskian_bound` of EP underflows at (p+q) * hi > 745 (stability test uses check=False).
