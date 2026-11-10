# Architecture migration: `core` / `kan2` -> `minimal_kan.basis`

Phase 1a of the restructure (plan: one basis hierarchy). Status per symbol.

| Old symbol | New symbol | Status |
|---|---|---|
| `kan2.generating.{GeneratingFunction, Poly, Trig, Custom}` | `basis.generating.*` | moved; `kan2.generating` re-exports |
| `kan2.families.{Hyp, ExpPair, TExp, ExpTrig}` | `basis.generating.*` (code in `basis/_families.py`) | moved; re-export |
| `kan2._phi.ephi` | `basis._phi.ephi` | moved; re-export |
| `kan2.grids.*` | `basis.grid.*` | moved; re-export |
| `kan2.wronskian.*` | `basis.checks.*` | moved; re-export |
| `kan2.basis.MinimalSplineBasis` | `basis.MinimalSplineBasis` | moved; re-export. New: `sparse() -> (idx, vals)`, `dense()`, `to_dense`, `uniform()`, clamp accounting + RuntimeWarning > 1 % (as core) |
| `kan2.reference_mp.*` | `basis.reference.*` | moved; re-export |
| `core.generating_local.{LocalTrigGenerating, LocalHypGenerating, local_frame_phi}` | `basis.LocalTrig`, `basis.LocalHyp`, `basis.local_frame_phi` | copied into `basis` (same numerics); **core keeps its classes** (see below) |
| `core.generating_exp.{ExponentialGenerating, DampedTrigGenerating}` | `basis.ExpRates`, `basis.DampedTrig` | copied; **core keeps its classes** |
| `core.minimal_spline_basis.{GeneratingFunction, PolynomialGenerating, TrigonometricGenerating, HyperbolicGenerating}` | `basis.{GeneratingFunction, Poly, Trig, Hyp}` | **kept** (not yet wrappers) |
| `core.MinimalSplineBasis`, `BasisConfig`, `make_generating`, `gate` | `basis.MinimalSplineBasis` + `basis.checks` | **kept** |

Why core is not a wrapper yet. `core.MinimalSplineBasis` evaluates by the chain formulas
d_j, a_j^N, wj_left/center/right of the first paper; `basis.MinimalSplineBasis` by interval kernels.
Both give the same space, but values differ at rounding level (agreement test: <= 1e-12, not bitwise),
and the published tables (T-ML-11/12/13 via `reproduce_paper`) are byte-compared with stored copies.
Switching core to the kernel path is phase 1b: it needs the rerun-sample check (rel. 1e-6, same
verdicts) agreed in the plan, not byte identity. Core generating classes subclass core's own
`GeneratingFunction` (dtype argument, `dphi_ds`, gate checks by class name), so making them subclasses
of `basis.GeneratingFunction` is done together with that switch.
