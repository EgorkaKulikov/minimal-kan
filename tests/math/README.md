# tests/math — symbolic and numerical checks behind the theorems

Checks of the facts used in the proofs of the theory of special generating systems (direction S) and of
quasi-interpolation (direction Q): every fact is an `assert`, and the recomputed report lines are compared
number by number with the stored outputs in `data/`. Independent reference implementations are in `_ref/`.

```bash
python -m pytest -q tests/math              # fast part, ~30 s
python -m pytest -q tests/math -m slow      # sweeps, red-team at 40..450 digits, ~30 s
```

Needs `sympy` (extra `bench`/`paper`) and `mpmath` (base dependency).

## Layout

| Path | Content |
|---|---|
| `_ref/q_common.py` | independent quadratic minimal-spline basis by thm:repr (ia), float / mpmath / Fraction; not the library |
| `_ref/s_core.py` | independent mpmath reference by the global formulas eq:aN / thm:repr; not the library |
| `_stored.py` | comparison of recomputed report lines with `data/*.txt` (integers exactly, floats to the last printed digit) |
| `data/` | stored report lines the tests compare with |

## Modules

| Module | Statement |
|---|---|
| `test_q_basis_selftest.py` | self-test of `_ref/q_common.py`: partition of unity, reproduction of φ by the chain a_j (thm:repr), C¹ gluing, ω_j(x_j)=ω_j(x_{j+3})=0, B vs explicit B-splines |
| `test_q_nodal_nonzero.py` | lem:Q-nodal, condition eq:Q-nodal ω_{k-1}(x_k)≠0: sympy kernel identities, closed forms and limits; library vs independent formula on rough grids; u_k=w_k=1/2 on symmetric grids (H13 control) |
| `test_q_cheb_cell.py` | premise of thm:Q-class(iv) and the remark after lem:Q-nodal: V_φ is Chebyshev on a cell (B, E, tE, H with \|p\|≤\|q\|, ET/T with βh<π); a third zero beyond the threshold |
| `test_q_qi_properties.py` | thm:Q-class (i)–(iv), thm:Q-precond, prop. rem:Q-defect, cor:Q-penalty, cor:Q-bias |
| `test_q_theta_nondeg.py` | thm:Q-class(v) and rem:Q-classic: det Ω_j, det Ω̂_k for B in closed form, sign change at βh=π, determinants on Shishkin/geometric/random grids, Wronskians, T_γ = ET(0,γ) |
| `test_s_special.py` | thm:S-exist, thm:S-ident, thm:S-detune, eq:S-coef; S3 (collocation inside the space), S6-a (products in two layers); red-team R1–R7 |

The library is imported only as `minimal_kan.basis` and `minimal_kan.fit`.

## Notes

- Slow (`@pytest.mark.slow`): rough-grid sweeps (nodal values, the full Chebyshev-cell scan, random connected
  configurations, theta determinants on special/random grids), the ET boundary search, S3-a sweeps and
  the red-team of the S checks (mpmath 60–450 digits).
- Masked in the line comparison (asserted separately instead): pure rounding values of an exact case
  (`d(v_200)` of the diverging interp run, `ord_out` of the exact TE f=1 rows), the exactly degenerate
  `βh/π = 1` sweep lines (det ~ 1e-16), and the diverging GD norms (compared to the order of magnitude).
- The case `E(-2,5)` is outside the library (it rejects p<0); the test asserts the rejection and does not
  claim the case.
- The lines of the S3 sweeps are stored at the end of `data/s_check_a.txt`.
