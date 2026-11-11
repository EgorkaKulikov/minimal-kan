# tests/math — symbolic and numerical checks behind the theorems of new-kan2

These tests replace the draft scripts `experiments/kan2/scripts/proofs/*.py` (17 files). Each former
script printed facts used in the proofs of `sec4-special-theory.tex` (special systems, direction S) and
`sec6-qi-theory.tex` (quasi-interpolation, direction Q) of the new-kan2 manuscript; here every such
fact is an `assert`, and the recomputed report lines are compared number by number with the stored
outputs in `data/` (former `experiments/kan2/raw/proofs/`).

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
| `data/` | stored outputs of the former scripts (only those a test compares with) |

## Modules

| Module | Former scripts | Manuscript statement |
|---|---|---|
| `test_q_basis_selftest.py` | `q0_basis_selftest.py` | self-test of `_ref/q_common.py`: partition of unity, reproduction of φ by the chain a_j (thm:repr), C¹ gluing, ω_j(x_j)=ω_j(x_{j+3})=0, B vs explicit B-splines |
| `test_q_nodal_nonzero.py` | `q1a_n_new.py`, `q_check_n123.py` | lem:Q-nodal, condition eq:Q-nodal ω_{k-1}(x_k)≠0: sympy kernel identities, closed forms and limits; library vs independent formula on rough grids; u_k=w_k=1/2 on symmetric grids (H13 control) |
| `test_q_cheb_cell.py` | `q_cheb_cell.py` | premise of thm:Q-class(iv) and the remark after lem:Q-nodal: V_φ is Chebyshev on a cell (B, E, tE, H with \|p\|≤\|q\|, ET/T with βh<π); a third zero beyond the threshold |
| `test_q_qi_properties.py` | `q_check_a.py`, `q_check_a_part2.py`, `q_check_b.py` | thm:Q-class (i)–(iv), thm:Q-precond, prop. rem:Q-defect, cor:Q-penalty, cor:Q-bias |
| `test_q_theta_nondeg.py` | `qi_proj_nondeg.py` (sym/uni/num), `qi_proj_nondeg_r1.py` | thm:Q-class(v) and rem:Q-classic: det Ω_j, det Ω̂_k for B in closed form, sign change at βh=π, determinants on Shishkin/geometric/random grids, Wronskians, T_γ = ET(0,γ) |
| `test_s_special.py` | `s_check_a.py`, `s_check_a2.py`, `s_check_a3.py`, `s_check_b.py`, `s_check_b2.py` | thm:S-exist, thm:S-ident, thm:S-detune, eq:S-coef; S3 (collocation inside the space), S6-a (products in two layers); red-team R1–R7 |

`q_common.py` and `s_core.py` are the two library-free references (17 = 15 scripts + 2 references).
The library is imported only as `minimal_kan.basis` and `minimal_kan.fit` (`minimal_kan.kan2` is not used).

## Notes on the conversion

- Slow (`@pytest.mark.slow`): rough-grid sweeps (q1a part B, q_cheb_cell full run, random connected
  configurations, theta determinants on special/random grids), the ET boundary search, S3-a sweeps and
  the s_check_b red-team (mpmath 60–450 digits).
- Masked in the line comparison (asserted separately instead): pure rounding values of an exact case
  (`d(v_200)` of the diverging interp run, `ord_out` of the exact TE f=1 rows), the exactly degenerate
  `βh/π = 1` sweep lines (det ~ 1e-16), and the diverging GD norms (compared to the order of magnitude).
- `E(-2,5)` in `qi_proj_nondeg_r1.py` was never checked (the library rejects p<0, see the note at the
  end of `data/qi_proj_nondeg_r1.txt`); the test asserts the rejection and does not claim the case.
- `s_check_a2.py` / `s_check_a3.py` had no output file of their own; their stdout is stored at the end of
  `data/s_check_a.txt` and is compared from there.
