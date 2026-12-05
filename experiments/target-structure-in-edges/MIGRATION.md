# Migration of EC3 + EC3x + EX3 (= EC3y) -> experiments/target-structure-in-edges

> Translation note: Russian passages and quotations from the original migration record are rendered in English. Cyrillic rule sublabels are transliterated (a, b, v, g, d); experiment IDs, numeric values, and formulas are retained.
Former source: `experiments/kan2/scripts/{run_ec3.py, ec3_common.py, ec3_io.py, ec3_nets.py, ec3_sep_extended.py,
summarize_ec3.py, ex3_extended.py, ex3_ext_lib.py, ex3_rule.py}` (+ `es5_models.py`, `es5_train.py`,
`es5_problems.py`); raw `experiments/kan2/raw/{EC3-*.json, EC3x-*.json, EC3x-*.npz, ec3-val/}` (read in place).
Suite `minimal_kan_bench.suites.edge_structure_e` (nets and training reused from `pde_e._models` / `_train`).

## Criterion 1: analysis of the stored raw data
`mkbench analyse` on the 572 stored records (372 EC3 = 37 parts + 40 EC3x + 160 EX3; the 200 EC3x/EX3 records carry
their first-layer edge arrays from the former `.npz`) reproduces BYTE FOR BYTE (`cmp`, `compare_tables` = []):
`EC3-summary.txt`, `EC3-sep-extended.txt`, `EX3-extended.txt`, `EX3-extended.json`, and the `## EX3 H-EC3y` section of
`EX-summary.txt` (`results/tables/EX-summary-EX3.txt` is a verbatim substring). Verdicts: H-EC3a [E<=1e-3] testable
2/6, fails 2, holds 0; H-EC3b [E<=1e-3] no testable cell (0/12); secondary E<=1e-2: H-EC3a 6/6 fail, H-EC3b refuted
(10 testable, WIN 0); H-EC3y REFUTED (3 testable cells comp [2,4,1] theta*/+-0.05); "E vs EC3-*.json: equal 160".
The header line of EC3-summary.txt (log parts 37, rc!=0 []) comes from the former batch log, which is not in this
repository: it is given in `analysis.yaml` (`former_log`).

## Criterion 2: resample
New suite, two processes (~12 min wall each) + 8 [2,1] LSQ cells; 120 records compared field by field with the stored ones
(all metrics incl. D_by_S, D_floor_by_S, interval2 and the 4x2x201 / 2x2x201 edge arrays; t_sec ignored).
Every table row of EC3-summary.txt / EX3-extended.txt / EC3-sep-extended.txt has at least one recomputed seed;
the verdict cells are recomputed with ALL seeds (H-EC3a sep/221/spec+-0.05 and H-EC3b sep/221: the same nets as
EC3x, 40/40; H-EC3y REFUTES cells comp/241/spec, +-0.05: 30/30 + comp/241/B seed 3).

| run / group | cells | records | beyond | max_rel |
|---|---|---|---|---|
| EC3x sep [2,2,1] spec, +-0.05, B (all seeds; = EC3 sep/221 nets) | 4 | 40 | 0 | 0 |
| EX3 comp [2,4,1] spec, +-0.05 (all seeds), B (seed 3) | 4 | 31 | 0 | 0 |
| EX3 comp [2,2,1] / sepE [2,2,1] / sepE [2,4,1] (seed 3) | 12 | 12 | 0 | 0 |
| EC3 sep [2,4,1] spec, +-0.05, B | 4 | 4 | 0 | 0 |
| EC3 oracle (sepE, comp) | 2 | 2 | 0 | 0 |
| EC3 init spec-i (all 6) and lsq21 [2,1] (all 16) | 22 | 22 | 0 | 0 |
| EC3 competitors CB3 / CHEB / RBF x sep, sepE, comp (seed 3) | 9 | 9 | 9 | 1 |

111 of 120 records are equal to the stored ones EXACTLY (max rel 0, every field and every edge value; 41 values
below 1e-12 among them -- D / E of the exact representations, rule 3a: equal anyway). The 9 competitor records
(EdgeKANLayer = former BasisKANLayer, cubic B / Chebyshev / Gaussian RBF first layer) differ after training:
initial weights bit-identical to the former code (per-input draw order), forward max abs 5.6e-17, first gradient
max rel 2.8e-16 (`EdgeKANLayer` sums the inputs in one einsum); E differs by rel 1.2e-5 ... 0.23 after 3000 Adam +
25 LBFGS steps -- rule 3g below: chaotic.

## The 160 bit-reproduced nets of the manuscript (new-kan2, appendix A)
Claim (`manuscript.tex`, app. A): "For targets e^{-(f+g)} and sin(f+g), repeating the edge-structure experiment
reproduced the test errors of all 160 trained networks bitwise". In the former code this holds: the EX3 rerun of
sepE / comp x [2,2,1], [2,4,1] x {theta*, +-0.05, B} x seeds 1-10 reproduces E of `EC3-*.json` for 160/160 nets
(`EX3-extended.txt`: «E vs EC3-*.json: equal 160, differ 0»; checked again here on the stored records; the same holds
for the 40 EC3x sep [2,2,1] nets, which also equal their EC3 records in E, D, D_2).
New code (sample): 43 of the 160 nets recomputed -- all 30 of comp [2,4,1] theta*/+-0.05 (the cells on which H-EC3y
REFUTED rests), comp [2,4,1] B seed 3 and one seed (3) of each of the other 12 cells; plus 4 EC3 sep [2,4,1] nets
and the 40 EC3x nets. All of them equal the stored records bit for bit (E and every other field, edge arrays
included). Reason: these nets use only quadratic minimal-spline layers (Trig, TExp, Poly) -- no T/H frames
(rule 3v not triggered: stable=True/False does not touch Trig/TExp/Poly), and the port of KANLayer2 is the same
arithmetic; on this platform (macOS arm64, torch 2.13, 2 threads) the reproduction is bitwise. Only the competitor
first layers (CB3 / CHEB / RBF; not among the 160) move, by trajectory chaos (rule 3g).
So the statement remains TRUE for the 160 nets on the reference platform; it is a statement about the platform
(CI on Linux x86 is not expected to be bitwise -- the test of the quick resample is marked reference_platform).

## Rules applied
- 3a: 41 values below 1e-12 in the recomputed exact records (D / E / q of exact [2,1] LSQ and S6-a starts) -- equal exactly.
- 3b: reported quantities = E, D, q, D_2, D_init medians and the verdict counts; secondary loss_final (9 competitor records) listed, not compared.
- 3g: 9 competitor records (CB3, CHEB, RBF x sep, sepE, comp, seed 3): the former code (tag pre-arch-2026-11) reproduces the stored E exactly; weights x(1+eps) for all six eps shift E by 6.7e-5 ... 0.28; the port shift is at most 1.2x the maximum perturbation shift for every job (largest: sep/CHEB 0.226 vs 0.191): verdict chaotic (table below).
- Verdict / table stability with the 9 resampled competitor records substituted: H-EC3a/b (main and secondary) and H-EC3y unchanged; EX3-extended.txt / .json unchanged; EC3-summary.txt changes only in control columns of two control rows (sep/221/RBF medD(all) 3.72e-01 -> 3.48e-01; sepE/221/RBF med D_2(ok2) 6.58e-02 -> 7.04e-02) and EC3-sep-extended.txt in one oor_frac line (sep_221_CHEB 0.795 -> 0.799) -- controls «no verdict», not cited in the manuscript.
- 3, 3v: not triggered (no rank-deficient reported cell; no T/H frames).
- Not recomputed (budget <=30 min): other seeds of the competitor, oracle, sep/sepE [2,4,1] and EX3 sepE/comp [2,2,1] cells; they use the same code paths as recomputed cells (minimal-spline nets: exact; competitors: chaotic).

## Historical record (not runnable)
`ex3_extended.py --probe` and `ex3_probe.py`, `ex3_filter_calib.py`, `ex3_families.py`, `ex3_seed_count.py` read or write
`raw/probe/` (EC3x-EXprobe_*, EX3-probe.txt, EX3-filter-calib.txt, EX3-seed-count.txt, EX3-identities.txt), absent from
this repository (copy: Scientific Agents `papers/new-kan2/experiments/raw/probe/`). The EX-p6 prognosis and the
calibration line references (L2-L27) refer to those files; they are kept as the protocol text (PROTOCOL.md), not
migrated as code. The batch log `raw/logs/ec-all.log` (header of EC3-summary.txt) is likewise not in the repository.

## Sensitivity check (rule 3g)
Former code with initial weights x(1+eps), eps in {2.22e-16, -2.22e-16, 8.88e-16, -8.88e-16, 3.55e-15, -3.55e-15}; chaotic if the port shift is at most 10x the maximum shift over all eps.
| job | stored | old | new | rel_perturbation_min | rel_perturbation | rel_port |
|---|---|---|---|---|---|---|
| comp 221 CB3 seed 3 | 0.00229 | 0.00229 | 0.00229 | 5.29e-05 | 0.00501 | 0.000575 |
| comp 221 CHEB seed 3 | 0.00214 | 0.00214 | 0.00214 | 2.37e-05 | 6.65e-05 | 1.23e-05 |
| comp 221 RBF seed 3 | 0.0144 | 0.0144 | 0.0144 | 2.6e-05 | 0.000269 | 0.000262 |
| sep 221 CB3 seed 3 | 0.00111 | 0.00111 | 0.0011 | 0.000195 | 0.0926 | 0.00823 |
| sep 221 CHEB seed 3 | 0.175 | 0.175 | 0.226 | 0.065 | 0.191 | 0.226 |
| sep 221 RBF seed 3 | 0.0106 | 0.0106 | 0.0118 | 0.121 | 0.279 | 0.0978 |
| sepE 221 CB3 seed 3 | 0.00186 | 0.00186 | 0.00185 | 0.00217 | 0.00643 | 0.00389 |
| sepE 221 CHEB seed 3 | 0.0011 | 0.0011 | 0.00101 | 0.00521 | 0.087 | 0.0844 |
| sepE 221 RBF seed 3 | 0.00609 | 0.00609 | 0.00619 | 0.00277 | 0.0212 | 0.0154 |
Verdict: **chaotic**.

## Decision
Migrated. Criterion 1 exact (5 tables byte-identical); criterion 2: 111/120 records exact (all minimal-spline nets,
including 43 of the 160 nets of appendix A and all verdict cells), 9 competitor records by rule 3g (chaotic);
verdicts and the cited numbers unchanged.

## Text consequence
Text consequence: precision of citation is unaffected. sec8 section "Structure on edges" (medians 7.62e-2, 7.73e-2, 7.57e-2;
threshold 1e-2), the `tab:C-classes` row, `tab:A-runs` ("3 targets, 2 widths, 10 seeds each -- 2565 s"): no corrections. The
appendix A statement about bitwise reproduction of 160 networks remains true (former code 160/160, new code sample 43/43
bitwise, reference platform); only a platform qualification is possible (see NEW-KAN2-CORRECTIONS.md).
