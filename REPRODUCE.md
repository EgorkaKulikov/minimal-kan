# Reproducing the results

All numbers in `experiments/raw/`, `experiments/tables/` and `experiments/figures/` were produced by the scripts in `experiments/scripts/` with the code in `src/`. This guide explains how to rerun them and how to compare a rerun with the stored results.

## 1. Environment

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
```

Reference environment: macOS (Apple silicon, 8 cores, CPU only), Python 3.12.4, torch 2.13.0, numpy 2.5.2, matplotlib 3.11.1, mpmath 1.3.0, pytest 9.1.1; the `kan2` experiment scripts additionally use scipy 1.18.1 and sympy 1.14.0. No GPU is used; all computations are in `float64`.

## 2. Tests

```bash
cd tests
python -m pytest -q          # expected: 790 passed, 1 skipped, 3 warnings, ~70 s
```

## 3. Experiments

Every script resolves `src/` and the output directories relative to its own location (`../../src`, `../raw`, `../tables`, `../figures`), so the working directory does not matter; the commands below assume `experiments/scripts`:

```bash
cd experiments/scripts
```

Scripts print a protocol to stdout. Some of them also write it to `raw/*.txt` themselves; for the others (e.g. E0–E2, E5, E6) the stored `raw/*-run.txt` / `raw/*.txt` logs were captured by redirecting stdout, e.g. `python -u run_E0.py | tee ../raw/E0-run.txt`.

**Running a script overwrites the stored results with the same name.** Keep a copy (or use `git checkout -- experiments/`) if you want to compare.

```bash
# E0 (~20 s)
python -u run_E0.py
# E1 (minutes¹)
python -u run_E1.py
# E2 (minutes¹)
python -u run_E2.py
python -u check_anomalies.py
# E3 (~4–6 min per script)
python -u run_e3_cost.py
python -u run_e3_cost_v2.py
python -u run_e3_cost_v3.py
python -u run_e3_order_control.py
# E4 (~4–6 min per script)
python -u run_e4_shape.py
python -u run_e4_tolerance.py
python -u run_e4_two_regimes.py
# E4b (~4–6 min)
python -u run_e4b_init.py
# E5 (n/r)
python -u run_e5_multidim.py
# E5b (identity: ~3 s; depth: n/r)
python -u run_e5b_depth.py
python -u run_e5b_identity.py
# E6 (n/r)
python -u run_e6_interpret.py
# E7 (~4–6 min per script)
python -u run_e7_aggregation.py
python -u run_e7_amplitude.py
python -u run_e7_diag.py
# E8 (n/r)
python -u run_e8_shape.py
python -u run_e810_fixups.py
# E9 (n/r)
python -u run_e9_competing.py
# E10 (n/r)
python -u run_e10_anomaly.py
# E11 (a few minutes (main run))
python -u run_e11_bvp.py
python -u run_e11_revision.py
python -u run_e11_revision2.py
# E12 (n/r)
python -u run_e12_hetero.py
python -u run_e12_revision.py
# E13 (~40 min + ~6 min)
python -u run_e13_direct.py
python -u run_e13_matched.py
# E14 (~4 min)
python -u run_e14_timing.py
# E15 (~3 min + ~2 min)
python -u run_e15_stability.py
python -u run_e15_scale.py
# E16 (n/r)
python -u run_e16_structure.py
python -u run_e16_l2_seeds.py
```

Order: `check_anomalies.py` after E1/E2; `run_e11_revision*.py` after `run_e11_bvp.py`; `run_e12_revision.py` after `run_e12_hetero.py`; `run_e810_fixups.py` after E8–E10.

## 4. Tables and figures

The generators read JSON from `../raw/` and write to `../tables/` and `../figures/`:

```bash
python make_figures.py
python make_tables.py
python make_tables_e16.py
python make_tables_figures.py
python make_tables_figures_e56.py
python make_tables_figures_e810.py
```

`run_e15_stability.py` and `run_e15_scale.py` write their tables directly. Tables for E11–E14 are stored as produced for the manuscript; their numbers are taken from the corresponding `raw/E1x-*.json`. `tables/_compile_check*.tex` are LaTeX wrappers that check that the tables compile (`pdflatex -interaction=nonstopmode _compile_check.tex`).

## 5. Comparing a rerun with the stored results

Compare the JSON files in `experiments/raw/` key by key (top-level keys below). Tolerances depend on the kind of quantity:

* **Quantities at the level of rounding** (errors of exact representation, partition-of-unity and reproduction residuals, errors ≈ 1e-16…1e-12 in E0, E13-direct, E15): compare by **order of magnitude** only; the last digits depend on BLAS/LAPACK and on the CPU.
* **Condition numbers and LSQ errors well above rounding** (E0, E2 without training, E11/E13 LSQ): expected to agree to several significant digits.
* **Errors after gradient training** (E1, E2 with training, E3–E10, E11–E13 training, E16): compare **within the spread over seeds** — the tables report medians over seeds, and the JSON files keep the per-seed values.
* **Timings** (E3, E14): machine-dependent; compare ratios between bases, not absolute times. The `machine` key records the hardware and the number of threads of the original run.

On the reference machine a rerun of `run_E0.py` reproduced `raw/E0-matrix.json` byte for byte.

| Exp. | File | Top-level keys |
|---|---|---|
| E0 | `E0-matrix.json` | `ns`, `targets`, `gamma0`, `kappa0`, `matrix`, `gamma_scan`, `gate_log`, `diag_ok` |
| E1 | `E1-matrix.json` | `n`, `seeds`, `widths`, `schemes`, `train`, `res`, `ceil` |
| E2 | `E2-curves.json` | `ns_e0`, `ns_e1`, `eps`, `curves_e0`, `curves_e1`, `rq5`, `pred` |
| E3 | `e3-cost-v2.json` | `machine`, `basis`, `layer`, `noise`, `external`, `init`, `dense_sparse`, `backward` |
| E3 | `e3-cost-v3.json` | `machine`, `config`, `cells`, `pooled`, `verdicts` |
| E3 | `e3-cost.json` | `rows`, `l7c`, `external`, `init`, `machine` |
| E3 | `e3-order-control.json` | `machine`, `orders`, `transcendental` |
| E4 | `e4-shape.json` | `scan`, `widths`, `boundary`, `l8` |
| E4 | `e4-tolerance-lower.json` | list of 10 records |
| E4 | `e4-tolerance.json` | `rows`, `summary` |
| E4 | `e4-two-regimes.json` | `regimes`, `contamination` |
| E4b | `e4b-init.json` | list of 60 records |
| E5 | `E5-multidim.json` | `add2d_harm`, `add2d_poly`, `add2d_mixed`, `add4d_harm`, `sep2d_harm`, `sep2d_exp`, `comp2d_harm`, `comp2d_exp` |
| E5b | `E5b-depth.json` | `comp2d_harm|nobase`, `sep2d_harm|nobase`, `add2d_harm|nobase`, `comp2d_harm|base`, `sep2d_harm|base`, `add2d_harm|base` |
| E6 | `E6-curves.json` | `add2d_harm`, `add2d_poly`, `add2d_mixed` |
| E6 | `E6-interpret.json` | `add2d_harm|B|0`, `add2d_harm|B|1`, `add2d_harm|T(g=4)*|0`, `add2d_harm|T(g=4)*|1`, `add2d_harm|H(k=3)*|0`, `add2d_harm|H(k=3)*|1`, `add2d_harm|cubic|0`, `add2d_harm|cubic|1` … |
| E7 | `e7-aggregation.json` | `tables`, `floored` |
| E7 | `e7-amplitude.json` | list of 24 records |
| E7 | `e7-diag.json` | `rows`, `summary` |
| E8 | `E8-shape.json` | `grad_path`, `q1_two_stage`, `q2_joint`, `practicality`, `cost`, `failure_modes` |
| E8 | `E810-fixups.json` | `A_e8_aggregates`, `B_H1_multiseed`, `C_eval_grid`, `C_ratio_stability`, `D_layer_scan`, `E_grad_decay` |
| E9 | `E9-competing.json` | `cat_A`, `cat_B`, `cat_C`, `summary_n20`, `cat_D`, `control` |
| E10 | `E10-anomaly.json` | `part0_reproduce`, `part1_H3`, `part2_H1`, `part3_H2`, `part4_H4`, `part5_gain` |
| E11 | `E11-bvp.json` | `meta`, `P1_lsq`, `P1_train`, `P1_detune`, `detune_slope`, `P2_lsq` |
| E11 | `E11-revision.json` | `R1_convexity`, `R1_budget`, `R2_cond`, `R3`, `R4`, `R5`, `R6`, `R7_P2` |
| E11 | `E11-revision2.json` | `S1_weights`, `S1_minimizers`, `S3_K2`, `S2` |
| E12 | `E12-hetero.json` | `meta`, `H_A`, `stability`, `verdicts`, `H_C`, `H_B_pilot` |
| E12 | `E12-revision.json` | `meta`, `B1_n_extension`, `B1_cause`, `M2_dense_scan`, `M3_stability` |
| E12 | `E12-scan-all-n.json` | `10`, `20`, `40`, `80`, `160`, `320` |
| E13 | `E13-direct.json` | `direct`, `grad`, `checks` |
| E13 | `E13-matched.json` | `direct`, `grad` |
| E14 | `E14-timing.json` | `machine`, `config`, `m1`, `m2`, `m3` |
| E15 | `E15-scale.json` | `scale`, `thresholds`, `repro_far`, `pi_window`, `dimensions`, `scales`, `ns` |
| E15 | `E15-stability.json` | `shape_scale_ref`, `ns`, `families`, `scale_scan`, `scale_invariance`, `shift`, `ranges`, `mp_control` |
| E16 | `E16-l2-seeds.json` | `seeds`, `n`, `labels`, `train`, `widths`, `data` |
| E16 | `E16-structure.json` | `n`, `seeds`, `use_base`, `train`, `labels`, `targets`, `targets_L2`, `data` |

## 6. Sources of nondeterminism

* **Seeds.** Training scripts call `training.set_determinism(seed)` (fixes torch seeds and enables `torch.use_deterministic_algorithms` in warn-only mode). Datasets are drawn from a dedicated `torch.Generator` with `data_seed = 20240101`, common to all bases; initializations use dedicated generators with the seeds listed in each script (1–5 in E1; 1–3 in E2–E7, E11, E12, E16; 1–10 for the L = 2 rows of E16; 11–15 and 101–107 in E8–E10; 1 in E13/E14; `seed_fit = 4041`, `seed_eval = 9091` for fits vs evaluation in E5/E6). E15 and the LSQ parts involve no randomness.
* **Threads.** The scripts do not set the number of threads; the original runs used the PyTorch default (6 threads on an 8-core machine, recorded under `machine` in the E3/E14 JSON). For bitwise-stable numbers across machines run with `OMP_NUM_THREADS=1` (and `MKL_NUM_THREADS=1` on MKL builds); for timings (E3, E14) keep the default and compare with the recorded `machine` entry.
* **Warnings.** Operations without a deterministic implementation emit a warning instead of failing (warn-only mode); results of such operations may differ in the last bits.
* **Platform.** Transcendental functions (`sin`, `cos`, `sinh`, `cosh`, `exp`) and BLAS reductions may differ in the last bit between CPU architectures; this affects only quantities at the rounding level.

## 7. kan2 experiments

Scripts of the second code set are in `experiments/scripts/kan2/`; every script imports `_paths.py`, which puts `src/` on `sys.path` and points to `experiments/raw/kan2/` (raw results), `experiments/tables/kan2/`, `docs/kan2/plans/` and `tools/repro_stamp.py` (reproducibility stamp written into the JSON files). The working directory does not matter. Frozen plans, result reports and per-experiment reproducibility notes are in `docs/kan2/plans/`, `docs/kan2/reports/`, `docs/kan2/reproducibility/` (in Russian; the paths `raw/…`, `scripts/…`, `plans/…` there correspond to `experiments/raw/kan2/…`, `experiments/scripts/kan2/…`, `docs/kan2/plans/…`).

**Running a batch overwrites the stored raw files with the same name.** Commit or copy `experiments/raw/kan2/` first. The EC1/EC2/EC3 batches resume from what is already stored (per-pair cache `EC1-cache/`, per-seed records in `EC2-*.json`, `EC3-*.json`): to recompute from scratch, move the corresponding stored files away.

### 7.1 Batches

All batch scripts take the interpreter from `PY` (default `python3`) and the environment variables `P` (parts in parallel, default 4), `NT` (threads per part, default 2), `TMAX` (time limit per part, seconds). Logs go to `experiments/raw/kan2/logs/` (ignored by git); each batch appends `RERUN DONE rc=…` to its summary log when finished. `--list` prints part → command without running anything.

```bash
cd experiments/scripts/kan2
bash rerun_es24.sh                 # ES2 + ES4: 15 parts (es2-<FAM>-t<i>[a|b], es4-f1|f2|ET); then summarize_es24.py and the integrity check
bash rerun_es5.sh                  # ES5 main: 10 configurations x {spec, B, cub, mlp, det}
bash rerun_es5.sh double           # ES5 with doubled training budget (8 parts)
bash rerun_ec.sh                   # EC1: 20 parts + merge into EC1-all.json
bash rerun_ec.sh ec2               # EC2 training: 45 parts
bash rerun_ec.sh ec2t              # EC2 timing: 5 parts, forced P=1, NT=1
bash rerun_ec.sh ec3               # EC3: 37 parts (rerun until every part prints WROTE)
bash rerun_ec.sh ec3x              # EC3x: 4 parts, stores first-layer edges (.npz); then python ec3_sep_extended.py
bash rerun_ex.sh ex1               # EX1: 1 part           (groups must be run separately and in this order)
bash rerun_ex.sh ex2               # EX2: 4 parts (needs EX1-all.json)
bash rerun_ex.sh ex3               # EX3: 16 parts (.json + .npz of first-layer edges)
bash rerun_ex.sh ex2t              # EX2 timing: 1 part, forced P=1, NT=1
bash rerun_ec.sh --list ec3        # dry run
```

Groups: `rerun_ec.sh` — (none) = EC1, `ec2`, `ec2t`, `ec3`, `ec3x`; `rerun_ex.sh` — `ex1`, `ex2`, `ex2t`, `ex3` (no default); `rerun_es5.sh` — (none) = main, `double`; `rerun_es24.sh` — (none) = all 15 parts. Individual part names are accepted instead of a group.

**Timing runs** (`ec2t`, `ex2t`) must run alone on an otherwise idle machine: `run_ec2.py --timing` and `ex2_timing.py` refuse to start if other experiment processes are running and record a `ps` snapshot before and after.

### 7.2 Single scripts

```bash
python run_es1.py --eps 0.1,0.01 --part a          # ES1-bl-a.json (~8 s)
python run_es1.py --eps 0.001,0.0001 --part b      # ES1-bl-b.json (~8 s)
python run_es3.py                                  # ES3-odes.json (~2 s)
python make_tables_es.py                           # experiments/tables/kan2/ES1-*.md, ES3-odes.md
python run_eq1.py --part a --n 5                   # EQ1 part a (also --n 10, --n 20); parts b, c; --part smoke
python xcheck_vika.py && python xcheck_vika_p2.py  # xcheck-vika.txt
```

Exact command lines of every stored run are recorded in the `stamp` of the JSON files and in `docs/kan2/reproducibility/`.

### 7.3 Summaries and comparison with the stored results

The summary scripts read only the stored raw files and do not train:

```bash
python summarize_es.py; python summarize_es_r3.py   # = ES-summary.txt (stdout)
python summarize_es_r4.py                           # = ES-summary-r4.txt (stdout)
python summarize_es24.py                            # = ES24-summary-A22.txt (stdout)
python summarize_es5.py    # writes ES5-summary.txt
python summarize_eq1.py    # writes EQ1-summary.txt
python summarize_ec1.py    # writes EC1-summary.txt
python summarize_ec2.py    # writes EC2-summary.txt
python summarize_ec3.py    # writes EC3-summary.txt (reads logs/ec-all.log if present)
python ex3_extended.py     # writes EX3-extended.{txt,json}
python summarize_ex.py     # writes EX-summary.txt (INTEGRITY PASS/FAIL at the end)
```

To compare a rerun with the stored results, rerun the summaries on the new raw files and `git diff` them against the stored summaries. On the stored data, `summarize_es_r4.py`, `summarize_es24.py`, `summarize_es5.py`, `summarize_eq1.py`, `summarize_ec1.py`, `summarize_ec2.py`, `summarize_ex.py`, `ex3_extended.py` and `make_tables_es.py` reproduce the stored files byte for byte; `summarize_es.py` + `summarize_es_r3.py` reproduce `ES-summary.txt` except the last block, which compares with pre-fix working copies that are not in the repository; `summarize_ec3.py` differs only in the count of log parts when `logs/` is absent. Tolerances are the same as in §5: rounding-level quantities by order of magnitude, LSQ errors to several digits, trained errors within the spread over seeds, timings only as ratios.
