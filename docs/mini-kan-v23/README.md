# Reproducing the experiments in Mini-KAN v23

## Check a result

Start with Table 4. You need Git and an available Python 3.12 interpreter, but
no Mini-KAN installation, datasets, or model fitting.

```sh
git clone https://github.com/EgorkaKulikov/minimal-kan.git
cd minimal-kan
python3.12 docs/mini-kan-v23/reproduce.py table-4 --out ../mini-kan-results
```

Open `../mini-kan-results/table-4.csv`. For equal variance and k = 0.5, the first
median row should be `0.963, 0.963, 0.603, 0.688, 0.676, 0.675`, in the same model
order and units as in Table 4. The next row gives the two quartiles for each model.

To check another result, replace `table-4` with the argument below. All files
listed are relative to `../mini-kan-results/`. Use `tables` to export Tables
2–7 together. Table 1 lists the generating spaces, not measured results.

| In the paper | Argument | Output | What to compare |
| --- | --- | --- | --- |
| §5.2, Table 2 | `table-2` | `table-2.csv` | Wins, losses, ties and median coefficient-count ratio at each tolerance |
| §5.2, Figure 4 | `figure-4` | `figure-4.csv` | Coefficient-count ratios for 12 targets at two tolerances |
| §5.3.1, Table 3 | `table-3` | `table-3.csv` | Selected spaces and relative test errors |
| §5.3.2, Table 4 | `table-4` | `table-4.csv` | Test RMSE medians and quartiles (units of 10⁻³) for the confirmatory splits |
| §5.4.1, Table 5 | `table-5` | `table-5.csv` | Test RMSE medians and quartiles for the structured two-layer models |
| §5.4.2, Table 6 | `table-6` | `table-6.csv` | Test RMSE medians, quartiles and maxima (units of 10⁻³) for the nonlinear models |
| §5.4.2, Figure 5 | `figure-5` | `figure-5.png`, `figure-5.npz`, `figure-5-grid-check.csv` | Eight pointwise error maps ([extra setup below](#figure-5-reconstruct-the-error-maps)) |
| §5.5, Table 7 | `table-7` | `table-7.csv` | Concrete: five-fold median test RMSE in MPa at 32 and 40 coefficients |
| §5.5, Figure 6 | `figure-6` | `figure-6.csv` | Concrete: selected space for each input edge and fold at 40 coefficients |

Figures 4 and 6 export data, not the paper's PDFs. In `figure-4.csv`, `hk`, `hp`,
`dk`, `dp` are panels (a)–(d): sine or damped sine with a kink or a peak. Within
each panel, `low`, `mid`, `high` are the frequencies from left to right. In
`figure-6.csv`, features follow the figure order; `E-` and `E+` denote E− and E+.

### Figure 5: reconstruct the error maps

For the separate ML-R41 SLSQP series, see the [Table 6 and Figure 5 reference
artifacts and fresh-run instructions](../../experiments/adaptive-multilayer/nonlinear-slsqp/README.md).

Run this from the same clone. It evaluates saved models on the paper's 201 × 201
grid and takes the pointwise median across ten models per panel, without refitting.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[bench]"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python docs/mini-kan-v23/reproduce.py figure-5 --out ../mini-kan-results
```

Open `../mini-kan-results/figure-5.png` and compare the matched and detuned rows
and the four model columns with the paper. `figure-5.npz` stores the arrays;
`figure-5-grid-check.csv` checks each of the 80 model evaluations against the
archive. The color scale is logarithmic and shared; layout and fonts may differ.

## Rerun an experiment

Use the [rerun guide](rerun.md) for the original inputs, setup and
commands. It covers refitting for Tables 3–6 and two routes for Concrete (Table 7
and Figure 6): replay the saved selections or repeat model selection. For Table 2
and Figure 4, it provides reanalysis of archived curves and a sample of new fits,
not a full sweep. No GPU is required.
