# Recovery of the ML-paper locality tables (T-ML-12L)

## One command, from the repository root

```sh
python3 experiments/param-efficiency/paper-locality/reproduce.py --out /path/to/new/locality-output
```

The output path must not exist. No file in the experiment or manuscript is
overwritten. The command uses only Python's standard library and the
tracked `bench/src/minimal_kan_bench/stats.py`; it does not require PyTorch,
NumPy, a bench installation, `Scientific Agents`, `.tasks`, or a historical
worktree. It can also be launched by absolute path from another directory.
The addendum belongs to the repository snapshot that contains it; its raw
input and statistics dependency were recovered against base v2.1.0, commit
`6b8064fae75898316fc09feddc9a4dde9599c030`.

The two steps executed are:

```sh
python3 experiments/param-efficiency/paper-locality/scripts/analyse_region12.py experiments/param-efficiency/results/raw/L/full.jsonl --json /path/to/output/full-region12.json
python3 experiments/param-efficiency/paper-locality/scripts/gen_tml12L.py /path/to/output/full-region12.json --out /path/to/output/generated
```

## What was restored

- The original regional analyser, with only the obsolete statistics import
  mapped to the current bench ratio/tuple conventions.
- The original `gen_tml12L.py` and its actually existing `gen_common.py`.
  The only helper change replaces its historical absolute default output
  path with a relative default; the wrapper always supplies `--out`.
- English translations of the historical p1/p2 protocols, archived reference analysis, and three
  later manuscript reference TeX files. Original protocol source hashes are
  preserved separately from translation hashes in `PROVENANCE.json`.
- A raw hash and source/dependency hashes in `PROVENANCE.json`.

The same stored raw is already public under `param-efficiency/results/raw/L`;
it is not duplicated. Source recovery paths are historical audit metadata,
not runtime dependencies. No scientific constants or outputs were fitted
against a table. References are read only after the actual raw-to-analysis
and analysis-to-table steps, for comparison.

## Exact numerical recovery; explicit presentation mismatch

The recovered raw-to-analysis output equals the complete archived
`full-region12.json` as parsed JSON, with no numerical tolerance. All
printed data rows (between `midrule` and `botrule`) match all three current
manuscript tables byte for byte.

The complete TeX fragments do **not** match byte for byte. The later
manuscript changed delta to Delta, x to t, shortened legends to used
methods, added target-code explanations, and revised caption/note prose
(`singularity` versus `local feature`, `common node` versus `common
parameter count`). The original generator has deliberately not been
silently changed to fit those references. See each emitted `.tex.diff`.
In particular, the reference HL note says "largest count computed for
ours and for every global edge"; the executed p2 rule is the minimum of
last-computed counts, i.e. a common count, as documented in the frozen
protocol and analyser. A validator should inspect this wording before
claiming exact regeneration of the later manuscript presentation.

`verification.json` reports numerical/row equality separately from full
byte equality. Default exit 0 requires the exact analysis and all rows;
a scientific mismatch is a blocking nonzero exit. To require strict
whole-fragment equality as well, use:

```sh
python3 experiments/param-efficiency/paper-locality/reproduce.py --out /path/to/another/new-output --require-byte-match
```

That strict check currently exits 1 because of the recorded presentation
mismatch; it is not misreported as a full byte-identical regeneration.

## What this does not assert

This recovery is not a new experiment, a new fit, an independent numerical
validation, a reconstruction of an unknown historical dirty diff, or a
fresh rerun of the parent parameter-efficiency campaign. No historical
timestamp/provenance has been invented. The current recovery provenance
is recorded separately. Existing scientific results have not changed.
