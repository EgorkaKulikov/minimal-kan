# Tests

Run from the repository root after `pip install -e ".[dev,bench,baselines]"` (the same extras as in CI).
Without `baselines`, tests that require pykan or efficient-kan are skipped.

```bash
python -m pytest -q -m "not slow and not reference_platform"   # as in CI
python -m pytest -q                                            # full suite (reference platform)
```

## Layout

| Folder | What is tested |
|---|---|
| `library/` | `minimal_kan`: basis against the mpmath reference, refinement, gradients and rejections; layers and networks; fitting; competing bases and layers; property tests and golden fixtures (`library/data/golden/`). |
| [`bench/tests/`](../bench/tests/) | `minimal_kan_bench`: configs, registries, runner, training loop, statistics; one test module per experiment (`test_<experiment>.py`): config, analysis of the stored records, quick resample; guard tests of the dependency rules. |
| `math/` | symbolic and high-precision checks of the statements of the theory ([math/README.md](math/README.md)). |
| `test_review_v2_data_manifest.py` | the shared data manifest checker. |
| `test_smoke_examples_tools.py` | the examples and tools run. |
| `test_no_removed_code.py` | no imports of removed modules and no paths into removed trees. |

## Markers

| Marker | Meaning | In CI |
|---|---|---|
| `slow` | long-running (training runs, sweeps) | no |
| `reference_platform` | compares with stored runs or golden fixtures bit for bit; exact only on the platform that produced them (macOS arm64, torch 2.13). Set automatically: `conftest.py` (golden fixtures), `bench/tests/conftest.py` (`test_resample*`, `test_quick_resample*`) | no |
| `reference` | compares with a high-precision (mpmath) reference | yes |
| `experiment` | checks a scientific claim of an experiment rather than library behaviour | yes |
