# Test reference data

Verbatim copies of external reference files that some tests compare against.
They were kept with the manuscripts (outside this repository); tests used to read
them from the author's machine and silently skipped elsewhere. Copied here on
2026-11-10 so that every checkout runs the same checks.

| file | source (manuscript repository) | used by |
|---|---|---|
| `paper_m_numerics/core.py` | `papers/grant-kan/paper-m/numerics/core.py` (stdlib only) | `tests/experiments/test_gen_fig_bases.py` |

Do not edit these files: they are frozen references. If the source changes,
copy it again and record the date here.

The protocol copies formerly kept here (`protocols/T-ML-11-p8.md`, `-p9.md`, `T-ML-12e-p11.md`) were removed on
2026-11-11 (the author's working protocols are not published); the tests now hold the decisive passages verbatim.
