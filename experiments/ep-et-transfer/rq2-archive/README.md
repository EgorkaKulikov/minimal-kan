# Independent RQ2 archive: English publication copy

This addendum packages the manuscript's independent RQ2 evaluation. It is
separate from the `ep-et-transfer` stored-analysis pipeline. Documentation,
protocol, historical prereview, and driver messages in the ZIP have been
translated into English; scientific records and all checkpoints are unchanged.
The filename `rq2-reproducibility-ru.zip` and member prefix `reproducibility-ru/`
retain their historical names only, for stable paths.

| Artifact | SHA-256 |
|---|---|
| Original internal archive (not shipped here) | `3f18d87cd99c72fb71197d490a20aac6ed0c017673ff87ee20e5ac0ab49e8c35` |
| English publication archive | `57a2cc944892c5e4a09aa04a5cd9e5f83ef80498c9e871ae4b30d75b298a3760` |

The original remains in the author's internal manuscript archive. It is not a
runtime dependency. `TRANSLATION.json` inside the publication ZIP records
original-to-translated hashes and the translator's structural checks. Its
`ORIGINAL_SHA256` values are historical, not approvals of the translated code.
Original numerical manifests retain their original driver/method/review hashes;
they have not been rewritten to pretend that this translation produced the
historical results. `rq2-original-prereview.en.md` translates that original review.

## Check without extraction, installation, or PyTorch

From the repository root:

```sh
python3 experiments/ep-et-transfer/rq2-archive/verify_archive.py
```

This standard-library-only command checks the whole-ZIP SHA-256, 40 member
checksums, exact archive membership, original scientific-payload hashes,
historical provenance, translation mappings, current prereview binding,
manifest/result ID order, counts, and checkpoint hashes. It does not extract
files, load pickle/models, execute archived code, recompute RMSE, or train.

Recorded outcomes remain:

- pilot: two successful jobs, two checkpoints;
- full: 30 jobs, 28 successful archive checks, 28 checkpoints;
- ET: 15/15 recorded archive checks passed;
- EP: 13/15 passed; both failed rows are preserved;
- failed EP jobs: seed 3 with detuning `+0.05`, seed 4 with detuning `-0.05`;
  neither has a checkpoint or independent evaluation.

The two original error strings in immutable `full/results.jsonl` remain Russian
historical data. In English, both mean that replay of the original procedure
exceeded the archive tolerance. They are not documentation or executable code;
changing frozen records merely to translate them would break their provenance.
All Markdown, Python comments/docstrings, help, and current driver messages in
the publication copy are English.

## A new numerical run is gated separately

**Translated-driver independent prereview: GO (MLR10-RQ2-EN-INDEPENDENT-2026-12-05).**
An independent reviewer confirmed preservation of the translated executable
procedure and protocol, bound to the current driver/method hashes. This is a
translation-preservation review, not new numerical validation or a fresh run.
The original review and historical numerical manifests remain separately
identified by their original hashes. The optional driver still enforces the
pinned clean clone and successful-pilot prerequisites.

The optional driver still requires a separate clean reference clone at
`6b8064fae75898316fc09feddc9a4dde9599c030` (`v2.1.0`), with its dependencies.
After extraction outside the clone, and only after independent GO:

```sh
"$REPO/.venv/bin/python" run_rq2.py pilot --repo "$REPO" --out "$OUT/pilot"
"$REPO/.venv/bin/python" run_rq2.py full --repo "$REPO" --pilot "$OUT/pilot" --out "$OUT/full"
```

`REPO` is that reference clone and `OUT` is a new directory outside it. These
expensive commands were not run during translation. Do not overwrite saved
results, drop failed rows, or relax tolerances. Archive integrity/count checks
are not numerical validation, new training, or proof that all 30 pairs would
pass a fresh replay.
