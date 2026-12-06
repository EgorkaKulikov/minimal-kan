# Current-paper addendum: paper-validation80

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md),
[accepted-results.json](accepted-results.json) and [export-manifest.json](export-manifest.json).
This package is separate from the historical experiment and does not change it.

From the repository root, with the installed paper environment:

```sh
python experiments/structure-classes/paper-validation80/verify.py --output /absolute/path/to/new-verification-output
```

This command verifies retained data and reconstructs derived metrics without fitting or training.
It requires an output directory that does not yet exist and is outside the repository.
It works without access to the authors' working research project or its private oversight tools.

The explicitly optional command below performs **retraining (80 models)**:

```sh
python experiments/structure-classes/paper-validation80/run.py --output /absolute/path/to/new-run-output
```

Do not use a fresh run to replace stored reference data. New numerical runs may depend on the
platform and BLAS and require separate interpretation. Historical acceptance does not transfer
to new outputs. The original source revision is fixed in metadata; the public wrapper revision
is distinct. The numerical source files are checked by hashes rather than requiring HEAD to
remain at its historical commit. Run training on POSIX with the published locked environment;
the training and fitting runners retain a single 1200-second time budget.

`reference/` retains historical statuses and selection hashes unchanged where possible.
For exported model checkpoints, historical hashes refer to the original serialized files,
while the export manifest identifies public hashes and invariant tensor-content digests.

Fresh training verifies the published package checksums before execution. Its
new `frozen.json` also fingerprints all local Python runner files, the config,
and the shared integrity/watchdog helpers, separately from historical source
identities. The same identities are checked between cells and at completion.
The controller runs outside the numerical worker and enforces one remaining
1200-second budget for all training, sealing, and test evaluation. Timeout or
interruption kills and reaps the POSIX process group and retains completed files
with `PARTIAL_NOT_ACCEPTED`; it never restarts the budget for a new cell.
