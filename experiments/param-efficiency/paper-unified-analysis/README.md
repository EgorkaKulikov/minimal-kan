# Current-paper addendum: paper-unified-analysis

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md),
[accepted-results.json](accepted-results.json) and [export-manifest.json](export-manifest.json).
This package is separate from the historical experiment and does not change it.

From the repository root, with the installed paper environment:

```sh
python experiments/param-efficiency/paper-unified-analysis/run.py --verify --output /absolute/path/to/new-verification-output
```

This command verifies retained data and reconstructs derived metrics without fitting or training.
It requires an output directory that does not yet exist and is outside the repository.
It works without access to the authors' working research project or its private oversight tools.

The explicitly optional command below performs **another analysis of the same saved curves**:

```sh
python experiments/param-efficiency/paper-unified-analysis/run.py --output /absolute/path/to/new-run-output
```

Both commands operate on stored curves and never train models or fit new
least-squares systems. A separate controller enforces a single 120-second
wall-clock deadline for the saved-data worker. This command does not use
POSIX-only signal timers and supports Windows as well as macOS/Linux. On
POSIX, timeout or interruption kills and reaps the worker process group; on
Windows the single saved-data worker is terminated and reaped. Any partial
output retains `PARTIAL_NOT_ACCEPTED` and cannot become an accepted result.

The original numerical source revision is fixed in metadata; the public wrapper
revision is distinct and can be null in source archives without Git. Source
inputs and curated package checksums must match their published fingerprints.
Reanalysis outputs remain `RAW_UNVALIDATED`; `--verify` separately reports
agreement with accepted stored numerical fields. It is not a new experiment,
new independent acceptance, or a replacement for the historical references.
