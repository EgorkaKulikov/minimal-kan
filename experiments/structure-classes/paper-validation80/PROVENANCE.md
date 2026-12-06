# Compact publication provenance

Historical numerical source: `4f5f0d1ea2be8d155c6e345e569e6f92ce4ee3e2`.
The full accepted publication export is preserved at revision
`170cd021ed1b71f58ffa61bd61d5eebec13e26b3`; it is not needed at runtime.
This package is a **new compact derivative**, not a byte-identical original archive.

`accepted-results.json` identifies the independent reviews of the original scientific
results by report identity and hash. That acceptance is not silently transferred to
new runners or data layouts. `compact-provenance.json` links the source export roots
to the new retained-reference hashes. Full internal 901-path export maps are not
required for scientific replay and are not duplicated here. Original historical
source/selection/file identities are never relabelled as new serialized-file hashes.

One tensor-only archive retains all 80 selected state_dict values; tensor digests include names, dtype, shape and bytes. Shared inputs/targets are stored once. Validation epochs and errors are retained in a consolidated array to verify every first-minimum selection. Compact result rows retain selection and test timestamps. Initial/unselected final models, full training-loss histories, progress logs and saved predictions are not required for replay and are not published here.

Numerical source manifests are preserved. The exact PR #2 layer change is the only
registered compatible difference; all other source fingerprints must match. Replay
and optional fresh runs record actual source hashes, registry identity and runner
revision separately, and check these identities at completion. Package/helper hashes
are frozen before execution. Unknown source edits and mid-run changes are rejected.

Private absolute paths/configuration pickles, caches and external ETT CSV files are
not included. Selected states use safe `torch.load(..., weights_only=True)`.
New runs write only to a new external directory and need independent acceptance;
original `RAW_UNVALIDATED` status fields remain historical, not rewritten approvals.
