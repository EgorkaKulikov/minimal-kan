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

The original raw/L/full.jsonl remains the sole source of error curves. The accepted reference stores twelve summary rows and canonical SHA256 digests of targets/cells/pairs/summary/sweeps, not a second complete analysis.json. Reanalysis verifies those digests and writes full derived fields only to external output.

Numerical source manifests are preserved. The exact PR #2 layer change is the only
registered compatible difference; all other source fingerprints must match. Replay
and optional fresh runs record actual source hashes, registry identity and runner
revision separately, and check these identities at completion. Package/helper hashes
are frozen before execution. Unknown source edits and mid-run changes are rejected.

For standalone unified analysis, `controller.json` seals the actual identity of all
seven numerical inputs, the compatibility registry and the public package/helper
fingerprints before the worker starts. The worker receives that contract's SHA256,
checks its live controller and exact mode, and rejects changed inputs before
computation and again before writing raw results. The controller performs the same
checks after worker completion before publishing `verification.json`; a failed
boundary leaves `PARTIAL_NOT_ACCEPTED`, not a final verification receipt.
Both `analysis.json` and `verification.json` record `runtime_source_identity`,
`public_wrapper_inputs` and `controller_sha256`. The historical numerical commit
is separate from actual runtime hashes and is not relabelled as the current runner.
These checks apply equally to standalone use and use by the four-table renderer.

Private absolute paths/configuration pickles, caches and external ETT CSV files are
not included. Selected states use safe `torch.load(..., weights_only=True)`.
New runs write only to a new external directory and need independent acceptance;
original `RAW_UNVALIDATED` status fields remain historical, not rewritten approvals.
