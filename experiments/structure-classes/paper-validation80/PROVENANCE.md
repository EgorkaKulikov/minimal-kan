# Provenance and public export

Numerical source revision: `4f5f0d1ea2be8d155c6e345e569e6f92ce4ee3e2` (see machine-readable source fields for the full exact identity). The public runner revision is recorded separately and need not equal the original source revision. Original numerical module fingerprints are preserved. Execution checks each actual source hash, with only the exact, separately registered PR #2 layer change permitted; see `tools/paper_ml/source-compatibility.json`.

This package is a curated public derivative of an independently accepted local run. `accepted-results.json` records actual independent review identities by original report filename and SHA256; it is not acceptance of these new wrappers. `export-manifest.json` maps each original artifact hash to the public bytes. Numerical arrays and histories were copied unchanged. Private runtime metadata are omitted. Selected model checkpoints are reserialized with identical tensors, cell and selected epoch and a portable config reference: old checkpoint hashes in sealed selections and results intentionally refer to the original files. Verify exported hashes and tensor digests through the export manifest instead. Do not rewrite the old seal. Original RAW_UNVALIDATED records retain their historical status; external acceptance is separate.

Fresh runs are optional and write into a new directory outside the repository. They create new provenance, not byte-identical replacements for these accepted results. No new training or timing campaign was performed to publish this export.

Public-wrapper deadline/integrity changes are publication-layer changes, not
changes to the original scientific loops or reference results. Their bytes
are covered by the regenerated `ARTIFACTS.sha256`; original-to-export mappings
and original preparation/seal hashes in `export-manifest.json` remain unchanged.
Fresh fitting/training also freeze current local runner/config and shared helper
hashes in their new run metadata and check them at completion.

The original `source-files.json` and source revision are historical identities, not
a claim that a new replay or fresh run executed those exact bytes. Runtime reports
and new frozen environments separately record all actual source hashes, their
digest, and any exact compatibility entry used. The current Git revision is
informational, not a substitute for source checks. Unknown edits remain rejected.
The compatibility entry covers preserved execution paths; a fresh run remains
`RAW_UNVALIDATED` and never inherits acceptance from historical results.
