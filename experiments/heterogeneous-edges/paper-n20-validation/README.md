# Current-paper addendum: paper-n20-validation

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md) and
[accepted-results.json](accepted-results.json). This compact package is independent
of the authors' working research checkout and preserves the scientific protocol.

From the repository root, using the installed paper environment:

```sh
python -B experiments/heterogeneous-edges/paper-n20-validation/verify.py --output ../paper-n20-validation-verification
```

The output must be new and outside the repository. This default command checks
package/source identities and reproduces results from retained data without new
training, fitting, timing or network access. The compact reference is described
in `compact-provenance.json`; all package files are covered by `ARTIFACTS.sha256`.
The runtime source revision is recorded separately from the historical numerical
source. Only the exact registered layer change is allowed; unknown changes fail.

The explicitly optional command performs **fresh least-squares fitting**:

```sh
python -B experiments/heterogeneous-edges/paper-n20-validation/run.py --output ../paper-n20-validation-fresh
```

Optional fresh fitting requires POSIX and retains one 1200-second budget. It runs the
same 81-candidate least-squares procedure on the fixed fit/validation/test protocol,
and writes new records to external output. A fresh fit may depend on the numerical
platform; it remains RAW_UNVALIDATED and must not overwrite the accepted reference.
The default verify.py route never refits, trains models, or selects using test data.
