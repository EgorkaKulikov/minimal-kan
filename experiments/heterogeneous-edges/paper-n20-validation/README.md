# Current-paper addendum: paper-n20-validation

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md) and
[accepted-results.json](accepted-results.json). This compact package is independent
of the authors' working research checkout and preserves the scientific protocol.

Run both commands below from a separate checkout at `c6a38f91d4ae9b5fad591af295dabd96abc4c181`:

```sh
git checkout --detach c6a38f91d4ae9b5fad591af295dabd96abc4c181
```

The scripts verify the source hashes in `source-files.json`; the current branch
no longer matches that archived source snapshot. See the [archived guide](https://github.com/EgorkaKulikov/minimal-kan/blob/c6a38f91d4ae9b5fad591af295dabd96abc4c181/experiments/heterogeneous-edges/paper-n20-validation/README.md)
for the original documentation. From the pinned checkout's repository root,
using its paper environment:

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
