# Current-paper addendum: paper-validation80

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md) and
[accepted-results.json](accepted-results.json). This compact package is independent
of the authors' working research checkout and preserves the scientific protocol.

Run both commands below from a separate checkout at `c6a38f91d4ae9b5fad591af295dabd96abc4c181`:

```sh
git checkout --detach c6a38f91d4ae9b5fad591af295dabd96abc4c181
```

The scripts verify the source hashes in `source-files.json`; the current branch
no longer matches that archived source snapshot. See the [archived guide](https://github.com/EgorkaKulikov/minimal-kan/blob/c6a38f91d4ae9b5fad591af295dabd96abc4c181/experiments/structure-classes/paper-validation80/README.md)
for the original documentation. From the pinned checkout's repository root,
using its paper environment:

```sh
python -B experiments/structure-classes/paper-validation80/verify.py --output ../paper-validation80-verification
```

The output must be new and outside the repository. This default command checks
package/source identities and reproduces results from retained data without new
training, fitting, timing or network access. The compact reference is described
in `compact-provenance.json`; all package files are covered by `ARTIFACTS.sha256`.
The runtime source revision is recorded separately from the historical numerical
source. Only the exact registered layer change is allowed; unknown changes fail.

The explicitly optional command performs **fresh training of all 80 models**:

```sh
python -B experiments/structure-classes/paper-validation80/run.py --output ../paper-validation80-fresh
```

Optional fresh training requires POSIX and the exact published numerical versions;
it retains one 1200-second budget for all 80 cells, global selection sealing and
final test evaluation. All states are selected by validation before any test target
is evaluated. Fresh diagnostic histories are written to external output, not Git.
New results remain RAW_UNVALIDATED and require independent acceptance. The quick
verify.py route never starts training or chooses models anew.
