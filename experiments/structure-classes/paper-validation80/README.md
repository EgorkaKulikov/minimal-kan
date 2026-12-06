# Current-paper addendum: paper-validation80

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md) and
[accepted-results.json](accepted-results.json). This compact package is independent
of the authors' working research checkout and preserves the scientific protocol.

From the repository root, using the installed paper environment:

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
