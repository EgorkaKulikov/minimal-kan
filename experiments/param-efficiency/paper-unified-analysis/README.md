# Current-paper addendum: paper-unified-analysis

See [PROTOCOL.md](PROTOCOL.md), [PROVENANCE.md](PROVENANCE.md) and
[accepted-results.json](accepted-results.json). This compact package is independent
of the authors' working research checkout and preserves the scientific protocol.

From the repository root, using the installed paper environment:

```sh
python -B experiments/param-efficiency/paper-unified-analysis/run.py --verify --output ../paper-unified-analysis-verification
```

The output must be new and outside the repository. This default command checks
package/source identities and reproduces results from retained data without new
training, fitting, timing or network access. The compact reference is described
in `compact-provenance.json`; all package files are covered by `ARTIFACTS.sha256`.
The runtime source revision is recorded separately from the historical numerical
source. Only the exact registered layer change is allowed; unknown changes fail.

The explicitly optional command performs **saved-data reanalysis**:

```sh
python -B experiments/param-efficiency/paper-unified-analysis/run.py --output ../paper-unified-analysis-fresh
```

This is another analysis of the same saved curves, not a new experiment. Its portable
subprocess controller retains a single 120-second deadline. Windows runtime has not
been tested. Partial output is not accepted. The full numerical result is generated
only in the external output; the compact accepted summary and canonical hashes stay
unchanged. No fitting, training or timing is invoked by either command.

The standalone controller freezes the actual numerical inputs and package/helper/
registry identities, passes the sealed contract hash to its worker, and rechecks
those identities before publishing verification. Both result files record the
runtime identities separately from the original numerical source. A source change
between controller and worker, or during analysis, is rejected; it is not accepted
merely because this command was invoked without the outer renderer.
