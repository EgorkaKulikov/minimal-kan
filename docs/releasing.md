# Publishing a GitHub release

1. In one pull request, update the project version in `pyproject.toml` and add a
   `## [X.Y.Z] - YYYY-MM-DD` section below Unreleased in `CHANGELOG.md`. Describe
   user-visible changes and any upgrade steps. This section becomes the release notes.
2. After merging, wait for CI and Regression quality to pass on the chosen
   commit pushed to `main`. Use the commit SHA from main, not the PR head.
3. Create the tag with `git tag -a vX.Y.Z <commit-sha> -m "vX.Y.Z"` and push
   it with `git push origin refs/tags/vX.Y.Z`.

The GitHub Release workflow checks the tag and main runs, then calls the package
workflow. Publication uses the same wheel and source archive from that run once
both smoke jobs pass. If main checks were still running, rerun the failed release
workflow after they succeed.

## PyPI setup before the first tag

1. In GitHub Settings → Environments, create `pypi`, require a maintainer
   review and restrict deployments to release tags matching `v*.*.*`.
   The environment name alone does not enforce approval.
2. On [PyPI](https://pypi.org/manage/account/publishing/), add a pending GitHub
   publisher for `minimal-kan`. For an existing project use its Publishing settings.
   Enter owner `EgorkaKulikov`, repository `minimal-kan`, workflow `release.yml`
   and environment `pypi`. No API token is needed.
3. After the GitHub release appears, review the tag and assets in GitHub Actions
   and approve the pending deployment. The PyPI job uploads the same dist artifact.
4. Confirm that `check-pypi` passes. It installs the tagged version from PyPI in a
   fresh environment and runs the public API smoke script outside the checkout.
   If only this check fails, rerun the failed job. PyPI does not allow reusing filenames.
