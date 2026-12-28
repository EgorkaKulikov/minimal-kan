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
