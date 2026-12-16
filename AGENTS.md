# AGENTS.md

Rules for coding agents working in this repository. This file describes how to work,
not how the library works: see `README.md` for architecture, installation and usage.
The nearest `AGENTS.md` in the directory tree takes precedence over this one.

## Scope of a change

- Do only what the task asks. Do not bundle unrelated refactoring, renaming,
  formatting sweeps or dependency bumps into the same change.
- Never revert, stash, overwrite or commit uncommitted changes you did not make.
  If the working tree was already dirty, leave it as it is and work around it, or ask.
- Keep diffs small and reviewable: one task, one focused change.

## Verification

- Make sure checks import the code from this working copy, not from an installed
  copy. Run from the repository root or use an editable install, and confirm the
  resolved module path, e.g. `python -c "import minimal-kan as m; print(m.__file__)"`.
- Run the smallest relevant check first, then the wider suite.
- Report a check as passed only if you actually ran it and saw it pass.

## Numerical tests

- If a numerical test fails, investigate the discrepancy first: reproduce it, find
  which value diverges and why.
- **Never** loosen a tolerance, regenerate a reference value, skip or delete a test
  to make a failure go away.
- If a reference value really is wrong, say so explicitly and propose the correction
  separately instead of silently editing it.

## API and numerical behavior

- Call out any intended change to the public API or to numerical behavior in its own
  part of the summary, separate from mechanical edits.
- State the old behavior, the new behavior, the reason, and the effect on existing
  results.

## Reporting

End every task with three separate lists:

- **Changed** — files and behavior you modified.
- **Verified** — checks you ran, with their outcome.
- **Not verified** — what you could not run or confirm, and why.

Do not present reasoning or expectation as verification.

## Boundaries

- **Always**: keep the change scoped, confirm imports come from the working copy,
  report changed / verified / not verified.
- **Ask first**: changing tolerances or reference data, changing the public API,
  adding dependencies, touching archived experiment outputs
  (see `experiments/AGENTS.md`).
- **Never**: discard someone else's uncommitted work, weaken a failing numerical
  test, rewrite archived results, use destructive git operations unless explicitly
  requested.
<!-- 
https://github.com/agentsmd/agents.md?ysclid=mxq9xzdu16414429445 -->
  <!-- https://github.com/search?q=path%3AAGENTS.md&type=code -->