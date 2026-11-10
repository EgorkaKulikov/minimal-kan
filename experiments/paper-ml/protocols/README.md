# Protocols of the paper experiments

`source/` is a verbatim copy (2026-11-10) of the protocol directory kept with the manuscript
(`papers/grant-kan/paper-ml/protocols/` of the authors' working repository), so that the references in
the code resolve inside this repository. The files are in Russian and are not edited here.

* `source/README.md` — index and the common outcome rule (sign test over cells, equivalence band
  [0.8, 1.25]) that `common/gk_harness.py::outcome` implements.
* `source/T-ML-<k>.md`, `source/T-ML-<k>-p<N>.md` — protocol of experiment T-ML-k and its revision N.
  A code comment such as `p3 L3` refers to item L3 of revision p3 (e.g. `T-ML-12c-p3.md`). Comments of the
  form `r<N> <item>` (e.g. `r6 M7`) refer to review round N of the protocols; the reviews are not copied.
* `source/*.dead-ends.md` — routes closed before the runs; `source/dropped/` — the withdrawn T-ML-9.

Pilot reports, protocol reviews and round logs are not copied; they stay with the manuscript.
