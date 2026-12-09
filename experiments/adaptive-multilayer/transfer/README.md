# Transfer of nonlinear six-edge MS-KAN (unexecuted protocol)

The protocol and implementation are proposed work, not a new empirical result. Original PR #9 code is never overwritten. See PROTOCOL.md and transfer_targets.py. The driver checks frozen Git blob hashes and the library tree, writes isolated adapted copies, runs the unchanged training method, and invokes both audits. Python 3.13.5 / torch 2.10.0+cpu / numpy 2.3.5 / scipy 1.17.0 recommended (PR #9 reference environment). Run on a checkout or ZIP snapshot of the frozen parent; the actual src tree is verified by Git object hash.

```sh
cd experiments/adaptive-multilayer/transfer
python transfer.py --series pilot --workers 4 --out /tmp/mskan-pilot
python transfer.py --series confirm --workers 4 --pilot-dir /tmp/mskan-pilot --out /tmp/mskan-confirm
```

Use new output directories. `--prepare-only` compiles and hashes the staged scripts without training. The driver preserves failed jobs and logs, rejects incomplete confirmation, and keeps pilot and confirmatory runs separate. Original runs count shared initial candidates once in physical execution but attribute them to each model for per-model cap accounting. Total split time is NOT model-specific time. No test or grid labels are used for fitting/selection. Both audits operate after selection. Optional reference replay requires all 55 records and exact selected spaces/weights, not bitwise equality; it is not a confirmation gate. All actual results must be reviewed before opening a result PR; no result claims are made here.
