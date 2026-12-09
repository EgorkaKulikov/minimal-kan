# Pooled-start search

See PROTOCOL.md. The frozen method is an additional optimization path, not a core library change. All original controls are computed unchanged on each new split. Verify the pre-pilot protocol and script hashes:

```sh
sha256sum -c protocol.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python pooled.py --series pilot --workers 4 --out /tmp/pooled-pilot
python export_pooled.py --runs /tmp/pooled-pilot --out /tmp/pooled-pilot-reference
python pooled.py --series confirm --workers 4 --pilot-dir /tmp/pooled-pilot --out /tmp/pooled-confirm
python export_pooled.py --runs /tmp/pooled-confirm --out /tmp/pooled-confirm-reference
```

Use fresh output directories. `--prepare-only` checks the frozen sources and compiles the staged scripts without training. The new method receives 66 nonlinear fits and 125 fixed-hidden linear screens, but equal fit count is not equal runtime. All reported metrics require both independent audits. The original transfer results motivated this protocol but do not constitute confirmation of the new method. See reference/pilot for the complete exploratory result.

## Archived result and engineering utilities

Both the pilot and forty-split confirmation are complete. See [confirmation results](reference/confirm/README.md). The complete compact confirmation reference is included in `reference/confirm/complete_reference.zip`. Verify it without rerunning fits:

```sh
python verify_reference.py reference/confirm/complete_reference.zip
```

If the original driver and all its worker processes have stopped before a confirmation completes, the following command preserves partial logs and retries only unfinished planned jobs, with identical verified sources and seeds:

```sh
python resume_pooled.py --repo ../../../.. --runs /tmp/pooled-confirm --pilot-dir /tmp/pooled-pilot --reason "describe the interruption" --workers 4
```

The pooled path is an actual experimental implementation, not a default library optimizer or an API change. Retain both strategies until broader evidence supports a production default. No new manuscript results are required for this engineering PR.
