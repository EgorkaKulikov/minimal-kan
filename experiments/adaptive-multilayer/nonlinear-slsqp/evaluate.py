"""Reevaluate saved coefficients; do not fit or load archive outputs."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from provenance import MODES, PRE, STAGE3, require

LIMIT = 0.99
ATOL, RTOL = 1e-10, 1e-8
KINDS = ("ridge", "jump")
WEIGHTS = [0., 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
NAMES = ("B", "T2", "T4", "H1", "H3")


def truth(points, regime):
    a, b, g, k = (2., 1., 4., 3.) if regime == "matched" else (2.3, 1.2, 3.4, 2.7)
    x, y = points.T
    u = 0.43 * (np.sin(a*x) + y)
    v = 0.43 * (-x + np.sinh(b*y) / np.sinh(b))
    return np.sin(g*u + 0.2) + 0.6 * (np.cosh(k*v) - 1)


def samples(n, seed):
    return (2 * torch.rand(n, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)) - 1).numpy()


def unique_rows(data, keyed):
    rows = data["rows"]
    by_key = {keyed(row): row for row in rows}
    require(len(by_key) == len(rows), "Duplicate evaluation row")
    return by_key


class Models:
    def __init__(self, repo):
        sys.path.insert(0, str(repo / "src"))
        import minimal_kan.basis as basis
        require(Path(basis.__file__).resolve().is_relative_to(repo / "src"), "Unexpected basis import")
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        generators = (basis.Poly(), basis.LocalTrig(2.), basis.LocalTrig(4.), basis.LocalHyp(1.), basis.LocalHyp(3.))
        self.bases = [basis.MinimalSplineBasis.uniform(10, -1., 1., gen) for gen in generators]

    def dense(self, i, x):
        return self.bases[i].dense(torch.from_numpy(np.ascontiguousarray(x))).numpy()

    def design(self, x):
        return [[self.dense(i, x[:, j]) for j in range(2)] for i in range(5)]

    def hidden(self, design, state):
        h = np.asarray(state["h"], dtype=np.float64).reshape(2, 2, 12)
        spaces, pair = state["spaces"], state["pair"]
        require(len(spaces) == 4 and len(pair) == 2 and all(type(i) is int and 0 <= i < 5 for i in spaces + pair),
                "Invalid saved space indices")
        bound = np.max(np.abs(h[:, 0, :, None] + h[:, 1, None, :]))
        require(bound <= LIMIT + 1e-12 and np.max(abs(h[:, 0, :].sum(1) - h[:, 1, :].sum(1))) <= 1e-12,
                "Invalid saved feasible state")
        z = np.column_stack([sum(design[spaces[2*q+j]][j] @ h[q, j] for j in range(2)) for q in range(2)])
        require(np.max(abs(z)) <= LIMIT + 1e-12, "Hidden range exceeded on reevaluation")
        return z

    def output(self, z, pair):
        return np.column_stack([self.dense(i, z[:, q]) for q, i in enumerate(pair)])


def close(value, reference, key):
    require(abs(value - reference) <= ATOL + RTOL * abs(reference), f"Reevaluation mismatch {key}: {value} vs {reference}")


def reevaluate(repo, inputs):
    models = Models(repo)
    axis = np.linspace(-1, 1, 201)
    mesh = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    grid_design = models.design(mesh)
    truths = {regime: truth(mesh, regime) for regime in ("matched", "detuned")}
    panels, rows = defaultdict(list), []
    with torch.inference_mode():
        for (regime, seed), files in inputs.items():
            train, val, test = [samples(n, seed + off) for n, off in ((512, 0), (512, 100), (4096, 200))]
            ty, vy, ey = [truth(x, regime) for x in (train, val, test)]
            design = [models.design(x) for x in (train, val, test)]
            base_rows = unique_rows(files["results.json"], lambda r: r["mode"])
            regs = unique_rows(files["regularization_results.json"], lambda r: (r["mode"], r["kind"]))
            covs = unique_rows(files["coverage_results.json"], lambda r: (r["mode"], r["kind"]))
            expected = {(m, k) for m in MODES for k in KINDS}
            require(set(base_rows) == set(MODES) and set(covs) == expected and set(regs) == expected | {(m, "base") for m in MODES},
                    f"Incomplete evaluation rows: {seed}")
            for mode, state in files[PRE[2]].items():
                base = base_rows[mode]
                require(base["hidden_spaces"] == [NAMES[i] for i in state["spaces"]]
                        and base["spaces"] == [NAMES[i] for i in state["pair"]], f"Wrong model identity: {seed}/{mode}")
                zt, zv, ze = [models.hidden(d, state) for d in design]
                A, Av, Ae = [models.output(z, state["pair"]) for z in (zt, zv, ze)]
                outside = ((ze < zt.min(0)) | (ze > zt.max(0))).any(1)
                paths = [("base", "base", dict(state, weight=0), regs[mode, "base"])]
                for rule, name, records, field in (("validation", PRE[3], regs, "val"), ("coverage", PRE[4], covs, "score")):
                    saved = files[name]
                    for kind in KINDS:
                        candidates = saved["trace"][mode][kind]
                        chosen = saved["selected"][mode][kind]
                        require([r["weight"] for r in candidates] == WEIGHTS and chosen == min(candidates, key=lambda r: r[field]),
                                f"Wrong saved weight selection: {seed}/{mode}/{rule}/{kind}")
                        paths.append((rule, kind, chosen, records[mode, kind]))
                for rule, kind, chosen, record in paths:
                    key = (seed, mode, rule, kind)
                    c = np.asarray(chosen["c"], dtype=np.float64)
                    require(c.shape == (24,) and np.isfinite(c).all() and record["weight"] == chosen["weight"],
                            f"Invalid saved coefficients/weight: {key}")
                    error = np.abs(Ae @ c - ey)
                    train_rmse = float(np.sqrt(np.mean((A @ c - ty)**2)))
                    val_rmse = float(np.sqrt(np.mean((Av @ c - vy)**2)))
                    test_rmse = float(np.sqrt(np.mean(error**2)))
                    for name, value in (("train", train_rmse), ("val", val_rmse), ("test", test_rmse),
                                        ("max_abs_error", error.max()), ("total_squared_error", error @ error),
                                        ("outside_squared_error", error[outside] @ error[outside])):
                        close(value, record[name], (*key, name))
                    close(train_rmse, chosen["train"], (*key, "chosen train"))
                    close(val_rmse, chosen["val"], (*key, "chosen val"))
                    require(record["clip"] == 0 and record["outside_count"] == int(outside.sum()), f"Wrong test range counts: {key}")
                    if rule == "base":
                        close(test_rmse, base["test"], (*key, "base results"))
                    row = dict(regime=regime, seed=seed, mode=mode, rule=rule, kind=kind, weight=chosen["weight"],
                               train=train_rmse, val=val_rmse, test=test_rmse, hidden_spaces="/".join(base["hidden_spaces"]),
                               output_spaces="/".join(base["spaces"]), outside_count=int(outside.sum()))
                    if mode in STAGE3 and rule == "coverage" and kind == "jump":
                        zg = models.hidden(grid_design, state)
                        grid_error = np.abs(models.output(zg, state["pair"]) @ c - truths[regime])
                        panels[regime, mode].append(grid_error)
                        row.update(grid_rmse=float(np.sqrt(np.mean(grid_error**2))), grid_max_abs=float(grid_error.max()))
                    rows.append(row)
    grids = np.stack([np.stack([np.median(panels[r, m], axis=0).reshape(201, 201) for m in STAGE3])
                      for r in ("matched", "detuned")])
    return rows, axis, grids
