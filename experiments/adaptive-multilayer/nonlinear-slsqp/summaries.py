"""Numeric checks of the claims surrounding Table 6 and Figure 5."""

from collections import Counter

import numpy as np

from provenance import PRE, STAGE3

REGIMES = ("matched", "detuned")


def describe(x):
    return {k: float(v) for k, v in zip(("median", "q1", "q3", "max"), (*np.quantile(x, [.5, .25, .75], method="linear"), np.max(x)))}


def signs(delta, tie):
    return dict(lower=int(np.count_nonzero(delta < -tie)), tied=int(np.count_nonzero(abs(delta) <= tie)),
                higher=int(np.count_nonzero(delta > tie)))


def summaries(rows, inputs, grids):
    lookup = {(r["regime"], r["seed"], r["mode"], r["rule"], r["kind"]): r for r in rows}
    table, text, statuses = [], {}, Counter()
    for file in inputs.values():
        statuses.update(str(r.get("termination", r.get("status", "missing"))) for group in file[PRE[0]].values() for r in group)
    for ri, regime in enumerate(REGIMES):
        seeds = [seed for reg, seed in inputs if reg == regime]
        stats, base_test, val_test, win, coverage, mixed = {}, {}, {}, {}, {}, {}
        for mi, mode in enumerate(STAGE3):
            primary = [lookup[regime, seed, mode, "coverage", "jump"] for seed in seeds]
            x = base_test[mode] = np.array([r["test"] for r in primary])
            y = val_test[mode] = np.array([lookup[regime, seed, mode, "validation", "jump"]["test"] for seed in seeds])
            stats[mode] = describe(x)
            table.append(dict(regime=regime, mode=mode, n=len(seeds), **{k: 1e3*v for k, v in stats[mode].items()}))
            mixed[mode] = sum(len(set(r["hidden_spaces"].split("/"))) > 1 for r in primary)
            coverage[mode] = dict(**signs(x-y, 1e-12), median_paired_delta=float(np.median(x-y)),
                                  without_coverage=describe(y), with_coverage=stats[mode],
                                  without_max_seed=seeds[int(np.argmax(y))], with_max_seed=seeds[int(np.argmax(x))])
            if mi >= 2:
                win[mode] = dict(
                    with_coverage_vs_common=signs(x-base_test[STAGE3[0]], 1e-13),
                    with_coverage_vs_polynomial=signs(x-base_test[STAGE3[1]], 1e-13),
                    without_coverage_vs_common=signs(y-val_test[STAGE3[0]], 1e-13),
                    without_coverage_vs_polynomial=signs(y-val_test[STAGE3[1]], 1e-13),
                    grid_vs_common=signs(grids[ri, mi]-grids[ri, 0], 0.))
        text[regime] = dict(n=len(seeds), pairwise=win, coverage=coverage, mixed_hidden=mixed,
                            frozen_below_reselected_median=stats[STAGE3[3]]["median"] < stats[STAGE3[2]]["median"])
    total_wins = {mode: {k: sum(text[reg]["pairwise"][mode][k]["lower"] for reg in REGIMES)
                         for k in text[REGIMES[0]]["pairwise"][mode] if not k.startswith("grid")}
                  for mode in STAGE3[2:]}
    cost_items = ("independent_nfev", "common_budget_nfev", "stage2_nfev", "stage3_nfev", "stage3_calls", "stage3_screen_ls")
    costs = [dict(regime=regime, seed=seed, **{k: file["results.json"][k] for k in cost_items if k in file["results.json"]})
             for (regime, seed), file in inputs.items()]
    return table, dict(rmse_units="unscaled", regimes=text, total_wins=total_wins,
                       saved_candidate_status_counts=dict(statuses), cost_by_split=costs)
