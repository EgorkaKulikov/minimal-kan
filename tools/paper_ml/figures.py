"""Render two paper figures from stored curve data without TeX or new experiments."""
import csv
import json
import math
from statistics import median
from .tables import read, rows, require


def export(out, number, records, fields, metadata, figure):
    stem = out / f'figure-{number}'
    stem.with_suffix('.json').write_text(json.dumps({'metadata': metadata, 'rows': records}, indent=2, allow_nan=False) + '\n')
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    figure.savefig(stem.with_suffix('.png'), dpi=180)
    figure.savefig(stem.with_suffix('.pdf'), metadata={'CreationDate': None, 'ModDate': None})


def derivatives(root, out, plt):
    source = root / 'experiments/input-derivatives/results/raw/full.jsonl'
    data = rows(source)
    reference = read(source.parent.parent / 'analysis.json')['analysis']['H6b_cells']
    delta = [-.35, -.20, -.05, .05, .20, .35]
    ns = [5, 10, 20, 40]
    records, by = [], {}
    for d in delta:
        target = f'f_T{d:+.2f}'
        for n in ns:
            record = {'target': target, 'delta_percent': int(round(d*100)), 'n': n}
            for method in ['B', 'T']:
                group = [r for r in data if r.get('job', {}).get('target') == target
                         and r['job'].get('n') == n and r['job'].get('variant') == method
                         and 'result' in r and not r['result'].get('diverged')
                         and isinstance(r['result'].get('e_prime'), (int, float))
                         and math.isfinite(r['result']['e_prime'])]
                require(len(group) == 5 and sorted(r['job']['seed'] for r in group) == list(range(1, 6)),
                        f'Derivative cell incomplete or duplicated: {target}/{method}/{n}')
                record['e'+method] = median(r['result']['e_prime'] for r in group)
            record['ratio_of_medians'] = record['eB'] / record['eT']
            ref = next(r for r in reference if r['target'] == target and r['n'] == n)
            for key, refkey in [('eB','eB'), ('eT','eT'), ('ratio_of_medians','r')]:
                require(math.isclose(record[key], ref[refkey], rel_tol=1e-13, abs_tol=1e-16), 'Derivative reference differs')
            records.append(record)
            by[d, n] = record
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), layout='constrained')
    for d, style in [(-.05, '-'), (.05, '--')]:
        for method, color, marker in [('B', 'tab:blue', 'o'), ('T', 'black', 's')]:
            axes[0].plot(ns, [by[d,n]['e'+method] for n in ns], color=color, marker=marker,
                         linestyle=style, label=f'{method}, {d:+.0%}')
    axes[0].set_xscale('log', base=2)
    axes[0].set_xticks(ns, labels=[str(n) for n in ns])
    axes[0].set_yscale('log')
    axes[0].set(xlabel='Number of intervals n', ylabel="Normalized input-derivative error", title='(a) Detuning by 5%')
    for n, color, marker in zip(ns, ['tab:blue', 'tab:orange', 'tab:green', 'tab:red'], ['o','s','^','D']):
        axes[1].plot([100*d for d in delta], [by[d,n]['ratio_of_medians'] for d in delta],
                     color=color, marker=marker, label=f'n = {n}')
    axes[1].axhline(1, color='gray', linewidth=.8)
    axes[1].set_yscale('log')
    axes[1].set(xlabel='Detuning (%)', ylabel='Median error B / median error T', title='(b) Ratio of median errors')
    for ax in axes:
        ax.grid(True, which='both', alpha=.2)
        ax.legend(fontsize=7)
    metadata = {'source': str(source.relative_to(root)), 'seeds': list(range(1,6)),
                'metric': 'sqrt(mean((predicted derivative - true derivative)^2)) / max(abs(true derivative))',
                'aggregation': 'median over seeds; panel b is ratio of medians, not median of ratios',
                'panel_a_deltas': [-.05,.05], 'reference_cells_verified': len(records),
                'ratio_above_one': sum(r['ratio_of_medians'] > 1 for r in records)}
    export(out, 1, records, ['target','delta_percent','n','eB','eT','ratio_of_medians'], metadata, fig)
    plt.close(fig)
    return metadata


def timing(root, out, plt):
    from minimal_kan_bench.suites.timing_e._t12c_analysis import load_times_p3, crossover_report
    from minimal_kan_bench.suites.timing_e._t12c_plan import GRID_1D
    source = root / 'experiments/edge-evaluation-cost/results/raw/time12c.jsonl'
    data = rows(source)
    selected = [r for r in data if r.get('protocol') in ['p3','p4'] and r.get('threads') == 1
                and r.get('prec') == 'f64' and r.get('valid') and r.get('final') and r.get('kind') == 'curve']
    keys = [(r['method'], r.get('family'), r['K'], r['d_in']) for r in selected]
    require(len(keys) == len(set(keys)), 'Duplicate final timing curve keys; inspect source order explicitly')
    _, med = load_times_p3(data, stat='med')
    _, low = load_times_p3(data, stat='min')
    planned = [{'kind':'curve', 'K':k, 'd_in':1} for k in GRID_1D]
    cross = crossover_report(low, planned)
    reference = read(source.parent.parent / 'analysis.json')['crossover']
    require(cross == reference, 'Minimum-based crossover differs from stored analysis')
    methods = [('phi_hat','T','Minimal spline'), ('bspl3_s',None,'Cubic B (sparse)'),
               ('cheb_loop',None,'Chebyshev (recurrence)'), ('cheb_vec',None,'Chebyshev (vectorized)'),
               ('fourier',None,'Fourier'), ('rbf',None,'Gaussian RBF')]
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), layout='constrained')
    common_k = None
    for method, family, label in methods:
        ks = sorted(k for m,f,k,d in med if (m,f,d) == (method,family,1))
        require(bool(ks) and (common_k is None or ks == common_k), 'Incomplete timing line')
        common_k = ks
        values = [med[method,family,k,1] for k in ks]
        for k, (fwd, fb) in zip(ks, values):
            require(fwd > 0 and fb > 0, 'Nonpositive timing')
            records.append(dict(method=method, family=family, K=k, d_in=1,
                                fwd_med_seconds=fwd, fb_med_seconds=fb,
                                fwd_med_ms=1000*fwd, fb_med_ms=1000*fb))
        for i, ax in enumerate(axes):
            ax.plot(ks, [1000*v[i] for v in values], marker='o', markersize=3, linewidth=1, label=label)
    for ax, title in zip(axes, ['(a) Forward pass', '(b) Forward + backward']):
        ax.set(xlabel='Expansion coefficients per edge K', ylabel='Time (ms)', title=title)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, which='both', alpha=.2)
        for base, color in [('cheb','tab:green'), ('fourier','tab:red'), ('rbf','tab:purple')]:
            k = cross['bases'][base]['K_star']
            if k is not None:
                ax.axvline(k, color=color, linestyle=':', linewidth=.8)
    axes[0].legend(fontsize=6)
    metadata = {'source': str(source.relative_to(root)), 'filter':
                {'protocol':['p3','p4'],'valid':True,'final':True,'threads':1,'prec':'f64','kind':'curve','d_in':1},
                'batch':4096, 'repetitions':30, 'curves':'stored median wall time in ms',
                'crossover':cross, 'crossover_statistic':'minimum wall time, forward + backward',
                'crossover_note':'Upper bounds where noisy smaller planned nodes were excluded; not read from median curves.',
                'accuracy_note':'Historical cost proxies; reproduction does not verify tolerance attainment by the exact timed features.'}
    export(out, 2, records, ['method','family','K','d_in','fwd_med_seconds','fb_med_seconds','fwd_med_ms','fb_med_ms'], metadata, fig)
    plt.close(fig)
    return metadata
