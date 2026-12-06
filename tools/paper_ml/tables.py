"""Current-paper tables calculated from retained records, not printed table bodies."""
from decimal import Decimal, ROUND_FLOOR
import csv
import json
import math
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def scientific(value):
    mantissa, exponent = f'{value:.2e}'.split('e')
    return rf'${mantissa}\times10^{{{int(exponent)}}}$'


def escape(text):
    for old, new in [('&', r'\&'), ('_', r'\_'), ('%', r'\%'), ('#', r'\#')]:
        text = str(text).replace(old, new)
    return text


def table(out, number, fields, records, headers, cells, caption, metadata):
    stem = out / f'table-{number}'
    stem.with_suffix('.json').write_text(json.dumps({'caption': caption, 'metadata': metadata,
                                                   'rows': records}, indent=2, allow_nan=False) + '\n')
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key) for key in fields})
    body = ['% Generated from raw data; do not edit.', r'\begin{table}[htbp]', r'\centering',
            '\\caption{' + caption + '}', '\\begin{tabular}{' + 'l' * len(headers) + '}',
            r'\hline', ' & '.join(headers) + r' \\', r'\hline']
    body += [' & '.join(row) + r' \\' for row in cells]
    body += [r'\hline', r'\end{tabular}', r'\end{table}', '']
    stem.with_suffix('.tex').write_text('\n'.join(body))


def table_one(root, out, verified):
    raw = root / 'experiments/heterogeneous-edges/results/raw'
    old = read(raw / 'E12-hetero.json')['H_A']['mix2']['rows']
    scan = read(raw / 'E12-revision.json')['M2_dense_scan']['10']
    reference = read(raw.parent / 'analysis.json')
    records = []
    for key, name in [('hetero', 'Independent prescribed spaces'), ('hetero-wrong', 'Swapped spaces')]:
        value = old[key]['by_n']['10']['rel_l2']
        require(value == reference['H_A']['mix2']['rows'][key]['by_n']['10']['rel_l2'], 'Historical row differs')
        specs = '/'.join(f'{s[0]}_{s[1]:g}' for s in old[key]['specs'])
        records.append(dict(configuration=name, n=10, spaces=specs, error=value,
                            selection='prescribed', validation_error=None))
    records.insert(1, dict(configuration='Best common space', n=10,
                          spaces=scan['best_name'] + '/' + scan['best_name'], error=scan['best_value'],
                          selection='minimum over 49 candidates on the evaluation points', validation_error=None))
    require(scan == reference['M2_dense_scan']['10'], 'Historical common scan differs')
    for key, name in [('common', 'Best common space'), ('independent', 'Independent selected spaces')]:
        r = verified['evaluation'][key]
        records.append(dict(configuration=name, n=20, spaces='/'.join(f'{s[0]}_{s[1]:g}' for s in r['specs']),
                            error=r['test_rel_l2'], selection='independent validation; test once; no refit',
                            validation_error=r['validation_rel_l2']))
    caption = ('Common and independent generating spaces. Relative discrete $L_2$ error. '
               'At $n=10$ the common space is selected on the evaluation points; '
               'at $n=20$ common and independent spaces are selected on the same independent '
               'validation sample (9 and 81 candidates), then tested without refitting.')
    cells = [[escape(r['configuration']), str(r['n']), escape(r['spaces']), scientific(r['error'])] for r in records]
    table(out, 1, ['configuration', 'n', 'spaces', 'error', 'selection', 'validation_error'], records,
          ['Configuration', '$n$', 'Spaces', 'Relative error'], cells, caption,
          {'historical_n10': True, 'n20_validation_selected': True, 'metric': 'relative_discrete_L2'})


def table_two(out, analysis):
    names = {'B': 'Quadratic B-splines', 'best_poly': 'Best polynomial basis', 'cheb': 'Chebyshev',
             'fourier': 'Fourier', 'fourier_per': 'Periodic Fourier', 'rbf': 'Gaussian RBF'}
    lookup = {(r['method'], r['eps']): r for r in analysis['summary']}
    records, cells = [], []
    require(len(lookup) == 12, 'Expected twelve uniform-comparison rows')
    for method, name in names.items():
        for eps in [1e-3, 1e-5]:
            r = dict(lookup[method, eps])
            require(r['X'] == 0 and r['n'] == 12 and r['W']+r['L']+r['T'] == 12, 'Incomplete summary')
            lower = r['median_lower']
            if r['median_status'] == 'exact':
                require(r['median_upper'] == lower and math.isfinite(lower), 'Invalid exact median')
                display = f'{lower:.2f}'
            else:
                require(r['median_status'] == 'lower_bound', 'Unprintable median interval')
                floor = Decimal(str(lower)).quantize(Decimal('.01'), rounding=ROUND_FLOOR)
                display = rf'$\ge {floor}$'
            r['display_median'] = display
            records.append(r)
            cells.append([name, scientific(eps), f"{r['W']}/{r['L']}/{r['T']}", display])
    caption = ('Subsequent uniform descriptive analysis of twelve related mixed targets. '
               r'$\rho=P_\varepsilon(\mathrm{comparison})/P_\varepsilon(\mathrm{minimal})$; '
               '$P$ counts expansion coefficients, not all model parameters. '
               'Grid-resolution ties and censored lower bounds use identical rules for every method. '
               'Lower bounds are rounded down; they are not exact medians.')
    table(out, 2, ['method', 'eps', 'W', 'L', 'T', 'X', 'n', 'median_lower', 'median_upper', 'median_status',
                  'display_median'], records, ['Comparison', r'$\varepsilon$', 'W/L/T', r'Median $\rho$'],
          cells, caption, {'analysis': 'subsequent uniform analysis; not the historical mkbench protocol'})


def table_three(root, out, verified):
    import numpy as np
    package = root / 'experiments/structure-classes/paper-validation80'
    original = read(package / 'reference/result.json')
    config = read(package / 'config.json')
    require(all(r['n_parameters'] == config['model_parameter_count'] for r in original['rows']),
            'Training coefficient count differs from protocol')
    records, cells = [], []
    targets = [('sep2d_harm', 'Separable harmonic product'), ('comp2d_harm', 'Compositional target')]
    variants = ['B', 'T4', 'H3', 'cubic']
    for target, name in targets:
        row = {'target': target, 'description': name}
        cell = [name]
        for variant in variants:
            runs = [r for r in original['rows'] if r['cell']['target'] == target and r['cell']['variant'] == variant]
            require(len(runs) == 10 and sorted(r['cell']['seed'] for r in runs) == list(range(1, 11)), 'Bad training seeds')
            values = [r['test_rmse'] for r in runs]
            group = next(g for g in verified['groups'] if g['target'] == target and g['variant'] == variant)['test_rmse']
            require(float(np.median(values)) == group['median'], 'Training median differs from replay')
            require(list(np.quantile(values, [.25, .75])) == [group['q25'], group['q75']], 'Training quartiles differ')
            row[variant] = group['median']
            row[variant+'_q25'] = group['q25']
            row[variant+'_q75'] = group['q75']
            row[variant+'_iqr'] = group['iqr']
            cell.append(scientific(group['median']))
        records.append(row)
        cells.append(cell)
    caption = ('Median final-test RMSE over ten initializations per configuration. '
               f"Architecture ${config['widths']}$, {config['model_parameter_count']} expansion coefficients, "
               f"{config['epochs']}-epoch cap. "
               f"States are selected using an independent validation sample; all {len(original['rows'])} selections "
               f"are sealed before test evaluation. In {verified['budget_edge_cells']} runs the selected state is the last checked state; "
               'this is a fixed-budget comparison, not a convergence claim.')
    fields = ['target', 'description'] + [v+s for v in variants for s in ['', '_q25', '_q75', '_iqr']]
    table(out, 3, fields, records, ['Target', 'Quadratic B', r'$\mathcal T_4$', r'$\mathcal H_3$', 'Cubic B'],
          cells, caption, {'selection': 'validation', 'test_groups': 8, 'runs': 80,
                           'budget_edge_runs': verified['budget_edge_cells'],
                           'csv_json_quartiles': 'Retained per-method quartiles; TeX matches the current median table.'})


def table_four(root, out):
    source = root / 'experiments/forecasting-calendar-edges/results/raw/full.jsonl'
    data = rows(source)
    reference = read(source.parent.parent / 'analysis.json')['cell_stats']['med']
    methods = ['A', 'B', 'C', 'D', 'DLinear']
    records, cells = [], []
    for dataset in ['ETTh1', 'ETTm1']:
        for horizon in [96, 192, 336, 720]:
            row = {'dataset': dataset, 'horizon': horizon}
            counts = set()
            for method in methods:
                group = [r for r in data if r.get('dataset') == dataset and r.get('horizon') == horizon
                         and r.get('method') == method and r.get('lradj') == 'type1' and r.get('epochs') == 10
                         and r.get('returncode') == 0 and not r.get('nan', False)
                         and isinstance(r.get('mse'), (int, float)) and math.isfinite(r['mse'])]
                require(len(group) == 10 and sorted(r['seed'] for r in group) == list(range(1, 11)), 'Bad forecasting seeds')
                counts.update(r['n_test'] for r in group)
                value = median(r['mse'] for r in group)
                require(math.isclose(value, reference[f'{dataset}|{horizon}|{method}'], rel_tol=1e-14), 'Forecast median differs')
                row[method] = value
            require(len(counts) == 1, 'Forecast test-window counts differ')
            row['n_test'] = counts.pop()
            records.append(row)
            cells.append([dataset, str(horizon)] + [f'{row[m]:.3f}' for m in methods])
    caption = ('Median MSE over ten seeds, type1 schedule and at most ten epochs. '
               'Stored own-model and DLinear runs only; no external as-reported baselines or supplementary schedules. '
               'A: calendar KAN with trigonometric edges; B: polynomial calendar edges; '
               'C: no calendar block; D: linear Fourier calendar-feature block.')
    table(out, 4, ['dataset', 'horizon', *methods, 'n_test'], records, ['Dataset', 'Horizon', *methods], cells,
          caption, {'statistic': 'median MSE', 'groups': 40, 'seed_count': 10, 'raw': str(source.relative_to(root))})
