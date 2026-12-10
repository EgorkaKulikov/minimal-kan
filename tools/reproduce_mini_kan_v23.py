#!/usr/bin/env python3
"""Rebuild the Mini-KAN v23 tables and experimental figure data without training."""

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TABLES = tuple(f'table-{i}' for i in range(2, 8))
FIGURES = ('figure-4', 'figure-5', 'figure-6')


def export_rows(target, concrete_replay):
    if target in ('table-2', 'table-3', 'table-4', 'figure-4'):
        from mini_kan_v23 import synthetic

        return synthetic.export(ROOT, target)
    if target in ('table-5', 'table-6'):
        from mini_kan_v23 import multilayer

        return multilayer.export(ROOT, target)
    from mini_kan_v23 import concrete

    return concrete.export(ROOT, target, concrete_replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('tables', *TABLES, *FIGURES))
    parser.add_argument('--out', required=True, type=Path, help='Directory for generated files')
    parser.add_argument('--concrete-replay', type=Path, help='Read five rerun JSON files instead of the archive')
    args = parser.parse_args()
    if args.concrete_replay and args.target not in ('table-7', 'figure-6'):
        parser.error('--concrete-replay requires table-7 or figure-6')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.target == 'figure-5':
        from mini_kan_v23.error_maps import export_error_maps

        for path in export_error_maps(ROOT, args.out):
            print(path)
        return
    targets = TABLES if args.target == 'tables' else (args.target,)
    for target in targets:
        for name, rows in export_rows(target, args.concrete_replay).items():
            path = args.out / name
            with path.open('w', encoding='utf-8', newline='') as stream:
                csv.writer(stream, lineterminator='\n').writerows(rows)
            print(path)


if __name__ == '__main__':
    main()
