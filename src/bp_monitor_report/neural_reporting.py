"""Render the accepted Phase 3 raw comparison without new selection or fitting."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from .classical_utils import hash_file, read_json, write_json
from .neural_comparison import accepted_export, reference, require


def cells(values):
    return ' | '.join(f'{values[key]:.4f}' for key in ('SBP_MAE', 'DBP_MAE', 'weighted_MAE'))


def render(run, verification, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(run), 'Use a fresh separate report directory')
    accepted_export(run, verification)
    scores = read_json(run / 'metrics.json')
    selected = read_json(run / 'selection.json')
    baseline_run = Path(read_json(run / 'source_manifest.json')['inputs']['baseline']['run'])
    execution_path = baseline_run / 'execution_amendment.json'
    execution = read_json(execution_path)
    execution_counts = read_json(baseline_run / 'complete.json')['task_counts']
    classical = scores['classical'][selected['classical']]
    neural = scores['candidates'][selected['dnn']]
    hybrid = scores['hybrids'][selected['alpha_index']]
    lines = ['# Phase 3 — DNN comparison and raw hybrid', '',
        'The agreed 16-condition DNN pool is complete. All rows use the frozen '
        '720-subject / 2,896-record training split and 180-subject / 724-record validation split. '
        'Errors are recording-weighted, in mmHg: `WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE`.', '',
        f"The selected components are **{selected['classical']}** and **{selected['dnn']}**. "
        f"The selected raw blend is **{1-selected['alpha']:.1f} × classical + "
        f"{selected['alpha']:.1f} × DNN**. The same weight applies to SBP and DBP.", '',
        '| Raw pipeline | Validation SBP MAE | Validation DBP MAE | Validation WMAE |',
        '|---|---:|---:|---:|',
        f"| {selected['classical']}: {classical['name']} | {cells(classical['ensemble']['validation'])} |",
        f"| {selected['dnn']}: {neural['name']} | {cells(neural['main']['ensemble']['validation'])} |",
        f"| Selected hybrid | {cells(hybrid['validation'])} |", '',
        '## All eligible DNN conditions', '',
        'CNN seeds are 42/43/44; all other neural seeds are 0/1/2. Each ensemble averages '
        'the unrounded per-seed predictions in float64 before calculating errors. Selected '
        'epochs retain the original per-seed checkpoint rules. The fixed eight-epoch '
        'conditions remain eligible candidates.', '',
        '| Candidate | Architecture | Main policy | Epochs by ascending seed | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE |',
        '|---|---|---|---|---:|---:|---:|---:|']
    for key, item in scores['candidates'].items():
        epochs = ', '.join(str(item['epochs']['main'][str(seed)]) for seed in item['seeds'])
        policy = 'Fixed final' if item['main_policy'] == 'final' else 'Validation selected'
        lines.append(f"| {key} | {item['name']} | {policy} | {epochs} | "
                     f"{item['main']['ensemble']['train']['weighted_MAE']:.4f} | "
                     f"{cells(item['main']['ensemble']['validation'])} |")
    lines += ['', 'Condition IDs map to the frozen inventory: N03/N04 conditions 01, 02, 03, 04 '
        'use respectively 8 epochs/LR 0.002, 32 epochs/LR 0.002, 32 epochs/LR 0.004 and '
        '32 epochs/LR 0.008. N01 uses 15 epochs/LR 0.001; N02 uses 8 epochs/LR 0.002; '
        'N05–N10 use 32 epochs/LR 0.002.', '',
        '## Final-epoch supplements', '',
        'These 13 rows are supplements to the selected-policy comparison. Together with the '
        'three fixed-final main rows they preserve the original fixed-final checkpoint '
        'comparisons, using the report-standard float64 ensemble accumulation. The '
        'matched ablation studies retain their original primary interpretation; these rows '
        'are not additional candidates for raw component selection.', '',
        '| Candidate | Final epoch | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE |',
        '|---|---:|---:|---:|---:|---:|']
    for key, item in scores['candidates'].items():
        if item['main_policy'] == 'final':
            continue
        lines.append(f"| {key} | {item['epochs']['final'][str(item['seeds'][0])]} | "
                     f"{item['final']['ensemble']['train']['weighted_MAE']:.4f} | "
                     f"{cells(item['final']['ensemble']['validation'])} |")
    lines += ['', '## Selected condition per architecture', '',
              '| Architecture | Condition | Validation WMAE |', '|---|---|---:|']
    for architecture, key in selected['best_by_architecture'].items():
        value = scores['candidates'][key]['main']['ensemble']['validation']['weighted_MAE']
        lines.append(f'| {architecture} | {key} | {value:.4f} |')
    lines += ['', '## All raw blend weights', '',
              '| DNN weight | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE |',
              '|---:|---:|---:|---:|---:|']
    for row in scores['hybrids']:
        lines.append(f"| {row['alpha']:.1f} | {row['train']['weighted_MAE']:.4f} | {cells(row['validation'])} |")
    lines += ['', '## Provenance and interpretation', '',
        'Phase 3 adds two completed 15-epoch CNN training runs. An earlier seed-43 attempt '
        'stopped on a MATLAB-file decoding exception after 25 optimizer updates, before '
        'any completed epoch or checkpoint; it is preserved separately. Across attempts '
        'there were three training starts, two completed fits and one failed partial fit. '
        'A separate replay attempt failed before any fit on a decompression exception. '
        'The accepted CNN seed 42 and '
        '45 existing fusion-condition fits are reused, for 48 distinct DNN fits in the '
        'comparison. M5 controls are counted once. Saved-model exporters check checkpoint '
        'choices and prediction replay; the independent comparison verifier checks source '
        'bindings, all ensemble/metric/blend arithmetic, candidate coverage and selection.', '',
        'Family ties are resolved against the global minimum within 1e-9 mmHg by ascending '
        'architecture/candidate ID; tied blend minima use the lower DNN weight. All nine '
        'classical contenders are evaluated. C00 remains a reference. Selection uses '
        'validation raw WMAE only, and training metrics use clean evaluation-mode inference.', '',
        'The selected pair and raw weight are frozen for Phase 4. Subject averaging, round '
        'correction, high-BP stretching and uncertainty analysis have not been applied here. '
        'This is development selection on a repeatedly examined cohort, not independent '
        'test performance. The component pair is chosen by individual performance rather '
        'than an exhaustive search over all possible model pairs.', '',
        'Per-seed variability in `seed_spread.csv` is descriptive training-seed variation '
        'on the same cohort, not a confidence interval. Full-precision metrics and provenance '
        'are in `summary.json`; individual predictions remain in the local run directory.', '']
    metric_rows, spread_rows = [], []
    for key, item in scores['candidates'].items():
        for policy in ('main', 'final'):
            if policy == 'final' and item['main_policy'] == 'final':
                continue
            for partition in ('train', 'validation'):
                for seed in item['seeds']:
                    values = item[policy]['per_seed'][str(seed)][partition]
                    metric_rows.append(dict(candidate=key, policy=policy, partition=partition, seed=seed, **values))
                metric_rows.append(dict(candidate=key, policy=policy, partition=partition, seed='ensemble',
                                        **item[policy]['ensemble'][partition]))
                for metric in ('SBP_MAE', 'DBP_MAE', 'weighted_MAE'):
                    values = [item[policy]['per_seed'][str(seed)][partition][metric] for seed in item['seeds']]
                    mean = sum(values) / 3
                    spread_rows.append(dict(candidate=key, policy=policy, partition=partition, metric=metric,
                        mean=mean, std_population=(sum((value-mean)**2 for value in values)/3)**.5,
                        minimum=min(values), maximum=max(values)))
    summary = dict(scores, selection=selected, execution_amendment=execution,
                   execution_accounting=execution_counts,
                   source_artifacts={name: reference(path) for name, path in (
                       ('complete', run / 'complete.json'), ('verification', Path(verification)),
                       ('metrics', run / 'metrics.json'), ('selection', run / 'selection.json'),
                       ('execution_amendment', execution_path))})
    output.mkdir(parents=True)
    (output / 'README.md').write_text('\n'.join(lines))
    write_json(output / 'summary.json', summary)
    for name, rows in (('dnn_raw_metrics.csv', metric_rows), ('seed_spread.csv', spread_rows)):
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        (output / name).write_text(stream.getvalue())
    write_json(output / 'manifest.json', {
        'status': 'complete', 'study': 'report_comparison_v1', 'phase': 3,
        'source_artifacts': summary['source_artifacts'], 'renderer': reference(__file__),
        'files': {path.name: hash_file(path) for path in sorted(output.iterdir())},
        'dnn_metric_rows': len(metric_rows), 'seed_spread_rows': len(spread_rows),
        'distinct_policy_rows': 29})
    return {'output': str(output), 'selection': selected, 'dnn_metric_rows': len(metric_rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--verification', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.run, args.verification, args.output), indent=2))


if __name__ == '__main__':
    main()
