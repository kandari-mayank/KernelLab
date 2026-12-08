"""Evaluate a lightweight kernel selector with leave-one-workload-out testing.

Requires only the Python standard library for CSV output; matplotlib is optional.

This script *analyzes existing, real benchmark measurements*. It does not run
new GPU kernels. The top-3 strategy simulates which measured candidates would
have been tested online; the CSV's full sweep is used only as evaluation truth.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median, mean


def read_data(path: Path):
    groups = defaultdict(lambda: defaultdict(list))
    baselines = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = {'M','N','K','precision','device','config_id','latency_us','torch_latency_us'}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing CSV columns: {sorted(missing)}')
        for row in reader:
            try:
                m, n, k = (int(row[x]) for x in ('M','N','K'))
                value = float(row['latency_us'])
                reference = float(row['torch_latency_us'])
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{path}:{reader.line_num}: invalid dimensions or latency') from exc
            if min(m,n,k) <= 0 or not math.isfinite(value) or not math.isfinite(reference) or value <= 0 or reference <= 0:
                raise ValueError(f'{path}:{reader.line_num}: dimensions and latencies must be positive and finite')
            cfg = (row['config_id'] or '').strip()
            if not cfg or not row['device'] or not row['precision']:
                raise ValueError(f'{path}:{reader.line_num}: missing configuration, device or precision')
            key = (row['device'], row['precision'], m, n, k)
            groups[key][cfg].append(value)
            baselines[key].append(reference)
    samples = {}
    for key, configs in groups.items():
        samples[key] = {
            'config_latencies': {name: median(v) for name, v in configs.items()},
            'torch_us': median(baselines[key]),
        }
    return samples


def feature(key):
    _, _, m, n, k = key
    # Log axes let a doubling in any dimension contribute an equal distance.
    return (math.log2(m), math.log2(n), math.log2(k))


def nearest_neighbor_scores(test_key, training, neighbor_count=3):
    target = feature(test_key)
    neighbors = sorted((math.dist(feature(key), target), key) for key in training)
    weighted_sum = defaultdict(float)
    weights = defaultdict(float)
    for distance, key in neighbors[:neighbor_count]:
        w = 1.0 / (0.25 + distance)
        row = training[key]
        for cfg, latency in row['config_latencies'].items():
            weighted_sum[cfg] += w * math.log(latency / row['torch_us'])
            weights[cfg] += w
    return {cfg: value / weights[cfg] for cfg, value in weighted_sum.items()}


def evaluate(samples, shortlist: int, fixed: str):
    results = []
    if len(samples) < 3:
        raise ValueError('Need at least 3 different workloads to evaluate held-out shapes. Try --profile quick or full.')
    for test_key, test_row in sorted(samples.items()):
        device, precision, m, n, k = test_key
        train = {key: row for key, row in samples.items() if key != test_key and key[:2] == test_key[:2]}
        if len(train) < 2:
            print(f'Skipping {test_key}: fewer than two other training shapes.', file=sys.stderr)
            continue
        scores = nearest_neighbor_scores(test_key, train)
        if len(scores) < shortlist:
            print(f'Skipping {test_key}: insufficient training candidates for top-{shortlist}.', file=sys.stderr)
            continue
        ranked = sorted(scores, key=lambda c: (scores[c], c))
        shortlisted = ranked[:shortlist]

        # Reveal held-out results only after predictions are frozen. A missing
        # row cannot establish either an elapsed latency or a successful trial.
        measured = test_row['config_latencies']
        known = set().union(*(row['config_latencies'] for row in train.values()))
        missing = (known | {fixed}) - measured.keys()
        if missing:
            print(f'Skipping {test_key}: incomplete sweep, missing {sorted(missing)}; '
                  f'frozen shortlist {shortlisted}.', file=sys.stderr)
            continue
        selected = min(shortlisted, key=measured.get)
        oracle = min(measured, key=lambda c: (measured[c], c))
        selected_us, oracle_us, fixed_us = measured[selected], measured[oracle], measured[fixed]
        result = dict(device=device, precision=precision, M=m, N=n, K=k,
                      training_shapes=len(train), fixed_candidates=1,
                      total_candidates=len(measured), shortlisted=len(shortlisted),
                      predicted_top_config=shortlisted[0],
                      shortlist_configs=';'.join(shortlisted), selected_config=selected,
                      oracle_config=oracle, fixed_config=fixed,
                      torch_us=test_row['torch_us'], fixed_us=fixed_us,
                      selected_us=selected_us, oracle_us=oracle_us,
                      slowdown_vs_oracle_pct=round(100 * (selected_us / oracle_us - 1), 3),
                      speedup_vs_fixed=round(fixed_us / selected_us, 4),
                      speedup_vs_torch=round(test_row['torch_us']/selected_us, 4),
                      candidate_reduction_pct=round(100 * (1 - shortlist / len(measured)), 2))
        results.append(result)
    return results


def chart(rows, path: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Skipping chart: matplotlib not installed.')
        return
    names = [f"{r['M']}x{r['N']}x{r['K']}" for r in rows]
    xs = list(range(len(rows)))
    width = 0.26
    plt.figure(figsize=(max(8, 1.4 * len(xs)), 4.5))
    counts = {r['total_candidates'] for r in rows}
    exhaustive_label = f'Exhaustive ({counts.pop()})' if len(counts) == 1 else 'Exhaustive (all)'
    plt.bar([x-width for x in xs], [r['fixed_us'] for r in rows], width, color='#707987',
            label=f"Fixed {rows[0]['fixed_config']} (1)")
    plt.bar(xs, [r['selected_us'] for r in rows], width, color='#007c83',
            label=f"Shortlist ({rows[0]['shortlisted']})")
    plt.bar([x+width for x in xs], [r['oracle_us'] for r in rows], width, color='#df9342', label=exhaustive_label)
    plt.xticks(xs, names, rotation=32, ha='right')
    plt.ylabel('Measured kernel latency (µs)')
    plt.xlabel('Held-out shape (M × N × K)')
    plt.title('Kernel execution after configuration selection')
    plt.legend(title='Configurations evaluated per shape', loc='upper left')
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=165)
    plt.close()
    print(f'Wrote plot: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('measurements.csv'))
    p.add_argument('--output', type=Path, default=Path('comparison.csv'))
    p.add_argument('--plot', type=Path, default=Path('comparison.png'))
    p.add_argument('--shortlist', type=int, default=3)
    p.add_argument('--fixed', default='C04')
    a = p.parse_args()
    if a.shortlist < 1:
        p.error('--shortlist must be >=1')
    dataset = read_data(a.input)
    results = evaluate(dataset, a.shortlist, a.fixed)
    if not results:
        raise SystemExit('No comparable held-out folds. See the diagnostics above.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f'Wrote {len(results)} held-out evaluations: {a.output}')
    print(f'Mean slowdown vs exhaustive best: {mean(r["slowdown_vs_oracle_pct"] for r in results):.2f}%')
    print(f'Mean candidate count reduction: {mean(r["candidate_reduction_pct"] for r in results):.1f}%')
    print(f"Geometric-mean execution speedup vs fixed: {geometric_mean(r['fixed_us']/r['selected_us'] for r in results):.4f}x")
    print(f"Geometric-mean latency ratio vs exhaustive: {geometric_mean(r['selected_us']/r['oracle_us'] for r in results):.4f}x")
    for label, field in [('Fixed', 'fixed_candidates'), ('Shortlist', 'shortlisted'), ('Exhaustive', 'total_candidates')]:
        print(f'{label} configurations evaluated across held-out folds: {sum(r[field] for r in results)}')
    print('Counts replay recorded trials. Fixed uses one configuration without a search. Wall-clock tuning time was not measured.')
    chart(results, a.plot)


if __name__ == '__main__':
    main()
