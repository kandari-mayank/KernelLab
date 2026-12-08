"""Small offline bootstrap CART forest for log kernel latency (NumPy only)."""
import csv
import json
import math
from statistics import mean, median

import numpy as np


def features(shape, dtype, layout, cfg):
    if dtype != 'fp16' or layout not in ('row', 'transposed'):
        raise ValueError('Supported inputs are FP16 with row or transposed B')
    m, n, k = shape
    bm, bn, bk = (int(cfg[name]) for name in ('bm', 'bn', 'bk'))
    return [*np.log2([m, n, k]), int(dtype == 'fp16'), int(layout == 'transposed'),
            bm, bn, bk, int(cfg['warps']), int(cfg['stages']),
            math.ceil(m / bm) * math.ceil(n / bn), math.ceil(k / bk)]


def fit(rows, seed=43, trees=40):
    x = np.array([features(r['shape'], r['dtype'], r['layout'], r) for r in rows])
    y = np.log([r['latency_us'] for r in rows])
    if not len(y) or not np.isfinite(y).all():
        raise ValueError('Expected positive finite measured latencies')
    rng = np.random.default_rng(seed)

    def node(indices, depth):
        target = y[indices]
        if depth == 9 or len(indices) < 4 or np.ptp(target) == 0:
            return float(target.mean())
        best = None
        best_loss = np.inf
        varying = np.flatnonzero(np.ptp(x[indices], axis=0))
        for col in rng.choice(varying, min(4, len(varying)), replace=False):
            order = indices[np.argsort(x[indices, col], kind='stable')]
            values = x[order, col]
            cuts = np.flatnonzero(values[:-1] != values[1:]) + 1
            cuts = cuts[(cuts >= 2) & (len(order) - cuts >= 2)]
            if not len(cuts):
                continue
            sums = y[order].cumsum()
            # Total sum of squares is constant across candidate splits.
            losses = -(sums[cuts-1]**2 / cuts + (sums[-1]-sums[cuts-1])**2 / (len(order)-cuts))
            pos = losses.argmin()
            if losses[pos] < best_loss:
                best_loss = losses[pos]
                cut = cuts[pos]
                best = int(col), float((values[cut-1] + values[cut])/2), order[:cut], order[cut:]
        if best is None:
            return float(target.mean())
        col, split, left, right = best
        return [col, split, node(left, depth+1), node(right, depth+1)]

    return [node(rng.integers(len(y), size=len(y)), 0) for _ in range(trees)]


def predict(forest, vector):
    leaves = []
    for branch in forest:
        while isinstance(branch, list):
            col, cut, left, right = branch
            branch = left if vector[col] <= cut else right
        leaves.append(branch)
    return math.exp(mean(leaves))


def validate_folds(rows):
    predictions = []
    for held in sorted({r['shape'] for r in rows}):
        training = [r for r in rows if r['shape'] != held]
        forest = fit(training)
        for r in rows:
            if r['shape'] == held:
                predicted = predict(forest, features(held, r['dtype'], r['layout'], r))
                predictions.append(dict(M=held[0], N=held[1], K=held[2], layout=r['layout'],
                                        config_id=r['config_id'], actual_us=r['latency_us'],
                                        predicted_us=predicted))
    return predictions


def train(directory):
    with (directory / 'training.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r['shape'] = tuple(int(r[d]) for d in ('M','N','K'))
        r['latency_us'] = float(r['latency_us'])
        if (min(r['shape']) <= 0 or not math.isfinite(r['latency_us']) or r['latency_us'] <= 0
                or r.get('source', 'measured') != 'measured'):
            raise ValueError('Expected measured rows with positive dimensions and finite positive timings')
    shapes = sorted({r['shape'] for r in rows})
    devices = {r['device'] for r in rows}
    if len(shapes) < 3 or len(devices) != 1:
        raise ValueError('Expected at least three training shapes on one GPU')
    predictions = validate_folds(rows)
    with (directory / 'forest_validation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    from time import perf_counter
    start = perf_counter()
    forest = fit(rows)
    model = dict(device=devices.pop(), training_shapes=shapes, trees=forest,
                 fit_ms=(perf_counter()-start)*1000, training_rows=len(rows))
    (directory / 'forest.json').write_text(json.dumps(model, allow_nan=False), encoding='utf-8')
    errors = [abs(r['predicted_us']-r['actual_us']) for r in predictions]
    print(f'{len(shapes)} entire-shape folds, {len(rows)} rows, MAE {mean(errors):.3f} us; '
          f'median absolute percentage error {median(100*e/r["actual_us"] for e,r in zip(errors,predictions)):.2f}%')
