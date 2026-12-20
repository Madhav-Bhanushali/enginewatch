"""EngineWatch temporal CNN experiment. Run on Kaggle with the FD001 text files attached."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

SENSORS = np.array([2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]) + 4
WINDOW = 30
SEEDS = (17, 29, 61)


def windows(rows, mean, scale):
    """Only observed history enters each left-padded window."""
    z = ((rows[:, SENSORS] - mean) / scale).astype(np.float32)
    x = np.column_stack([z, rows[:, 1].astype(np.float32) / 200])
    x = np.pad(x, ((WINDOW - 1, 0), (0, 0)), mode='edge')
    return np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)


def predict(train_x, train_y, eval_x, seed, epochs=32, late_weight=1.0):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(train_x.size(1), 48, 5, padding=2), nn.SiLU(),
        nn.Conv1d(48, 48, 5, padding=4, dilation=2), nn.SiLU(),
        nn.Conv1d(48, 32, 3, padding=4, dilation=4), nn.SiLU(),
        nn.AdaptiveAvgPool1d(3), nn.Flatten(),
        nn.Linear(96, 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 1),
    ).to(train_x.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        for batch in torch.randperm(len(train_y), device=train_x.device).split(256):
            pred = net(train_x[batch]).flatten()
            target = train_y[batch] / 100
            losses = nn.functional.smooth_l1_loss(pred, target, beta=0.2, reduction="none")
            loss = (losses * torch.where(pred > target, late_weight, 1.0)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
    with torch.no_grad():
        return (100 * net.eval()(eval_x).flatten()).clamp_min(0).cpu().numpy()


def main(root=Path('/kaggle/input'), output=Path('/kaggle/working')):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU accelerator for this experiment.')
    files = {n: next(root.rglob(n + '_FD001.txt')) for n in ('train', 'test', 'RUL')}
    train, test, truth = (np.loadtxt(files[k]) for k in ('train', 'test', 'RUL'))
    assert train.shape == (20631, 26) and test.shape == (13096, 26) and truth.shape == (100,)
    rng = np.random.default_rng(42)
    ids = rng.permutation(np.arange(1, 101))
    fit, cal = np.sort(ids[:75]), np.sort(ids[75:])
    fit_rows = train[np.isin(train[:, 0], fit)][:, SENSORS]
    mean, scale = fit_rows.mean(0), fit_rows.std(0)
    train_x, train_y, eval_x, cal_y, cycles = [], [], [], [], []
    for i in fit:
        rows = train[train[:, 0] == i]
        train_x.append(windows(rows, mean, scale)[WINDOW-1:])
        train_y.append(len(rows) - rows[WINDOW-1:, 1])
    for i in cal:
        rows = train[train[:, 0] == i]
        stop = int(rng.integers(WINDOW, len(rows)))
        eval_x.append(windows(rows[:stop], mean, scale)[-1])
        cal_y.append(len(rows) - stop)
    for i in range(1, 101):
        rows = test[test[:, 0] == i]
        eval_x.append(windows(rows, mean, scale)[-1])
        cycles.append(len(rows))
    x, y, xe = [torch.tensor(a, dtype=torch.float32, device='cuda') for a in
                (np.concatenate(train_x), np.concatenate(train_y), np.stack(eval_x))]
    print('GPU:', torch.cuda.get_device_name(), 'training windows:', len(x), flush=True)
    # Repeat the baseline under the same runtime and seed as the asymmetric intervention.
    output.mkdir(parents=True, exist_ok=True)
    for weight, tag in [(1.0, "reference"), (2.0, "asymmetric")]:
        predictions = np.stack([predict(x, y, xe, seed, late_weight=weight) for seed in SEEDS])
        export(predictions, weight, tag, output, train, fit, cal, cal_y, cycles, truth, files, len(x))


def export(predictions, weight, tag, output, train, fit, cal, cal_y, cycles, truth, files, n_windows):
    folder = output / tag
    folder.mkdir(parents=True, exist_ok=True)
    output = folder
    ensemble = predictions.mean(0)
    residuals = np.abs(ensemble[:len(cal)] - cal_y)
    radius = float(np.sort(residuals)[int(np.ceil(0.90 * (len(cal) + 1))) - 1])
    p = ensemble[len(cal):]
    errors = p - truth
    metrics = dict(gpu=torch.cuda.get_device_name(), seeds=SEEDS, epochs=32,
                   n_train_engines=len(fit), n_calibration=len(cal), n_test=len(truth),
                   train_windows=n_windows, late_weight=weight, torch_version=torch.__version__,
                   cuda_version=torch.version.cuda, numpy_version=np.__version__, fit_ids=fit.tolist(),
                   mae=float(np.abs(errors).mean()),
                   rmse=float(np.sqrt(np.mean(errors**2))),
                   radius=radius, coverage=float(np.mean(np.abs(errors) <= radius)),
                   seed_mae=[float(np.mean(np.abs(row[len(cal):] - truth))) for row in predictions],
                   hashes={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()})
    print(json.dumps(metrics), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cnn_metrics.json').write_text(json.dumps(metrics, indent=2))
    with (output / 'cnn_calibration.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['engine_id', 'cycle', 'actual_rul', 'predicted_rul', 'absolute_error'])
        for i, j in enumerate(cal):
            stop = int(np.sum(train[:, 0] == j)) - cal_y[i]
            writer.writerow([j, stop, cal_y[i], float(ensemble[i]), residuals[i]])
    with (output / 'seed_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['engine_id'] + [f'seed_{seed}' for seed in SEEDS])
        writer.writerows(zip(range(1, 101), *predictions[:, len(cal):]))
    with (output / 'cnn_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['engine_id','cycle','actual_rul','predicted_rul','lower_90','upper_90'])
        writer.writerows(zip(range(1,101),cycles,truth,p,np.maximum(p-radius,0),p+radius))


if __name__ == '__main__':
    main()
