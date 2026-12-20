"""Generate a portable, network-free browser viewer from the benchmark artifacts."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / 'results' / name).open(encoding='utf-8') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def build():
    rows = read_csv('predictions.csv')
    cnn = read_csv('cnn_predictions.csv')
    if len(rows) != 100 or len(cnn) != len(rows):
        raise ValueError("Expected 100 paired engines")
    records = []
    for i, (r, c) in enumerate(zip(rows, cnn), 1):
        if r['engine_id'] != i or any(r[k] != c[k] for k in ['engine_id', 'actual_rul', 'cycle']):
            raise ValueError(f"Unpaired engine {i}")
        records.append([i, r['cycle'], r['actual_rul'], r['predicted_rul'], c['predicted_rul'],
                        r['age_baseline_rul'], r['lower_90'], r['upper_90'], c['lower_90'], c['upper_90']])
    source = (ROOT / 'viewer.html.in').read_text(encoding='utf-8')
    (ROOT / 'demo.html').write_text(source.replace('__RECORDS__', json.dumps(records, allow_nan=False)),
                                   encoding='utf-8')


if __name__ == '__main__':
    build()
