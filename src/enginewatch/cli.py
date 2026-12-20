"""Fetch, reproduce the benchmark, or score a file of observed engine histories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .compare import compare
from .data import fetch, histories, read_fd001
from .evaluation import evaluate
from .model import fit


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("fetch", help="download and verify NASA data").add_argument("--archive", type=Path)
    compare_cmd = cmd.add_parser("compare", help="audit and compare saved CPU and GPU predictions")
    compare_cmd.add_argument("--results", type=Path, default=Path("results"))
    run = cmd.add_parser("run", help="fit, calibrate, and evaluate the FD001 benchmark")
    run.add_argument("--output", type=Path, default=Path("results"))
    predict = cmd.add_parser("predict", help="fit on FD001 and predict a 26-column history file")
    predict.add_argument("input", type=Path)
    predict.add_argument("--output", type=Path, default=Path("forecast.csv"))
    args = parser.parse_args()
    if args.command == "fetch":
        print("Verified FD001 files from", fetch(args.data, args.archive))
        return
    if not (args.data / "train_FD001.txt").exists():
        parser.error("run 'enginewatch fetch' before training")
    if args.command == "compare":
        report = json.dumps(compare(args.data, args.results), indent=2, allow_nan=False)
        (args.results / "comparison.json").write_text(report + "\n", encoding="utf-8")
        print(report)
        return
    predictor, calibration, fit_ids = fit(histories(read_fd001(args.data, "train")))
    if args.command == "predict":
        observed = histories(np.loadtxt(args.input, ndmin=2))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, predictor.predict(observed))
        return

    predictions = predictor.predict(histories(read_fd001(args.data, "test")))
    # Ground truth becomes available only after the last predictions are computed.
    truth = read_fd001(args.data, "RUL")
    rows, metrics = evaluate(predictions, truth, predictor.radius, fit_ids, len(calibration))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "calibration.csv", calibration)
    write_csv(args.output / "predictions.csv", rows)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
