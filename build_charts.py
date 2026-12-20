"""Render the README charts from checked-in results with the Python standard library."""

import csv
import json
import math
import struct
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "figures"
BG, INK, MUTED, GRID = "#101b24", "#f3f6f6", "#adc1ca", "#344854"
TEAL, ORANGE = "#60daca", "#ff996b"


def text(x, y, value, size=17, color=INK, weight=400, anchor="start", mono=False):
    font = "Consolas, DejaVu Sans Mono, monospace" if mono else "Arial, Helvetica, sans-serif"
    return (f'<text x="{x:g}" y="{y:g}" fill="{color}" font-family="{font}" '
            f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


def rect(x, y, w, h, color, label=None):
    title = f"<title>{escape(label)}</title>" if label else ""
    return f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" fill="{color}">{title}</rect>'


def frame(height, tag, title, description):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        f'<rect width="1000" height="{height}" rx="14" fill="{BG}"/>',
        text(38, 39, "ENGINEWATCH   /   " + tag, 15, TEAL, 600, mono=True),
        text(38, 84, title, 33, INK, 700),
    ]


def save(name, parts):
    CHARTS.mkdir(exist_ok=True)
    (CHARTS / name).write_text("\n".join([*parts, "</svg>", ""]), encoding="utf-8")


def read_forecasts(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [int(row["engine_id"]) for row in rows] != list(range(1, 101)):
        raise ValueError(f"Expected 100 ordered engine forecasts in {path}")
    return rows


def float32(value):
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def concentration():
    cpu, gpu = (read_forecasts(RESULTS / name) for name in ("predictions.csv", "cnn_predictions.csv"))
    published = json.loads((RESULTS / "comparison.json").read_text())["full_test"]
    parts = frame(422, "01   /   ORIGINAL BENCHMARK", "How much of the penalty came from one engine?",
                  "The orange section shows the largest individual contribution to each forecast's own total.")
    parts += [
        text(38, 120, "Each bar represents 100% of one model’s PHM08 penalty. Smaller totals are better.", 19, MUTED),
        text(38, 165, "FORECAST", 14, MUTED, mono=True),
        text(252, 165, "WORST ENGINE", 14, ORANGE, mono=True),
        text(739, 165, "OTHER 99", 14, TEAL, anchor="end", mono=True),
        text(960, 165, "TOTAL PENALTY", 14, MUTED, anchor="end", mono=True),
    ]
    methods = [("Age only", "age_baseline", cpu, "age_baseline_rul"),
               ("Boosted trees", "trees", cpu, "predicted_rul"),
               ("Temporal CNN", "cnn", gpu, "predicted_rul")]
    for i, (label, key, rows, field) in enumerate(methods):
        parse = float32 if key == "cnn" else float
        errors = [parse(r[field]) - float(r["actual_rul"]) for r in rows]
        penalties = [math.expm1(e / 10 if e > 0 else -e / 13) for e in errors]
        worst = max(range(len(rows)), key=penalties.__getitem__)
        total = math.fsum(penalties)
        share = penalties[worst] / total
        if not math.isclose(published[key]["nasa_score"], total, rel_tol=1e-10):
            raise ValueError("archived penalties and predictions disagree")
        y = 191 + i * 73
        parts += [
            text(38, y + 21, label, 21, INK, 600),
            text(38, y + 43, f"Engine {worst + 1}", 16, MUTED, mono=True),
            rect(252, y + 6, 487, 24, TEAL),
            rect(252, y + 6, 487 * share, 24, ORANGE, f"Engine {worst+1} contributed {share:.1%}"),
            rect(251 + 487 * share, y + 6, 2, 24, BG),
            text(756, y + 25, f"{share:.1%}", 18, ORANGE, 600, mono=True),
            text(960, y + 25, f"{total:,.0f}", 20, INK, 600, "end", True),
        ]
    save("penalty-share.svg", parts)


def paired_loss():
    base, alt = (read_forecasts(RESULTS / "loss_study" / arm / "cnn_predictions.csv")
                 for arm in ("reference", "asymmetric"))
    changes = []
    for a, b in zip(base, alt, strict=True):
        if any(a[k] != b[k] for k in ("engine_id", "cycle", "actual_rul")):
            raise ValueError("loss-study rows are not paired")
        truth = float(a["actual_rul"])
        before, after = (abs(float32(row["predicted_rul"]) - truth) for row in (a, b))
        changes.append((after - before, int(a["engine_id"])))
    changes.sort()
    smaller = sum(d < 0 for d, _ in changes)
    larger = sum(d > 0 for d, _ in changes)
    parts = frame(489, "02   /   PAIRED LOSS STUDY", "Which engines benefited from the weighted loss?",
                  f"Absolute error fell for {smaller} engines and rose for {larger}. Bars show changes in cycles.")
    parts += [
        text(38, 120, "One bar per engine, sorted by change in absolute error. Down means a closer forecast.", 19, MUTED),
        text(82, 168, f"{smaller} closer", 19, TEAL, 700),
        text(960, 168, f"{larger} farther away", 19, ORANGE, 700, "end"),
    ]
    origin, scale = 253, 2.4
    for value in (20, 0, -20, -40, -60, -80):
        y = origin - scale * value
        parts += [rect(82, y, 878, 1.5 if not value else 1, MUTED if not value else GRID),
                  text(66, y + 5, str(value).replace("-", "−"), 15, MUTED, anchor="end", mono=True)]
    stride = 878 / len(changes)
    for i, (diff, engine) in enumerate(changes):
        x, h = 82 + i * stride, abs(diff) * scale
        parts.append(rect(x + 1, min(origin, origin - diff * scale), stride - 2, h,
                          TEAL if diff < 0 else ORANGE, f"Engine {engine} · {diff:+.2f} cycles"))
    best, worst = changes[0], changes[-1]
    parts += [
        text(110, 424, f"Engine {best[1]}   −{abs(best[0]):.1f} cycles", 16, TEAL, 600, mono=True),
        text(938, 197, f"Engine {worst[1]}   +{worst[0]:.1f} cycles", 16, ORANGE, 600, "end", True),
        text(960, 473, "ABSOLUTE ERROR IN CYCLES   /   WEIGHTED MINUS REFERENCE", 13, MUTED, anchor="end", mono=True),
    ]
    save("paired-loss.svg", parts)


def fleet_tradeoff():
    """Reprice the same decisions without fitting a new policy or changing a schedule."""
    run = json.loads((RESULTS / "fleet" / "benchmark.json").read_text(encoding="utf-8"))
    count = len(run["costs"]["learned"])
    def parts_for(key):
        failures = round(run["summary"][key]["failures"] * count)
        total = sum(round(v * 100) for v in run["costs"][key])
        return (total - 800 * failures) / 100, failures

    risk, learned = parts_for("myopic"), parts_for("learned")
    crossing = (learned[0] - risk[0]) / (risk[1] - learned[1])
    parts = frame(500, "FLEET   /   COST SENSITIVITY", "When is preventing a failure worth the extra service?",
                  "Average cost for two fixed schedules as the penalty per failure changes.")
    parts += [text(38, 120, f"Same decisions across {count} scenarios. Only the price of a failure changes.", 19, MUTED),
              text(84, 164, "MEAN COST PER SCENARIO", 14, MUTED, mono=True)]
    x = lambda price: 84 + price * 34
    y = lambda cost: 414 - 77 * (cost - 2)
    for level in (2, 3, 4, 5):
        parts += [rect(84, y(level), 680, 1, GRID), text(68, y(level)+6, str(level), 16, MUTED, anchor="end")]
    for value in range(0, 21, 4):
        parts += [text(x(value), 441, str(value), 16, MUTED, anchor="middle")]
    parts += [text(424, 478, "COST PER FAILURE", 14, MUTED, anchor="middle", mono=True),
              f'<path d="M{x(8)} 180 V414 M{x(crossing)} 180 V414" fill="none" stroke="{MUTED}" stroke-dasharray="4 5"/>',
              text(x(8)-8, 201, "Original cost 8", 16, INK, 600, "end"),
              text(x(crossing)+9, 201, f"Tie at {crossing:.3f}", 16, INK, 600)]
    for (base, failures), label, color in ((risk, "Immediate risk", ORANGE), (learned, "Learned policy", TEAL)):
        def ordinate(price):
            return y((base + price * failures) / count)
        parts += [f'<path d="M{x(0)} {ordinate(0)} L{x(20)} {ordinate(20)}" stroke="{color}" stroke-width="4" fill="none"/>',
                  f'<circle cx="{x(8)}" cy="{ordinate(8)}" r="6" fill="{color}" stroke="{BG}" stroke-width="2"/>',
                  text(x(20)+15, ordinate(20)+6, label, 19, color, 600)]
    parts.append(f'<circle cx="{x(crossing)}" cy="{ordinate(crossing)}" r="6" fill="{INK}" stroke="{BG}" stroke-width="2"/>')
    save("fleet-cost.svg", parts)


if __name__ == "__main__":
    concentration()
    paired_loss()
    fleet_tradeoff()
