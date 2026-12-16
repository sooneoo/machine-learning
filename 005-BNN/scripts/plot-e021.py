#!/usr/bin/env python3
"""Build Czech SVG figures from E02.1 CSVs."""
from collections import defaultdict
import csv
import importlib
from math import ceil, floor, log10
from statistics import median

e02 = importlib.import_module("plot-e02")
runner = importlib.import_module("run-e021")
COLORS = {"forward": e02.FF, "bezier": e02.BNN, "pbn": "#258155"}
LABELS = {"forward": "FF", "bezier": "BN", "pbn": "PBN"}


def read(name):
    with (runner.OUT / name).open(newline="") as file:
        yield from csv.DictReader(file)


def legend(fig):
    for i, (model, color) in enumerate(COLORS.items()):
        x = 28 + i * 75
        fig.line(x, 83, x + 24, 83, color, 3)
        fig.text(x + 32, 87, LABELS[model])


def training():
    series = defaultdict(list)
    for r in read("training-trace.csv"):
        n = int(r["epoch"])
        if r["initialization"] == "mild_cubic" or (n != 1 and n % 10):
            continue
        key = (int(r["depth"]), int(r["width"]), r["model"], n)
        series[key].append((float(r["loss"]), float(r["validation_loss"])))
    configs = sorted({key[:2] for key in series})
    plotted = {}
    for key, values in series.items():
        if len(values) == 5:
            plotted[key] = tuple(median(row[i] for row in values) for i in range(2))
    smallest = min(v for y in plotted.values() for v in y if v > 0)
    largest = max(v for y in plotted.values() for v in y)
    lo, hi = floor(log10(smallest)), max(1, ceil(log10(largest)))
    fig = e02.Figure(1220, 1128, "E02.1 • průběh učení na Iris",
        "Medián pěti seedů · Adam 0,001 · dávka 16 · Linux x86-64"
        " · plná čára trénování, přerušovaná validace")
    legend(fig)
    fig.text(275, 87, "Y: křížová entropie (log) · X: epocha")
    for n, (depth, width) in enumerate(configs):
        x, top = 61 + (n % 4) * 295, 139 + (n // 4) * 200
        w, h = 231, 125
        fig.text(x, top - 12, f"K={depth} · šířka {width}", 15)

        def y_at(value):
            return top + h - (log10(max(value, 10 ** lo)) - lo) * h / (hi - lo)

        for exp in range(lo, hi + 1, max(1, (hi - lo) // 4)):
            y = y_at(10 ** exp)
            fig.line(x, y, x + w, y)
            fig.text(x - 43, y + 3, f"{10 ** exp:g}".replace(".", ","), 10)
        fig.line(x, top, x, top + h, e02.INK)
        for e in (1, 500, 1000):
            fig.text(round(x + w * (e-1)/999)-8, top+h+18, e, 10)
        for model, color in COLORS.items():
            for idx in (0, 1):
                points = []
                for e in [1, *range(10, 1001, 10)]:
                    value = plotted.get((depth, width, model, e))
                    if value is not None:
                        points.append((x + w * (e-1)/999, y_at(value[idx])))
                fig.series(points, color, dash=bool(idx))
    fig.save("graf-e021-prubehy.svg")


def latency():
    groups = defaultdict(list)
    for row in read("runs.csv"):
        if row["initialization"] != "mild_cubic" and row["status"] == "ok":
            groups[row["model"], row["depth"], row["width"]].append(row)
    data = [(model, int(rows[0]["parameters"]), median(float(r["inference_us"])
             for r in rows), sum(float(r["validation_accuracy"]) for r in rows)
             / len(rows)) for (model, _, _), rows in groups.items()]
    fig = e02.Figure(1110, 440, "E02.1 • kvalita a latence inference",
        "Iris · poslední epocha · body představují dokončené seedy jedné topologie")
    legend(fig)
    for index, (field, label, lo, hi) in enumerate((
        (3, "Průměrná validační přesnost (%)",
         10 * floor(min(r[3] * 100 for r in data) / 10), 100),
        (2, "Medián latence inference (µs)", 0, ceil(max(r[2] for r in data))),
    )):
        x, top, w, h = 65 + index * 545, 129, 455, 232
        fig.text(x, top - 13, label, 15)

        def px(value):
            return x + w * (log10(value) - 1) / 2.5

        def py(value):
            return top + h - (value - lo) * h / (hi - lo)

        for tick in range(lo, hi + 1, 10 if field == 3 else 1):
            fig.line(x, py(tick), x+w, py(tick))
            fig.text(x-27, py(tick)+4, tick, 11)
        for tick in (10, 30, 100, 300, 1000, 3000):
            fig.line(px(tick), top, px(tick), top+h)
            fig.text(px(tick)-8, top+h+17, tick, 11)
        fig.text(x+145, top+h+39, "Počet parametrů (log)")
        for r in data:
            value = r[field] * (100 if field == 3 else 1)
            fig.point(px(r[1]), py(value), COLORS[r[0]])
    fig.save("graf-e021-efektivita.svg")


def stability():
    by_epoch = defaultdict(list)
    for row in read("numerical-stability.csv"):
        if row["split"] != "training" or row["initialization"] != "identity":
            continue
        if row["width"] != "2" or not row["max_abs_z"]:
            continue
        key = (int(row["depth"]), row["seed"], int(row["epoch"]))
        by_epoch[key].append((float(row["max_abs_z"]), float(row["max_abs_h"]),
                              float(row["gradient_l2"])))
    by_depth = defaultdict(list)
    for (depth, _, epoch), layers in by_epoch.items():
        by_depth[depth, epoch].append(tuple(max(row[i] for row in layers)
                                            for i in range(3)))
    fig = e02.Figure(1115, 400, "E02.1 • stabilita čisté Bézierovy sítě",
        "Iris · šířka 2 · medián pěti seedů z maxim vrstev · trénovací data"
        " · Adam 0,001 · dávka 16")
    colors = ("#1e6e9a", "#b85536", "#258155", "#7046a0")
    for i, (depth, color) in enumerate(zip((0, 1, 2, 4), colors)):
        fig.line(28 + i * 90, 83, 52 + i * 90, 83, color, 3)
        fig.text(60 + i * 90, 87, f"K={depth}")
    for field, title in enumerate(("Maximum |z|", "Maximum |h|", "Norma gradientu L₂")):
        x, y, w, h = 62 + field * 354, 136, 286, 187
        positive = [median(r[field] for r in values)
                    for values in by_depth.values() if len(values) == 5]
        low, high = (floor(log10(min(v for v in positive if v > 0))),
                     ceil(log10(max(positive))))
        high = max(low + 1, high)

        def py(value):
            return y+h-(log10(max(value, 10 ** low))-low)*h/(high-low)

        fig.text(x, y-15, title + " (log)", 15)
        for power in range(low, high+1):
            fig.line(x, py(10 ** power), x+w, py(10 ** power))
            fig.text(x-37, py(10 ** power)+4, f"{10 ** power:g}", 10)
        for epoch in (0, 500, 1000):
            fig.text(x+epoch*w/1000-5, y+h+18, epoch, 11)
        fig.text(x+w/2-19, y+h+36, "Epocha")
        for depth, color in zip((0, 1, 2, 4), colors):
            rows = [(epoch, median(r[field] for r in values))
                    for (k, epoch), values in sorted(by_depth.items())
                    if k == depth and len(values) == 5]
            fig.series(((x+epoch*w/1000, py(value)) for epoch, value in rows), color)
    fig.save("graf-e021-stabilita.svg")


if __name__ == "__main__":
    training()
    latency()
    stability()
