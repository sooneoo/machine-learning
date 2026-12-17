#!/usr/bin/env python3
"""Render measured median trajectories as static SVGs without dependencies."""
import csv
from collections import defaultdict
from html import escape
import math
from pathlib import Path
import statistics
import sys

LINES = {
    ("forward", "0", "3", "", ""): ("FFN · 27 parametrů", "#005da8"),
    ("forward", "1", "2", "", ""): ("FFN · 29 parametrů", "#4595bd"),
    ("rrn-fixed-k", "", "", "4", "0.00"): ("Pevná · K=4", "#29745c"),
    ("rrn-fixed-k", "", "", "8", "0.00"): ("Pevná · K=8", "#679546"),
    ("rrn-adaptive", "", "", "4", "0.05"): ("Adaptivní · K=4, λ=0,05", "#b44711"),
    ("rrn-adaptive", "", "", "8", "0.05"): ("Adaptivní · K=8, λ=0,05", "#972962"),
}
ROUTES = {
    ("rrn-adaptive", "", "", "4", "0.00"): ("K=4, λ=0", "#005da8"),
    ("rrn-adaptive", "", "", "4", "0.01"): ("K=4, λ=0,01", "#457bab"),
    ("rrn-adaptive", "", "", "4", "0.05"): ("K=4, λ=0,05", "#29745c"),
    ("rrn-adaptive", "", "", "8", "0.00"): ("K=8, λ=0", "#b44711"),
    ("rrn-adaptive", "", "", "8", "0.01"): ("K=8, λ=0,01", "#a3537f"),
    ("rrn-adaptive", "", "", "8", "0.05"): ("K=8, λ=0,05", "#972962"),
}
KEY = ("model", "depth", "width", "max_iterations", "lambda_c")


def svg_text(x, y, value, size=13, anchor="start"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            f'font-size="{size}">{escape(str(value))}</text>')


def plot(series, colors, file, title, caption, axes):
    width, height = 1000, 490
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f'<title>{escape(title)}</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#19252d">',
        svg_text(36, 40, title, 26),
        svg_text(36, 67, caption, 13),
    ]
    panel = 920 / len(axes)
    for i, (metric, label, ticks, logarithmic) in enumerate(axes):
        left = 78 + i * panel
        right = left + panel - 70
        top, bottom = 115, 370

        def x(epoch):
            return left + epoch * (right - left) / 1000

        def y(value):
            if logarithmic:
                value = math.log10(value)
            return bottom - (value - ticks[0]) * (bottom - top) / (ticks[-1] - ticks[0])

        svg.append(svg_text(left, top - 15, label, 15))
        for tick in ticks:
            ypos = y(10 ** tick if logarithmic else tick)
            text = f'{10 ** tick:g}' if logarithmic else f'{tick:g}'
            svg.append(f'<path d="M {left} {ypos} H {right}" stroke="#d7dce0"/>')
            svg.append(svg_text(left - 8, ypos + 4, text, anchor="end"))
        for epoch in (0, 250, 500, 750, 1000):
            xpos = x(epoch)
            svg.append(f'<path d="M {xpos} {top} V {bottom}" stroke="#ecedef"/>')
            svg.append(svg_text(xpos, bottom + 20, epoch, anchor="middle"))
        svg.append(svg_text((left + right) / 2, bottom + 40, "Epocha", anchor="middle"))

        for key, (_, color) in colors.items():
            points = sorted((epoch, statistics.median(values))
                            for (variant, field, epoch), values in series.items()
                            if variant == key and field == metric)
            path = " ".join(f"{x(epoch):.2f},{y(value):.2f}" for epoch, value in points)
            svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                       'stroke-width="2" stroke-linejoin="round"/>')

    for i, (name, color) in enumerate(colors.values()):
        x0 = 36 + (i % 3) * 314
        y0 = 442 + (i // 3) * 23
        svg.append(f'<path d="M {x0} {y0} h22" stroke="{color}" stroke-width="3"/>')
        svg.append(svg_text(x0 + 29, y0 + 4, name))
    svg.extend(("</g>", "</svg>"))
    file.write_text("\n".join(svg) + "\n", encoding="utf-8")


def read_series(file, colors, fields, routing=False):
    series = defaultdict(list)
    with file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in KEY)
            epoch = int(row["epoch"])
            if key not in colors:
                continue
            if routing:
                if row["split"] != "validation" or row["checkpoint"] == "best":
                    continue
            elif epoch != 1 and epoch % 10:
                continue
            for field, factor in fields:
                series[key, field, epoch].append(float(row[field]) * factor)
    return series


def main(results, output):
    with (results / "runs.csv").open(newline="") as file:
        run = next(csv.DictReader(file))
    compiler = " ".join(run["compiler"].split()[:3])
    cpu = run["cpu"].replace("12th Gen Intel(R) Core(TM) ", "Core ")
    caption = ("Iris 90/30/30 · dávka 16 · Adam 0,001 · medián seedů 42–46 "
               f"· {compiler}, Linux x86-64, {cpu}")
    quality = read_series(results / "training-trace.csv", LINES,
                          (("training_hard_loss", 1), ("validation_loss", 1),
                           ("validation_accuracy", 100)))
    plot(quality, LINES, output / "graf-rrn-uceni.svg", "Průběh učení na Iris",
         caption, (("training_hard_loss", "Trénovací ztráta · log", [-5, -4, -3, -2, -1, 0, 1], True),
                   ("validation_loss", "Validační ztráta · log", [-2, -1, 0, 1], True),
                   ("validation_accuracy", "Validační přesnost (%)", [0, 25, 50, 75, 100], False)))
    routing = read_series(results / "routing-statistics.csv", ROUTES,
                          (("mean", 1), ("expected_iterations", 1)), routing=True)
    plot(routing, ROUTES, output / "graf-rrn-routovani.svg", "Vývoj routování na validaci",
         caption, (("mean", "Počet tvrdých iterací", list(range(1, 9)), False),
                   ("expected_iterations", "Očekávaný počet měkkých iterací",
                    list(range(1, 9)), False)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
