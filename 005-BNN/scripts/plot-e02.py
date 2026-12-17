#!/usr/bin/env python3
"""Render deterministic SVG figures from E02 CSV exports."""
from collections import defaultdict
import csv
from html import escape
from math import log10
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache/linux_x86_64/e02"
FF = "#146481"
BNN = "#a94122"
GRID = "#dde7ee"
INK = "#263c4a"


def read(name):
    with (OUT / name).open(newline="") as file:
        yield from csv.DictReader(file)


class Figure:
    def __init__(self, width, height, title, caption):
        self.body = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img">',
            f"<title>{escape(title)}</title>",
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            '<g font-family="DejaVu Sans,sans-serif">',
        ]
        self.text(26, 34, title, 23)
        self.text(26, 60, caption, 13)

    def text(self, x, y, value, size=12, color=INK):
        self.body.append(f'<text x="{x}" y="{y}" font-size="{size}" '
                         f'fill="{color}">{escape(str(value))}</text>')

    def line(self, x, y, xx, yy, color=GRID, width=1, dash=False):
        self.series(((x, y), (xx, yy)), color, width, dash)

    def series(self, xy, color, width=2, dash=False):
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in xy)
        style = ' stroke-dasharray="5 3"' if dash else ""
        self.body.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                         f'stroke-width="{width}"{style}/>')

    def point(self, x, y, color):
        self.body.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')

    def save(self, name):
        (ROOT / "spec" / name).write_text(
            "\n".join(self.body + ["</g>", "</svg>"]) + "\n", encoding="utf-8")


def trajectories():
    groups = defaultdict(list)
    for row in read("training-trace.csv"):
        key = (int(row["depth"]), int(row["width"]), row["model"], int(row["epoch"]))
        groups[key].append((float(row["loss"]), float(row["validation_loss"])))
    configs = sorted({key[:2] for key in groups})
    f = Figure(1220, 1128, "E02 • průběh učení na Iris",
               "Medián pěti seedů · Adam 0,001 · dávka 16 · Linux x86-64"
               " · plná čára trénování, přerušovaná validace")
    f.line(28, 83, 55, 83, FF, 3)
    f.text(65, 87, "FF")
    f.line(110, 83, 137, 83, BNN, 3)
    f.text(147, 87, "Bézier")
    f.text(245, 87, "Y: křížová entropie (log) · X: epocha")
    for n, (depth, width) in enumerate(configs):
        x, top = 61 + (n % 4) * 295, 139 + (n // 4) * 200
        w, h = 231, 125
        f.text(x, top - 12, f"K={depth} · šířka {width}", 15)
        scale = lambda v: top + h - (log10(max(v, 1e-5)) + 5) * h / 5.4
        for tick in (1e-5, 1e-3, 0.1, 1):
            y = scale(tick)
            f.line(x, y, x + w, y)
            f.text(x - 43, y + 3, f"{tick:g}".replace(".", ","), 10)
        f.line(x, top, x, top + h, INK)
        for e in (1, 500, 1000):
            f.text(round(x + w * (e-1)/999)-8, top+h+18, e, 10)
        for model, color in (("forward", FF), ("bezier", BNN)):
            for idx in (0, 1):
                series = []
                for e in [1, *range(10, 1001, 10)]:
                    samples = groups[depth, width, model, e]
                    if samples:
                        series.append((x + w * (e-1)/999,
                                       scale(median(r[idx] for r in samples))))
                f.series(series, color, dash=bool(idx))
    f.save("graf-e02-prubehy.svg")


def efficiency():
    groups = defaultdict(list)
    for r in read("runs.csv"):
        if r["status"] == "ok":
            groups[r["model"], int(r["depth"]), int(r["width"])].append(r)
    f = Figure(1120, 440, "E02 • kvalita a cena modelu",
               "Každý bod je průměr pěti seedů jedné konfigurace po 1 000 epochách")
    f.line(30, 82, 55, 82, FF, 3); f.text(62, 86, "FF")
    f.line(110, 82, 135, 82, BNN, 3); f.text(142, 86, "Bézier")
    for n, (field, title, minimum, maximum, ticks) in enumerate((
        ("validation_accuracy", "Validační přesnost (%)", 70, 96, (70, 80, 90, 95)),
        ("inference_mean_us", "Latence inference (µs)", 0, 4, (0, 1, 2, 3, 4)),
    )):
        x, top, w, h = 69 + n * 545, 129, 455, 232
        f.text(x, top - 13, title, 15)
        px = lambda value: x + w * (log10(value) - 1) / 2.5
        py = lambda value: top + h - (value - minimum) * h / (maximum - minimum)
        for y in ticks:
            f.line(x, py(y), x+w, py(y))
            f.text(x-27, py(y)+4, y, 11)
        for tick in (10, 30, 100, 300, 1000, 3000):
            f.line(px(tick), top, px(tick), top+h)
            f.text(px(tick)-8, top+h+17, tick, 11)
        f.text(x+145, top+h+39, "Počet parametrů (log)")
        for (model, _, _), rows in groups.items():
            value = sum(float(r[field]) for r in rows) / len(rows)
            if n == 0:
                value *= 100
            f.point(px(float(rows[0]["parameters"])), py(value),
                    FF if model == "forward" else BNN)
    f.save("graf-e02-efektivita.svg")


def activations():
    probes = defaultdict(list)
    for row in read("bezier-activations.csv"):
        if (row["depth"], row["width"], row["seed"], row["layer"]) == (
                "4", "16", "42", "0") and int(row["neuron"]) < 4:
            probes[int(row["neuron"]), int(row["epoch"])].append(row)
    f = Figure(1100, 350, "E02 • příklady aktivací kodéru",
               "K=4, d=16, seed 42 · první čtyři neurony · šedý pás je konečný rozsah z na trénovacích datech")
    f.line(30, 82, 55, 82, FF, 2, True); f.text(63, 86, "Inicializace")
    f.line(175, 82, 200, 82, BNN, 2); f.text(208, 86, "Po 1 000 epochách")
    for j in range(4):
        x, top, w, h = 63 + j * 265, 132, 220, 148
        trained = probes[j, 1000]
        low = min(-1.0, *(float(r["activation"]) for r in trained))
        high = max(1.0, *(float(r["activation"]) for r in trained))
        px = lambda val: x + (val+5)*w/10
        py = lambda val: top+h-(val-low)/(high-low)*h
        left = px(max(-5, float(trained[0]["observed_min_z"])))
        right = px(min(5, float(trained[0]["observed_max_z"])))
        f.body.append(f'<rect x="{left:.2f}" y="{top}" width="{right-left:.2f}" '
                      f'height="{h}" fill="#e7edf1"/>')
        f.text(x, top-13, f"Neuron {j}", 15)
        for tick in (-1, 0, 1):
            f.line(x, py(tick), x+w, py(tick))
            f.text(x-25, py(tick)+3, tick, 11)
        for tick in (-5, 0, 5):
            f.text(px(tick)-6, top+h+16, tick, 11)
        f.text(x+81, top+h+37, "Preaktivace z")
        for epoch, color in ((0, FF), (1000, BNN)):
            f.series(((px(float(r["z"])), py(float(r["activation"])))
                      for r in probes[j, epoch]), color, dash=epoch == 0)
    f.save("graf-e02-aktivace.svg")


if __name__ == "__main__":
    trajectories()
    efficiency()
    activations()
