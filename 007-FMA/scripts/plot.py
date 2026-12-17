#!/usr/bin/env python3
"""Render measured trajectories and the small-model resource trade-off."""
import csv
from collections import defaultdict
from html import escape
import math
from pathlib import Path
import statistics
import sys

PALETTE = {"ffn": "#235d9a", "affine": "#28784c", "fixed": "#a65b16", "learned": "#8f3679"}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def label(x, y, text, size=13, anchor="start"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">'
            f'{escape(str(text))}</text>')


def start(title, subtitle):
    return ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="475" '
            'viewBox="0 0 1040 475" role="img">',
            f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="sans-serif" fill="#222e35">', label(32, 42, title, 26),
            label(32, 68, subtitle)]


def end(path, elements):
    path.write_text("\n".join(elements + ["</g>", "</svg>"]) + "\n", encoding="utf-8")


def axis(svg, offset, width, x_label, title, xticks, yticks):
    left, top, bottom = 65 + offset, 108, 367
    right = left + width

    def x(value):
        return left + width*(value-xticks[0])/(xticks[-1]-xticks[0])

    def y(value):
        return bottom - (bottom-top)*(value-yticks[0][0])/(yticks[-1][0]-yticks[0][0])

    svg.append(label(left, top-13, title, 15))
    for tick in xticks:
        a = x(tick)
        svg.append(f'<path d="M {a} {top} V {bottom}" stroke="#e9eef0"/>')
        svg.append(label(a, bottom+20, tick, anchor="middle"))
    for value, name in yticks:
        b = y(value)
        svg.append(f'<path d="M {left} {b} H {right}" stroke="#e0e5e9"/>')
        svg.append(label(left-8, b+4, name, anchor="end"))
    svg.append(label((left+right)/2, bottom+43, x_label, anchor="middle"))
    return x, y


def resources(result, description, output):
    svg = start("Přesnost a náklady malých modelů na Iris", description)
    models = [r for r in read(result / "summary.csv")
              if int(r["parameters"]) <= 32 and r["valid"] == "5"]
    min_accuracy = min(float(r["validation_accuracy"]) for r in models)
    plots = (
        ("validation_accuracy", "Validační přesnost (%)",
         [(x, f"{x}") for x in range(min(50, int(100 * min_accuracy // 10)*10), 101, 10)],
         lambda v: v*100),
        ("inference_us", "Latence třídy (µs, log)",
         [(math.log10(y), str(y)) for y in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)],
         math.log10),
        ("inference_bytes", "Paměť inference (B, log)",
         [(math.log10(y), str(y)) for y in (16, 32, 64, 128, 256, 512)],
         math.log10)
    )
    for panel, (metric, title, ticks, scale) in enumerate(plots):
        x, y = axis(svg, 342*panel, 265, "Učené parametry", title,
                    [0, 8, 16, 24, 32], ticks)
        if panel == 0:
            level = y(90)
            svg.append(f'<path d="M {x(0)} {level} H {x(32)}" stroke="#516876" '
                       'stroke-dasharray="4 4"/>')
        for r in models:
            color = PALETTE[r["family"]]
            a, b = x(int(r["parameters"])), y(scale(float(r[metric])))
            radius = 4 if r["mask"] == "15" else 2.4
            fill = color if r["mask"] == "15" else "white"
            svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{radius}" fill="{fill}" '
                       f'stroke="{color}" opacity="0.74"><title>{escape(r["name"])}'
                       '</title></circle>')

    for i, (color, name) in enumerate(zip(PALETTE.values(),
            ("FFN tanh", "Afinní FMA", "Pevné příznaky", "Učená nelinearita"))):
        a = 38 + i * 182
        svg.append(f'<circle cx="{a}" cy="444" r="5" fill="{color}"/>')
        svg.append(label(a + 13, 449, name))
    svg.append(label(762, 449, "Plný bod · 4 vstupy. Dutý · méně."))
    end(output / "graf-fma-rozpocty.svg", svg)


def trajectories(result, description, output):
    svg = start("Vývoj učení vybraných konfigurací", description + " · mediány po epochách")
    styles = {"ff-2-0": ("FFN · 19 parametrů", "#235d9a"),
              "ordinal-2-8": ("Afinní FMA · 2 parametry", "#28784c"),
              "fixed-raw-22-2-15": ("Pevný kvadratický FMA · 12", "#a65b16"),
              "learned-single-3-15": ("Učený FMA · 11 parametrů", "#8f3679")}
    data = defaultdict(list)

    with (result / "training-trace.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            epoch = int(row["epoch"])

            if row["name"] in styles and row["phase"] == "validation" and (
                    epoch == 1 or epoch % 10 == 0):
                data[row["name"], epoch].append((float(row["validation_accuracy"])*100,
                    float(row["validation_loss"]), float(row["training_loss"])))

    fields = ((0, "Validační přesnost (%)", [0, 25, 50, 75, 100], False),
              (1, "Validační ztráta (log)", [0.05, 0.1, 0.25, 0.5, 1, 2], True),
              (2, "Trénovací ztráta (log)", [0.001, 0.01, 0.1, 1, 2], True))
    for panel, (index, title, ticks, logarithmic) in enumerate(fields):
        scale = math.log10 if logarithmic else float
        x, y = axis(svg, 342*panel, 265, "Epocha", title,
                    [0, 250, 500, 750, 1000], [(scale(v), v) for v in ticks])
        for name, (_, color) in styles.items():
            curves = sorted((epoch, statistics.median(v[index] for v in values))
                            for (variant, epoch), values in data.items() if variant == name)
            points = " ".join(f"{x(epoch):.2f},{y(scale(value)):.2f}" for epoch, value in curves)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                       'stroke-width="2" stroke-linejoin="round"/>')
    for i, (name, color) in enumerate(styles.values()):
        a = 38 + i * 247
        svg.append(f'<path d="M {a} 444 h20" stroke="{color}" stroke-width="3"/>')
        svg.append(label(a+26, 449, name))
    end(output / "graf-fma-uceni.svg", svg)


def main(results, output):
    env = read(results / "environment.csv")[0]
    cc = " ".join(env["compiler"].split()[:3])
    cpu = env["cpu"].replace("12th Gen Intel(R) Core(TM) ", "Core ")
    caption = f"Iris 90/30/30 · seedy 42–46 · FP32 Adam 0,001 · {cpu}, {cc}"
    resources(results, caption + " · průměry", output)
    trajectories(results, caption, output)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
