#!/usr/bin/env python3
"""Render measured parameter-budget and training-progress figures."""
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
import statistics
import sys


COLORS = {("fixed", "4"): "#1466a0", ("adaptive", "4"): "#b04e1b",
          ("fixed", "reduced"): "#41805c", ("adaptive", "reduced"): "#933779"}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def text(x, y, value, size=13, anchor="start"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">'
            f'{escape(str(value))}</text>')


def header(title, caption):
    return ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="480" '
            'viewBox="0 0 1000 480" role="img">',
            f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="sans-serif" fill="#19262c">', text(35, 40, title, 26),
            text(35, 65, caption)]


def finish(svg, path):
    path.write_text("\n".join(svg + ["</g>", "</svg>"]) + "\n", encoding="utf-8")


def axis(svg, offset, xlabel, ylabel, xticks, yticks):
    x0, x1, y0, y1 = 64 + offset, 481 + offset, 102, 369

    def x(value):
        return x0 + (x1 - x0) * (value - xticks[0]) / (xticks[-1] - xticks[0])

    def y(value):
        return y1 - (y1 - y0) * (value - yticks[0]) / (yticks[-1] - yticks[0])

    svg.append(text(x0, y0 - 12, ylabel, 15))
    for tick in xticks:
        a = x(tick)
        svg.append(f'<path d="M {a} {y0} V {y1}" stroke="#edf0f2"/>')
        svg.append(text(a, y1 + 20, tick, anchor="middle"))
    for tick in yticks:
        b = y(tick)
        svg.append(f'<path d="M {x0} {b} H {x1}" stroke="#dee4e8"/>')
        svg.append(text(x0 - 8, b + 4, tick, anchor="end"))
    svg.append(text((x0 + x1) / 2, y1 + 42, xlabel, anchor="middle"))
    return x, y


def plot_budgets(summary, caption, output):
    svg = header("Přesnost a směrování podle počtu učených parametrů", caption)
    ylim = min(75, int(min(float(r["validation_accuracy"]) * 100 for r in summary) // 10) * 10)
    x, y = axis(svg, 0, "Učené parametry", "Validační přesnost (%)",
                [4, 8, 12, 16, 20, 24, 28], list(range(ylim, 101, 5)))
    xr, yr = axis(svg, 490, "Učené parametry", "Průměrná délka tvrdé cesty",
                  [4, 8, 12, 16, 20, 24, 28], [1, 2, 3, 4])
    svg.append(f'<path d="M {x(4)} {y(90)} H {x(28)}" fill="none" '
               'stroke="#344b55" stroke-dasharray="4 4"/>')

    for row in summary:
        mode = row["mode"]
        full = row["inputs"] == "4"
        budget = int(row["parameters"])
        color = COLORS[mode, "4" if full else "reduced"]
        radius = 4.7 if full else 3.4
        profile = row["profile"]
        shift = -0.07 if profile == "upper2" else 0.07 if profile == "lower2" else 0.0
        a, b = x(budget + shift), y(100 * float(row["validation_accuracy"]))
        label = f"{profile}; {mode}; {row['features']}; {budget} parametrů"
        svg.append(f'<circle cx="{a}" cy="{b}" r="{radius}" fill="{color}" '
                   f'fill-opacity="0.76"><title>{escape(label)}</title></circle>')

        if mode == "adaptive":
            a, b = xr(budget + shift), yr(float(row["mean_steps"]))
            svg.append(f'<circle cx="{a}" cy="{b}" r="{radius}" fill="{color}" '
                       f'fill-opacity="0.76"><title>{escape(label)}</title></circle>')

    for i, ((mode, inputs), color) in enumerate(COLORS.items()):
        x0 = 38 + i * 241
        name = "Pevná" if mode == "fixed" else "Adaptivní"
        inputs_name = "4 příznaky" if inputs == "4" else "méně příznaků"
        svg.append(f'<circle cx="{x0}" cy="444" r="5" fill="{color}"/>')
        svg.append(text(x0 + 13, 449, f"{name} · {inputs_name}"))
    finish(svg, output / "graf-rrn-rozpocty.svg")


def plot_training(results, minima, caption, output):
    keys = ("profile", "mode", "feature_mask")
    selected = {}
    colors = ("#1466a0", "#b04e1b", "#41805c", "#933779", "#373737")
    chosen = [r for r in minima if r["threshold"] == "90" and r["reached"] == "1"
              and r["family"] in ("all", "four-features") and r["require_routing"] == "0"]
    for row in chosen:
        name = "Pevná" if row["mode"] == "fixed" else "Adaptivní"
        selected[tuple(row[k] for k in keys)] = f"{name} · {row['parameters']} parametrů"
    selected["dense3", "adaptive", "15"] = "Adaptivní · 28 parametrů"
    series = defaultdict(list)

    with (results / "training-trace.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            epoch = int(row["epoch"])

            if key in selected and (epoch == 1 or epoch % 10 == 0):
                series[key, epoch].append((float(row["validation_accuracy"]) * 100,
                                          float(row["validation_loss"])))

    svg = header("Průběh učení nejmenších úspěšných modelů", caption)
    for panel, field, ticks, label in ((0, 0, [0, 25, 50, 75, 100], "Validační přesnost (%)"),
                                       (1, 1, [0, 0.25, 0.5, 0.75, 1, 1.25],
                                        "Validační křížová entropie")):
        x, y = axis(svg, panel * 490, "Epocha", label, [0, 250, 500, 750, 1000], ticks)

        for (key, _), color in zip(selected.items(), colors):
            points = sorted((epoch, statistics.median(v[field] for v in values))
                            for (variant, epoch), values in series.items() if variant == key)
            path = " ".join(f"{x(epoch):.2f},{y(value):.2f}" for epoch, value in points)
            svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                       'stroke-width="1.8" stroke-linejoin="round"/>')

    for i, (name, color) in enumerate(zip(selected.values(), colors)):
        x0 = 38 + i * 192
        svg.append(f'<path d="M {x0} 443 h18" stroke="{color}" stroke-width="3"/>')
        svg.append(text(x0 + 24, 448, name))
    finish(svg, output / "graf-rrn-rozpocty-uceni.svg")


def main(results, output):
    summary = rows(results / "summary.csv")
    minima = rows(results / "minimum-configurations.csv")
    env = rows(results / "environment.csv")[0]
    compiler = " ".join(env["compiler"].split()[:3])
    caption = f"Iris 90/30/30 · seedy 42–46 · K=4 · Adam 0,001 · {compiler}, Linux x86-64"
    plot_budgets(summary, caption + " · průměry", output)
    plot_training(results, minima, caption + " · mediány po epochách", output)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
