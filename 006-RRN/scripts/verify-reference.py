#!/usr/bin/env python3
"""Compare every FFN epoch to the original 005-BNN runner."""
import csv
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main(results, data):
    groups = defaultdict(list)
    with (results / "training-trace.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] == "forward":
                key = (int(row["width"]), int(row["depth"]), int(row["seed"]))
                groups[key].append((row["epoch"], row["samples"], row["training_loss"],
                                    row["validation_loss"], row["validation_accuracy"]))
    if len(groups) != 100:
        raise ValueError(f"Expected 100 FFN runs, got {len(groups)}")

    for width, depth in sorted({(w, d) for w, d, _ in groups}):
        cache = (results.parent / f"reference-{width}-{depth}").resolve()
        subprocess.run(["make", "-j4", f"CACHE={cache}",
                        f"EXTRA_CPPFLAGS=-DNN_WIDTH={width} -DNN_DEPTH={depth}", "build"],
                       cwd=ROOT / "005-BNN", stdout=subprocess.DEVNULL, check=True)
        for seed in range(42, 47):
            run = subprocess.check_output(
                [cache / "release/bezier_nn", "--forward", "--seed", str(seed),
                 "--data", data.resolve(), "--test-selected"],
                cwd=ROOT / "005-BNN", text=True)
            steps = []
            for fields in csv.reader(run.splitlines()):
                if len(fields) == 6 and fields[0].isdigit():
                    steps.append(tuple(fields[:2] + fields[3:]))
            if steps != groups[width, depth, seed]:
                raise ValueError(f"FFN trajectory mismatch: {width=}, {depth=}, {seed=}")
    print("005-BNN: shoda 100 000 epoch FFN v přesnosti CSV.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
