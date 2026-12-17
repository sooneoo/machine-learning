#!/usr/bin/env python3
"""Measure the PBN extension while leaving the E02 result directory intact."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import importlib
import os
import statistics
import subprocess

e02 = importlib.import_module("run-e02")
OUT = e02.ROOT / ".cache/linux_x86_64/e02.1"
BASE = OUT.parent / "e02"
MODELS = ("forward", "bezier", "pbn")
THRESHOLDS = (80, 85, 90, 92, 93)
SENSITIVITY = ((0, 2), (2, 2), (4, 2))
KEYS = e02.KEYS + ("initialization",)
STATISTICS = ("mean", "median", "minimum", "maximum", "stdev", "n",
              "completed", "failed", "successes", "misses")
PBN_DIAGNOSTICS = (
    ("--coefficients", "pbn-coefficients.csv"),
    ("--activations", "pbn-activations.csv"),
    ("--trace", "pbn-trace.csv"),
    ("--stability", "numerical-stability.csv"),
)


def load(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def compile_models():
    binaries = {}
    for k, d in e02.GRID:
        cache = OUT / f"k{k}-d{d}"
        log = OUT / "raw" / f"tests-k{k}-d{d}.log"
        result = e02.run_command(
            ["make", "-s", "-j4", "PLATFORM=linux_x86_64", f"CACHE={cache}",
             f"EXTRA_CPPFLAGS=-DNN_DEPTH={k} -DNN_WIDTH={d}", "build", "test"],
            log, log.with_suffix(".stderr"),
        )
        result.check_returncode()
        binaries[k, d] = cache / "release/bezier_nn"
    return binaries


def archive_reference():
    """When the E02 source CSVs are present, verify every archived trajectory."""
    if not ((BASE / "runs.csv").is_file()
            and (BASE / "training-trace.csv").is_file()):
        return {}, {}
    archive = {tuple(r[k] for k in e02.KEYS): r for r in load(BASE / "runs.csv")}
    trace = defaultdict(list)
    for row in load(BASE / "training-trace.csv"):
        key = tuple(row[k] for k in e02.KEYS)
        trace[key].append(tuple(row[f] for f in (
            "epoch", "samples", "loss", "validation_loss", "validation_accuracy")))
    return archive, trace


def name_for(model, k, d, seed, initialization):
    return f"{e02.tag(model, k, d, seed)}-{initialization}"


def numerical_comparison(epochs):
    return [tuple(row[:2] + row[3:]) for row in epochs]


def parse_failure(path):
    with path.open(newline="") as file:
        for line in csv.reader(file):
            if len(line) == 4 and line[0] == "numerical_failure":
                return dict(failure_epoch=line[1], failure_batch=line[2],
                            failure_reason=line[3], nonfinite_events=1)
    return dict(nonfinite_events=0)


def run_command(binaries, model, k, d, seed, init, suffix="", options=(),
                reuse=False):
    path = OUT / "raw" / (name_for(model, k, d, seed, init) + suffix + ".log")
    errors = path.with_suffix(".stderr")
    if reuse:
        scalars, epochs, targets = e02.parse_log(path)
        # Primary runs have no post-measurement export. The final timing
        # row is present only after a successful complete evaluation.
        code = 0 if "inference_us" in scalars else 1
    else:
        flags = ["--mild-cubic"] if init == "mild_cubic" else []
        result = e02.run_command(e02.call(binaries[k, d], model, seed, *flags,
                                         *options), path, errors)
        code = result.returncode
        scalars, epochs, targets = e02.parse_log(path)
    return code, scalars, epochs, targets, parse_failure(path), errors


def measure(binaries, writer, reuse=False):
    results = []
    trajectories = {}
    archive, archived_epochs = archive_reference()
    for k, d in e02.GRID:
        for seed in e02.SEEDS:
            rotate = (seed + k + d) % len(MODELS)
            for model in MODELS[rotate:] + MODELS[:rotate]:
                init = "identity" if model == "pbn" else "reference"
                key = (model, k, d, seed, init)
                row, epochs = measure_run(binaries, key, writer, reuse)
                if model != "pbn" and archive:
                    old = tuple(map(str, key[:-1]))
                    same = (numerical_comparison(epochs) == archived_epochs[old]
                            and all(row.get(f) == archive[old].get(f)
                                    for f in e02.QUALITY))
                    row["archived_e02_match"] = str(same).lower()
                    if not same:
                        raise ValueError(f"Reference differs from E02: {old}")
                results.append(row)
                trajectories[key] = numerical_comparison(epochs)
        print(f"E02.1 K={k}, d={d} measured", flush=True)

    for k, d in SENSITIVITY:
        for seed in e02.SEEDS:
            key = ("pbn", k, d, seed, "mild_cubic")
            row, epochs = measure_run(binaries, key, writer, reuse)
            results.append(row)
            trajectories[key] = numerical_comparison(epochs)
    return results, trajectories


def measure_run(binaries, key, writer, reuse):
    model, k, d, seed, init = key
    code, scalars, epochs, targets, failure, errors = run_command(
        binaries, model, k, d, seed, init, reuse=reuse)
    success = (code == 0 and len(epochs) == 1000
               and all(e02.numeric(v) for row in epochs for v in row))
    if "test_loss" in scalars:
        raise ValueError(f"Test evaluated before validation selection: {key}")
    expected = e02.parameters("bezier" if model == "pbn" else model, k, d)
    if success and int(scalars["parameters"]) != expected:
        raise ValueError(f"Wrong model size: {key}")
    if model == "pbn" and success and int(scalars["forward_tanh"]) != 0:
        raise ValueError(f"Unexpected tanh: {key}")
    row = dict(scalars, **targets, **failure,
               status="ok" if success else "failed", exit_code=code,
               diagnostic_status="not_run")
    row.update(zip(KEYS, key))
    if not success and not row.get("failure_reason"):
        row["failure_reason"] = errors.read_text().strip() or "Invalid run log"
    for epoch in epochs:
        writer.writerow(dict(zip(writer.fieldnames, (*key, *epoch))))
    return row, epochs


def diagnostics(binaries, results, trajectories):
    """Replay networks with frozen-parameter observations at selected epochs."""
    writers = {}
    with ExitStack() as stack:
        for _, name in PBN_DIAGNOSTICS:
            file = stack.enter_context((OUT / name).open("w", newline=""))
            writers[name] = file, None
        for row in results:
            key = tuple(row[k] for k in KEYS)
            tag = name_for(*key)
            options = []
            paths = {}
            for flag, name in PBN_DIAGNOSTICS:
                if row["model"] != "pbn" and flag != "--stability":
                    continue
                path = OUT / "raw" / f"{tag}-{name}"
                paths[name] = path
                options.extend((flag, path))
            code, values, epochs, _, failure, errors = run_command(
                binaries, *key, suffix="-diagnostic", options=options)
            same = (numerical_comparison(epochs) == trajectories[key]
                    and code == row["exit_code"]
                    and failure["nonfinite_events"] == row["nonfinite_events"])
            if row["status"] == "ok":
                same = same and all(values.get(f) == row.get(f) for f in e02.QUALITY)
            else:
                same = same and all(failure.get(f) == row.get(f) for f in
                                    ("failure_epoch", "failure_batch", "failure_reason"))
            row["diagnostic_status"] = "ok" if same else "failed"
            if not same:
                row["diagnostic_failure_reason"] = (
                    errors.read_text().strip() or "Diagnostic replay differs")
            for name, path in paths.items():
                if not path.exists():
                    if row["status"] == "ok":
                        row["diagnostic_status"] = "failed"
                        row["diagnostic_failure_reason"] = f"Missing {name}"
                    continue
                with path.open(newline="") as raw:
                    reader = csv.DictReader(raw)
                    file, writer = writers[name]
                    stability = name == "numerical-stability.csv"
                    if reader.fieldnames and writer is None:
                        fields = KEYS + tuple(reader.fieldnames)
                        if stability:
                            fields += ("status", "failure_epoch", "failure_batch",
                                       "failure_reason", "nonfinite_events")
                        writer = csv.DictWriter(file, fieldnames=fields)
                        writer.writeheader()
                        writers[name] = file, writer
                    maxima = ("max_abs_z", "max_abs_h", "gradient_l2",
                              "gradient_max_abs")
                    for observation in reader:
                        writer.writerow(dict(zip(KEYS, key), **observation))
                        if stability:
                            for field in maxima:
                                if e02.numeric(observation[field]):
                                    metric = f"observed_{field}"
                                    value = float(observation[field])
                                    row[metric] = max(value, row.get(metric, 0.0))
            if row["nonfinite_events"]:
                _, writer = writers["numerical-stability.csv"]
                writer.writerow(dict(zip(KEYS, key), status="failed",
                                     **{k: row[k] for k in ("failure_epoch",
                                         "failure_batch", "failure_reason",
                                         "nonfinite_events")}))


def aggregate(results):
    groups = defaultdict(list)
    for row in results:
        key = tuple(row[k] for k in KEYS if k != "seed")
        groups[key].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        valid = [r for r in group if r["status"] == "ok"]
        common = dict(zip(("model", "depth", "width", "initialization"), key),
                      completed=len(valid), failed=len(group) - len(valid))
        summary.append(dict(common, metric="status", n=len(group)))
        names = {f for r in group for f in r if f not in KEYS and f not in
                 ("exit_code", "nonfinite_events", "failure_epoch", "failure_batch")}
        for metric in sorted(names):
            candidates = group if metric.startswith("observed_") else valid
            values = [float(r[metric]) for r in candidates
                      if e02.numeric(r.get(metric))]
            if values:
                summary.append(dict(common, metric=metric, n=len(values),
                    mean=statistics.mean(values), median=statistics.median(values),
                    minimum=min(values), maximum=max(values),
                    stdev=statistics.stdev(values) if len(values) > 1 else ""))
        for threshold in THRESHOLDS:
            metric = f"target_{threshold}_reached"
            measured = [r for r in valid if metric in r]
            if measured:
                hits = sum(r[metric] == "true" for r in measured)
                summary.append(dict(common, metric=metric, n=len(group),
                                    successes=hits, misses=len(measured) - hits))
    return groups, summary


def eligible(group):
    return len(group) == len(e02.SEEDS) and all(r["status"] == "ok" for r in group)


def mean(row, field):
    values = [float(r[field]) for r in row if r["status"] == "ok"]
    return statistics.mean(values) if values else ""


def minima(groups):
    output = []
    for model in MODELS:
        for checkpoint, field in (("final", "validation_accuracy"),
                                  ("min_loss", "best_loss_validation_accuracy")):
            for threshold in THRESHOLDS:
                candidates = []
                for key, rows in groups.items():
                    if key[0] != model or key[3] == "mild_cubic" or not eligible(rows):
                        continue
                    counts = [e02.correct_count(r, field) for r in rows]
                    total = sum(counts)
                    if total * 100 >= threshold * e02.VALIDATION_RECORDS * len(rows):
                        passes = sum(v * 100 >= threshold * e02.VALIDATION_RECORDS
                                     for v in counts)
                        candidates.append((int(rows[0]["parameters"]), -total,
                                           key, passes))
                result = dict(model=model, checkpoint=checkpoint,
                              threshold=threshold, reached=bool(candidates))
                if candidates:
                    parameters, negative, key, hits = min(candidates)
                    _, k, d, _ = key
                    result.update(parameters=parameters, depth=k, width=d,
                                  accuracy=-negative / (len(e02.SEEDS)
                                                       * e02.VALIDATION_RECORDS),
                                  seeds_at_target=hits)
                output.append(result)
    return output


def budgets(groups):
    results = []
    for k, d in e02.GRID:
        target = e02.parameters("bezier", k, d)
        kf, df = min(e02.GRID, key=lambda x: (
            abs(e02.parameters("forward", *x) - target), x[0] != k,
            e02.parameters("forward", *x), *x))
        n = e02.parameters("forward", kf, df)
        row = dict(depth=k, width=d, bezier_parameters=target,
                   ff_depth=kf, ff_width=df, ff_parameters=n,
                   difference=target - n, absolute_difference=abs(target - n),
                   relative_difference=(target - n) / n)
        for model, shape, init in (("forward", (kf, df), "reference"),
                                   ("bezier", (k, d), "reference"),
                                   ("pbn", (k, d), "identity")):
            measured = groups[(model, *shape, init)]
            row[f"{model}_completed"] = sum(r["status"] == "ok" for r in measured)
            for field in ("training_loss", "validation_accuracy", "validation_loss",
                          "inference_us", "training_seconds",
                          "training_algorithm_bytes", "inference_model_workspace_bytes"):
                row[f"{model}_{field}_mean"] = mean(measured, field)
        results.append(row)
    return results


def held_out(binaries, groups, minimum):
    selected = set()
    for model in MODELS:
        init = "identity" if model == "pbn" else "reference"
        selected.update((model, r["depth"], r["width"], init) for r in minimum
                        if r["model"] == model and r["threshold"] == 90 and r["reached"])
        for metric in ("validation_accuracy", "best_loss_validation_accuracy"):
            candidates = [(-sum(e02.correct_count(r, metric) for r in rows),
                           int(rows[0]["parameters"]), k)
                          for k, rows in groups.items()
                          if k[0] == model and k[3] == init and eligible(rows)]
            if candidates:
                selected.add(min(candidates)[2])
    held = []
    for key in sorted(selected):
        model, k, d, init = key
        for previous in groups[key]:
            seed = previous["seed"]
            code, values, _, _, failure, errors = run_command(
                binaries, model, k, d, seed, init, suffix="-selected",
                options=("--test-selected",))
            same = code == 0 and all(previous[f] == values.get(f) for f in e02.QUALITY)
            row = dict(values, **failure, status="ok" if same else "failed",
                       exit_code=code, stderr=errors.read_text().strip())
            row.update(zip(KEYS, (model, k, d, seed, init)))
            held.append(row)
    return held


def report(binaries, results):
    metrics = sorted({f for r in results for f in r if f not in KEYS})
    e02.write(OUT / "runs.csv", KEYS + tuple(metrics), results)
    groups, summary = aggregate(results)
    minimum = minima(groups)
    e02.write(OUT / "minimum-configurations.csv", ("model", "checkpoint",
              "threshold", "reached", "depth", "width", "parameters",
              "accuracy", "seeds_at_target"), minimum)
    pairs = budgets(groups)
    e02.write(OUT / "parameter-efficiency.csv", tuple(pairs[0]), pairs)
    tests = held_out(binaries, groups, minimum)
    test_fields = sorted({f for row in tests for f in row if f not in KEYS})
    e02.write(OUT / "selected-test.csv", KEYS + tuple(test_fields), tests)
    _, test_summary = aggregate(tests)
    summary.extend(r for r in test_summary if r["metric"] in
                   ("test_accuracy", "test_loss", "best_test_accuracy", "best_test_loss"))
    pair = [r for r in results if (r["depth"], r["width"]) in SENSITIVITY
            and r["model"] == "pbn"]
    _, sensitivity = aggregate(pair)
    fields = ("model", "depth", "width", "initialization", "metric") + STATISTICS
    e02.write(OUT / "initialization-sensitivity.csv", fields, sensitivity)
    e02.write(OUT / "summary.csv", fields, summary)


def verify_failure(binaries):
    code, _, _, _, failure, _ = run_command(
        binaries, "pbn", 4, 16, 42, "identity", "-overflow-test",
        options=("--lr", "3e38"))
    if code == 0 or failure.get("failure_epoch") != "1" or failure.get("failure_batch") != "1":
        raise ValueError(f"Injected overflow was not reported: {failure}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-only", action="store_true")
    parser.add_argument("--reuse-measurements", action="store_true",
                        help="read the existing raw primary runs, rerun diagnostics")
    args = parser.parse_args()
    os.chdir(e02.ROOT)
    os.environ["LC_ALL"] = "C"
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--exit-code", "cdf9550", "--", "src/ff_network.c",
                    "src/ff_optimizer.c", "src/b_network.c", "src/b_optimizer.c",
                    "src/dataset.c", "include/ff", "include/b", "include/nn"],
                   check=True)
    binaries = compile_models()
    verify_failure(binaries)
    print("All topology tests and injected overflow check passed", flush=True)
    if args.tests_only:
        return
    with (OUT / "training-trace.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=KEYS + (
            "epoch", "samples", "training_seconds", "loss", "validation_loss",
            "validation_accuracy"))
        writer.writeheader()
        results, trajectories = measure(binaries, writer, args.reuse_measurements)
    diagnostics(binaries, results, trajectories)
    report(binaries, results)
    print(f"{len(results)} runs; results in {OUT}", flush=True)


if __name__ == "__main__":
    main()
