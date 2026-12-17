#!/usr/bin/env python3
"""Run the E02 Iris grid, keep validation separate, and aggregate CSV."""
import csv
import math
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(".cache/linux_x86_64/e02")
MODELS = ("forward", "bezier")
SEEDS = range(42, 47)
THRESHOLDS = (80, 85, 90, 93)
VALIDATION_RECORDS = 30
A = {(4, d) for d in (1, 2, 3, 4, 6, 8, 12, 16)}
C = {(k, d) for k in (0, 1, 2, 4) for d in (1, 2, 3, 4)}
GRID = sorted(A | C)
KEYS = ("model", "depth", "width", "seed")
QUALITY = ("training_loss", "training_accuracy", "validation_loss",
           "validation_accuracy", "best_validation_loss", "best_loss_epoch",
           "best_loss_validation_accuracy", "best_validation_accuracy",
           "best_accuracy_epoch", "best_training_loss",
           "best_training_accuracy", "loss_gap", "accuracy_gap",
           "best_loss_gap", "best_accuracy_gap")


def write(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_command(command, stdout, stderr):
    with stdout.open("w") as out, stderr.open("w") as err:
        return subprocess.run(command, stdout=out, stderr=err, check=False)


def numeric(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def parse_log(path):
    scalar, epochs, targets = {}, [], {}
    with path.open(newline="") as file:
        for fields in csv.reader(file):
            if len(fields) == 6 and fields[0].isdigit():
                epochs.append(fields)
            elif (len(fields) == 6 and fields[0] == "threshold"
                  and fields[1].isdigit()):
                _, percent, hit, epoch, samples, seconds = fields
                for field, value in zip(
                    ("reached", "epoch", "samples", "seconds"),
                    (hit, epoch, samples, seconds),
                ):
                    targets[f"target_{percent}_{field}"] = value
            elif len(fields) == 2 and numeric(fields[1]):
                scalar[fields[0]] = fields[1]
    return scalar, epochs, targets


def stream_trace(writer, path, key):
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            writer.writerow(dict(key, **row))


def trace_writer(file, header):
    writer = csv.DictWriter(file, fieldnames=KEYS + tuple(header.split(",")))
    writer.writeheader()
    return writer


def tag(model, k, d, seed):
    return f"{model}-k{k}-d{d}-s{seed}"


def call(binary, model, seed, *args):
    return [str(binary), f"--{model}", "--epochs", "1000", "--seed",
            str(seed), "--batch", "16", "--lr", "0.001", *map(str, args)]


def compile_grid():
    binaries = {}
    for k, d in GRID:
        cache = OUT / f"k{k}-d{d}"
        command = ["make", "-s", "-j4", "PLATFORM=linux_x86_64",
                   f"CACHE={cache}", f"EXTRA_CPPFLAGS=-DNN_DEPTH={k} -DNN_WIDTH={d}",
                   "build", "test"]
        result = run_command(command, OUT / f"tests-k{k}-d{d}.log",
                             OUT / f"tests-k{k}-d{d}.stderr")
        result.check_returncode()
        binaries[k, d] = cache / "release/bezier_nn"
    return binaries


def measure_grid(binaries):
    results = []
    raw = OUT / "raw"
    raw.mkdir(exist_ok=True)
    with (
        (OUT / "training-trace.csv").open("w", newline="") as learning,
        (OUT / "forward-trace.csv").open("w", newline="") as forward,
        (OUT / "bezier-trace.csv").open("w", newline="") as bezier,
        (OUT / "bezier-coefficients.csv").open("w", newline="") as coefficients,
        (OUT / "bezier-activations.csv").open("w", newline="") as activations,
    ):
        epoch_writer = trace_writer(learning, "epoch,samples,training_seconds,loss,"
                                    "validation_loss,validation_accuracy")
        trace_fields = ("source_row,layer,target,prediction,loss,features,"
                        "preactivations,state,logits,probabilities,t,coefficients")
        trace = {"forward": trace_writer(forward, trace_fields),
                 "bezier": trace_writer(bezier, trace_fields)}
        coeff_writer = trace_writer(coefficients, "epoch,layer,neuron,c0,c1,c2,c3,"
                                    "dc0,dc1,dc2,dc3,min_z,max_z,min_h,max_h,"
                                    "mean_abs_dL_dh,saturation")
        activation_writer = trace_writer(activations, "epoch,layer,neuron,z,t,"
                                         "activation,slope,observed_min_z,"
                                         "observed_max_z")

        for k, d in GRID:
            for seed in SEEDS:
                for model in (MODELS if seed % 2 == 0 else MODELS[::-1]):
                    key = dict(zip(KEYS, (model, k, d, seed)))
                    name = tag(model, k, d, seed)
                    path = raw / f"{name}.log"
                    errors = raw / f"{name}.stderr"
                    trace_path = raw / f"{name}-trace.csv"
                    options = ("--trace", trace_path) if model == "forward" else ()
                    binary = binaries[k, d]
                    run = run_command(call(binary, model, seed, *options),
                                      path, errors)
                    scalars, epochs, targets = parse_log(path)
                    valid = run.returncode == 0 and len(epochs) == 1000 and all(
                        numeric(value) for epoch in epochs for value in epoch)
                    if valid and int(scalars["parameters"]) != parameters(model, k, d):
                        raise ValueError(f"{name}: parameter count differs from model layout")
                    assert "test_loss" not in scalars
                    status = "ok" if valid else "failed"
                    diagnostics = "not_run"

                    for epoch in epochs:
                        epoch_writer.writerow(dict(zip(
                            epoch_writer.fieldnames, (*key.values(), *epoch))))
                    if valid and model == "forward":
                        stream_trace(trace[model], trace_path, key)
                        diagnostics = "ok"
                    if valid and model == "bezier":
                        coeff = raw / f"{name}-coeff.csv"
                        act = raw / f"{name}-act.csv"
                        replay_log = raw / f"{name}-diagnostic.log"
                        replay = run_command(call(
                            binary, model, seed, "--trace", trace_path,
                            "--coefficients", coeff, "--activations", act,
                        ), replay_log, raw / f"{name}-diagnostic.stderr")
                        other, replay_epochs, _ = parse_log(replay_log)
                        equal = replay.returncode == 0 and (
                            [r[:2] + r[3:] for r in replay_epochs]
                            == [r[:2] + r[3:] for r in epochs]
                        ) and all(scalars.get(k) == other.get(k) for k in QUALITY)
                        diagnostics = "ok" if equal else "failed"
                        if equal:
                            stream_trace(trace[model], trace_path, key)
                            stream_trace(coeff_writer, coeff, key)
                            stream_trace(activation_writer, act, key)
                    results.append(dict(scalars, **targets, **key, status=status,
                                        diagnostics=diagnostics, exit_code=run.returncode,
                                        failure_reason="" if valid else
                                        errors.read_text().strip() or
                                        "Incomplete or nonfinite training log"))
            print(f"K={k}, d={d} completed", flush=True)
    return results


def statistics_rows(results):
    groups = {}
    for row in results:
        key = tuple(row[name] for name in KEYS[:-1])
        groups.setdefault(key, []).append(row)
    summaries, lookup = [], {}
    for key, group in sorted(groups.items()):
        valid = [r for r in group if r["status"] == "ok"]
        lookup[key] = valid
        rejected = len(group) - len(valid)
        metric_keys = {k for row in valid for k, v in row.items()
                       if k not in KEYS and k != "exit_code" and numeric(v)}
        for metric in sorted(metric_keys):
            values = [float(row[metric]) for row in valid
                      if numeric(row.get(metric))]
            summaries.append(dict(zip(KEYS[:-1], key), metric=metric,
                mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values),
                stdev=statistics.stdev(values) if len(values) > 1 else "",
                n=len(values), valid=len(valid), failed=rejected))
        for percent in THRESHOLDS:
            field = f"target_{percent}_reached"
            measured = [r for r in valid if field in r]
            if measured:
                passes = sum(r[field] == "true" for r in measured)
                summaries.append(dict(zip(KEYS[:-1], key), metric=field,
                    n=len(group), valid=len(valid), failed=rejected,
                    successes=passes, misses=len(measured) - passes))
        if not valid:
            summaries.append(dict(zip(KEYS[:-1], key), metric="status",
                                  n=0, valid=0, failed=rejected))
    return summaries, lookup


def average(rows, field):
    return statistics.mean(float(row[field]) for row in rows) if rows else None


def parameters(model, k, d):
    return k * (2*d*d + d) + 8*d + 3 + (4*(k+1)*d if model == "bezier" else 0)


def correct_count(row, field):
    return round(float(row[field]) * VALIDATION_RECORDS)


def parameter_pairs(groups):
    pairs = []
    for k, d in GRID:
        n = parameters("bezier", k, d)
        keys = lambda t: (abs(parameters("forward", *t) - n), t[0] != k,
                          parameters("forward", *t), *t)
        kf, df = min(GRID, key=keys)
        nf = parameters("forward", kf, df)
        row = dict(bnn_depth=k, bnn_width=d, bnn_parameters=n, ff_depth=kf,
                   ff_width=df, ff_parameters=nf, difference=n-nf,
                   absolute_difference=abs(n-nf), relative_difference=(n-nf)/nf)
        for label, key in (("bnn", ("bezier", k, d)), ("ff", ("forward", kf, df))):
            for field in ("validation_loss", "validation_accuracy", "inference_us",
                          "training_seconds", "training_peak_mib",
                          "training_algorithm_bytes", "inference_model_workspace_bytes"):
                row[f"{label}_{field}_mean"] = average(groups[key], field)
            row[f"{label}_valid_seeds"] = len(groups[key])
        pairs.append(row)
    return pairs


def minima(groups):
    rows = []
    for model in MODELS:
        for label, field in (("final", "validation_accuracy"),
                             ("min_loss", "best_loss_validation_accuracy")):
            for threshold in THRESHOLDS:
                candidates = []
                for key, runs in groups.items():
                    m, k, d = key
                    if m != model or len(runs) != len(SEEDS):
                        continue
                    correct = sum(correct_count(row, field) for row in runs)
                    if 100 * correct >= threshold * VALIDATION_RECORDS * len(runs):
                        candidates.append((parameters(m, k, d), -correct, k, d))
                row = dict(model=model, checkpoint=label, threshold=threshold,
                           reached=bool(candidates))
                if candidates:
                    n, negative_correct, k, d = min(candidates)
                    eligible = groups[model, k, d]
                    row.update(depth=k, width=d, parameters=n,
                               accuracy=-negative_correct / (VALIDATION_RECORDS * len(eligible)),
                               seeds_at_target=sum(100 * correct_count(r, field)
                                   >= threshold * VALIDATION_RECORDS for r in eligible))
                rows.append(row)
    return rows


def held_out(groups, smallest, binaries):
    selected = set()
    for model in MODELS:
        for field in ("validation_accuracy", "best_loss_validation_accuracy"):
            candidates = [(-sum(correct_count(r, field) for r in rs),
                           parameters(*key), key)
                          for key, rs in groups.items()
                          if key[0] == model and len(rs) == len(SEEDS)]
            if candidates:
                selected.add(min(candidates)[2])
    selected.update((r["model"], r["depth"], r["width"]) for r in smallest
                    if r["reached"] and r["threshold"] == 90)
    rows = []
    for model, k, d in sorted(selected):
        for seed in SEEDS:
            path = OUT / "raw" / f"{tag(model, k, d, seed)}-selected.log"
            errors = path.with_suffix(".stderr")
            run = run_command(call(binaries[k, d], model, seed, "--test-selected"),
                              path, errors)
            values, _, _ = parse_log(path)
            previous = next(r for r in groups[model, k, d] if r["seed"] == seed)
            status = "ok" if run.returncode == 0 and all(
                values.get(field) == previous.get(field) for field in QUALITY
            ) else "failed"
            rows.append(dict(values, model=model, depth=k, width=d, seed=seed,
                             status=status, exit_code=run.returncode,
                             failure_reason="" if status == "ok" else
                             errors.read_text().strip() or
                             "Held-out replay differs from validation run"))
    return rows


def main():
    os.chdir(ROOT)
    os.environ["LC_ALL"] = "C"
    OUT.mkdir(parents=True, exist_ok=True)
    binaries = compile_grid()
    results = measure_grid(binaries)
    metrics = sorted({k for row in results for k in row if k not in KEYS})
    write(OUT / "runs.csv", KEYS + tuple(metrics), results)
    summaries, groups = statistics_rows(results)
    pairs = parameter_pairs(groups)
    write(OUT / "parameter-efficiency.csv", tuple(pairs[0]), pairs)
    smallest = minima(groups)
    write(OUT / "minimum-configurations.csv", ("model", "checkpoint", "threshold",
          "reached", "depth", "width", "parameters", "accuracy", "seeds_at_target"),
          smallest)
    selected = held_out(groups, smallest, binaries)
    metrics = sorted({k for row in selected for k in row if k not in KEYS})
    write(OUT / "selected-test.csv", KEYS + tuple(metrics), selected)
    test_summaries, _ = statistics_rows(selected)
    summaries.extend(r for r in test_summaries if r["metric"] in
                     ("test_loss", "test_accuracy", "best_test_loss",
                      "best_test_accuracy"))
    write(OUT / "summary.csv", KEYS[:-1] + ("metric", "mean", "median", "minimum",
          "maximum", "stdev", "n", "valid", "failed", "successes", "misses"),
          summaries)
    print(f"{len(results)} main runs, {len(selected)} selected test runs", flush=True)


if __name__ == "__main__":
    main()
