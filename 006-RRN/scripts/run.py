#!/usr/bin/env python3
"""Run the C plan in independent processes and export joined Iris measurements."""
import csv
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import platform
import shlex
import statistics as stats
import subprocess
import sys

KEYS = ("model", "depth", "width", "seed", "max_iterations", "lambda_c")
GROUP = tuple(field for field in KEYS if field != "seed")
TARGETS = (80, 85, 90, 92, 93)
FIELDS = {
    "epoch": ("epoch", "samples", "training_loss", "validation_loss",
              "validation_accuracy", "training_seconds", "training_hard_loss",
              "training_soft_loss", "training_objective", "training_soft_steps",
              "validation_soft_loss", "validation_objective", "validation_soft_steps"),
    "stability": ("epoch", "activation_max_abs", "gradient_max_abs",
                  "gradient_norm", "activation_nan", "activation_inf", "gradient_nan",
                  "gradient_inf", "state_nan", "state_inf"),
    "step": ("checkpoint", "split", "epoch", "source_row", "iteration", "logit_0",
             "logit_1", "logit_2", "router_score", "q", "p", "loss", "hard_stop"),
    "route": ("checkpoint", "split", "epoch", "source_row", "class", "iterations",
              "router_calls", "router_stop", "prediction", "loss", "soft_loss",
              "objective", "expected_iterations", "soft_prediction", "first_step_loss"),
    "quality": ("checkpoint", "split", "epoch", "loss", "accuracy", "soft_loss",
                "objective", "expected_iterations", "soft_accuracy"),
    "latency": ("source_row", "inference_us"),
    "timing": ("mode", "mean_us", "median_us", "samples_per_second"),
    "threshold": ("percent", "epoch", "seconds"),
    "memory": ("parameters", "parameter_bytes", "gradient_bytes", "adam_moment_bytes",
               "adam_control_bytes", "training_trace_bytes",
               "training_backward_workspace_bytes", "inference_activation_bytes",
               "dataset_bytes", "training_algorithm_bytes"),
    "result": ("training_seconds", "training_peak_mib", "best_loss_epoch",
               "best_accuracy_epoch", "best_validation_accuracy", "activation_max_abs",
               "gradient_max_abs", "gradient_norm"),
    "failure": ("failure_epoch", "failure_batch", "failure_reason"),
}
ROUTING_STATS = ("checkpoint", "split", "epoch", "n", "mean", "median", "minimum",
                 "maximum", "stdev", "router_stops", "forced_stops", "degenerate",
                 "hard_loss", "hard_accuracy", "soft_loss", "soft_accuracy",
                 "objective", "expected_iterations", "soft_minus_hard_iterations",
                 "soft_minus_hard_loss", "soft_minus_hard_accuracy",
                 "different_predictions", "iteration_first_loss_correlation",
                 "mean_router_calls", "mean_macs", "mean_parameters_used")
DISTRIBUTION = ("checkpoint", "split", "epoch", "dimension", "value", "n",
                "mean_iterations", "accuracy", "loss")
CONFIG = {"epochs": 1000, "batch": 16, "learning_rate": 0.001, "split_seed": 51,
          "shuffle_seed": "0xa6c172e34b592d08", "precision": "binary32",
          "optimizer": "adam", "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8}


def writer(file, fields):
    output = csv.DictWriter(file, fields, extrasaction="ignore", lineterminator="\n")
    output.writeheader()
    return output


def save(path, rows, fields=None):
    if fields is None:
        fields = tuple(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as file:
        writer(file, fields).writerows(rows)


def parse(stdout):
    parsed = defaultdict(list)
    for name, *values in csv.reader(stdout.splitlines()):
        fields = FIELDS.get(name)
        if fields is not None:
            if len(fields) != len(values):
                raise ValueError(f"{name}: expected {len(fields)} fields, got {len(values)}")
            parsed[name].append(dict(zip(fields, values)))
    return parsed


def group_of(row):
    return tuple(row.get(field, "") for field in GROUP)


def average(rows, field):
    return stats.fmean(float(row[field]) for row in rows)


def accuracy(rows, field="prediction"):
    return stats.fmean(row["class"] == row[field] for row in rows)


def route_stats(rows, steps, adaptive):
    common = {field: rows[0][field] for field in ("checkpoint", "split", "epoch")}
    counts = [int(row["iterations"]) for row in rows]
    router_calls = [int(row["router_calls"]) for row in rows]
    stops = sum(int(row["router_stop"]) for row in rows)
    iteration_mean = stats.fmean(counts)
    result = dict(common, n=len(rows), mean=iteration_mean, median=stats.median(counts),
                  minimum=min(counts), maximum=max(counts), stdev=stats.pstdev(counts),
                  router_stops=stops, forced_stops=len(rows) - stops,
                  hard_loss=average(rows, "loss"), hard_accuracy=accuracy(rows),
                  mean_router_calls=stats.fmean(router_calls),
                  mean_macs=stats.fmean(12 + 21 * (t - 1) + 3 * r
                                       for t, r in zip(counts, router_calls)),
                  mean_parameters_used=stats.fmean(15 + 9 * (t > 1) + 4 * (r > 0)
                                                   for t, r in zip(counts, router_calls)))
    if adaptive:
        first_loss = [float(row["first_step_loss"]) for row in rows]
        expected = average(rows, "expected_iterations")
        soft_loss = average(rows, "soft_loss")
        soft_accuracy = accuracy(rows, "soft_prediction")
        result.update(degenerate=int(min(counts) == max(counts)), soft_loss=soft_loss,
                      soft_accuracy=soft_accuracy, objective=average(rows, "objective"),
                      expected_iterations=expected,
                      soft_minus_hard_iterations=expected - iteration_mean,
                      soft_minus_hard_loss=soft_loss - result["hard_loss"],
                      soft_minus_hard_accuracy=soft_accuracy - result["hard_accuracy"],
                      different_predictions=sum(row["prediction"] != row["soft_prediction"]
                                                for row in rows))
        if min(counts) != max(counts) and min(first_loss) != max(first_loss):
            result["iteration_first_loss_correlation"] = stats.correlation(counts, first_loss)

    distribution = []
    for dimension, source, values in (("iteration", "iterations", range(1, steps + 1)),
                                      ("class", "class", range(3))):
        for value in values:
            selected = [row for row in rows if int(row[source]) == value]
            entry = dict(common, dimension=dimension, value=value, n=len(selected))
            if selected:
                entry.update(mean_iterations=average(selected, "iterations"),
                             accuracy=accuracy(selected), loss=average(selected, "loss"))
            distribution.append(entry)
    return result, distribution


def add_quality(run, rows):
    for score in rows:
        stage = score["checkpoint"]
        if stage == "initial":
            continue
        split = "training" if score["split"] == "train" else score["split"]
        prefix = ("best_" if stage == "best" else "") + split
        for field in ("loss", "accuracy", "soft_loss", "objective",
                      "expected_iterations", "soft_accuracy"):
            if score[field]:
                destination = f"{prefix}_{field}"
                if prefix == "best_validation" and field == "accuracy":
                    destination = "best_loss_validation_accuracy"
                run[destination] = float(score[field])
    stages = ("", "best_")
    for stage in stages:
        for target in ("validation", "test"):
            for field in ("loss", "accuracy"):
                test_field = f"{stage}{target}_{field}"
                if target == "validation" and stage and field == "accuracy":
                    test_field = "best_loss_validation_accuracy"
                name = f"{stage}{field}_gap" if target == "validation" \
                    else f"{stage}test_{field}_gap"
                run[name] = run[f"{stage}training_{field}"] - run[test_field]


def add_operations(run, route):
    run["prediction_argmax_comparisons"] = 2
    run["forward_softmax_comparisons"] = 2
    for field, value in (("subtractions", 3), ("additions", 3), ("exp", 3),
                         ("multiplications", 3), ("divisions", 1)):
        run[f"forward_softmax_{field}"] = value
    if run["model"] == "forward":
        w, d = int(run["width"]), int(run["depth"])
        run.update(forward_macs=7 * w + 2 * d * w * w, forward_tanh=(d + 1) * w,
                   forward_router_calls=0, forward_router_comparisons=0,
                   forward_iteration_budget_comparisons=0,
                   parameters_used=int(run["parameters"]), weights=7*w + 2*d*w*w,
                   biases=(d + 1)*w + 3, backward_dense_macs=10*w + 4*d*w*w,
                   bezier_coefficients=0, forward_bezier=0,
                   forward_activation_multiplications=0, forward_activation_additions=0)
    else:
        mean_steps = route["mean"]
        calls = route["mean_router_calls"]
        adaptive = run["model"] == "rrn-adaptive"
        # Executed C budget checks: loop condition and, when adaptive, terminal check.
        loop_checks = mean_steps + route["forced_stops"] / route["n"]
        budget_checks = loop_checks + mean_steps if adaptive else loop_checks
        run.update(forward_macs=route["mean_macs"], forward_tanh=0,
                   forward_router_calls=calls, forward_router_comparisons=calls,
                   forward_iteration_budget_comparisons=budget_checks,
                   parameters_used=route["mean_parameters_used"],
                   weights=21 + 3*adaptive, biases=3 + adaptive,
                   bezier_coefficients=0, forward_bezier=0,
                   forward_activation_multiplications=0, forward_activation_additions=0)
    run["forward_multiplications"] = run["forward_macs"]
    run["forward_additions"] = run["forward_macs"]
    run["forward_comparisons"] = (2 + run["forward_router_comparisons"]
                                  + run["forward_iteration_budget_comparisons"])
    run["forward_exp"] = 3
    run["forward_log"] = 0


def collect(item, output, streams, metadata):
    key = {field: item[field] for field in KEYS}
    run = dict(key, **CONFIG, **metadata, status="failed", exit_code=output.returncode)
    data = parse(output.stdout)
    for tag in ("epoch", "step", "route", "quality", "latency"):
        streams[tag].writerows(dict(key, **row) for row in data[tag])

    if output.returncode or not data["result"]:
        failure = data["failure"][-1] if data["failure"] else {}
        run.update(failure, error=output.stderr.strip())
        if not run.get("failure_reason"):
            run["failure_reason"] = "process_or_missing_result"
        observations = data["stability"]
        epoch = run.get("failure_epoch", "0")
        if not observations or observations[-1]["epoch"] != epoch:
            observations.append(dict(epoch=epoch))
        observations[-1].update(failure_batch=run.get("failure_batch", 0),
                                failure_reason=run["failure_reason"])
        streams["stability"].writerows(dict(key, **row) for row in observations)
        return run

    streams["stability"].writerows(dict(key, **row) for row in data["stability"])
    if len(data["epoch"]) != CONFIG["epochs"] or len(data["quality"]) != 7:
        raise ValueError(f"Incomplete successful run: {key}")
    run.update(data["result"][0])
    run.update(data["memory"][0])
    run["status"] = "ok"
    add_quality(run, data["quality"])
    run["training_samples_per_second"] = 90000 / float(run["training_seconds"])
    run["adam_bytes"] = int(run["adam_moment_bytes"]) + int(run["adam_control_bytes"])
    run["model_bytes"] = int(run["parameter_bytes"])
    run["inference_bytes"] = run["model_bytes"] + int(run["inference_activation_bytes"]) + 12
    run["inference_model_workspace_bytes"] = run["inference_bytes"] + 12
    run["initialization"] = ("reference_glorot" if item["model"] == "forward"
                             else "glorot_wh_quarter_zero_bias")
    for row in data["threshold"]:
        prefix = f"target_{row['percent']}_"
        epoch = int(row["epoch"])
        run[prefix + "reached"] = int(epoch > 0)
        if epoch:
            run.update({prefix + "epoch": epoch, prefix + "samples": epoch * 90,
                        prefix + "seconds": float(row["seconds"])})
    for row in data["timing"]:
        prefix = "class_" if row["mode"] == "class" else ""
        run.update({prefix + "inference_mean_us": float(row["mean_us"]),
                    prefix + "inference_us": float(row["median_us"]),
                    prefix + "inference_samples_per_second": float(row["samples_per_second"])})

    groups = defaultdict(list)
    for row in data["route"]:
        groups[(row["checkpoint"], row["split"], row["epoch"])].append(row)
    final_validation = None
    for (checkpoint, split, _), records in groups.items():
        numbers, distribution = route_stats(records, int(item["max_iterations"]),
                                           item["model"] == "rrn-adaptive")
        streams["route_stats"].writerow(dict(key, **numbers))
        streams["distribution"].writerows(dict(key, **row) for row in distribution)
        if checkpoint == "final" and split == "validation":
            final_validation = numbers
            for field in ROUTING_STATS[3:]:
                if field in numbers:
                    run[f"routing_{field}"] = numbers[field]
    add_operations(run, final_validation)
    return run


def aggregate(runs, out):
    groups = defaultdict(list)
    for row in runs:
        groups[group_of(row)].append(row)
    summary = []
    minima = []
    efficiency = []
    for group, rows in groups.items():
        key = dict(zip(GROUP, group))
        good = [row for row in rows if row["status"] == "ok"]
        common = dict(key, n=len(rows), valid=len(good), failed=len(rows) - len(good))
        summary.append(dict(common, metric="status"))
        metrics = set().union(*(row.keys() for row in good)) - set(KEYS) - CONFIG.keys()
        for field in sorted(metrics):
            values = []
            for row in good:
                try:
                    value = float(row[field])
                except (KeyError, ValueError, TypeError):
                    continue
                if math.isfinite(value):
                    values.append(value)
            if not values:
                continue
            entry = dict(common, metric=field, values=len(values), mean=stats.fmean(values),
                         median=stats.median(values), minimum=min(values), maximum=max(values),
                         stdev=stats.stdev(values) if len(values) > 1 else "")
            if field.startswith("target_") and field.endswith("_reached"):
                entry.update(successes=int(sum(values)), misses=len(values) - int(sum(values)))
            summary.append(entry)
        if good:
            parameters = int(good[0]["parameters"])
            efficiency.append(dict(common, parameters=parameters,
                                   difference_from_28=parameters - 28,
                                   nearest_ff=int(group[0] == "forward" and abs(parameters-28) == 1),
                                   validation_accuracy=average(good, "validation_accuracy"),
                                   test_accuracy=average(good, "test_accuracy"),
                                   training_seconds=average(good, "training_seconds"),
                                   inference_us=average(good, "class_inference_us"),
                                   inference_bytes=good[0]["inference_bytes"]))
    for model in dict.fromkeys(group[0] for group in groups):
        for stage, metric in (("final", "validation_accuracy"),
                              ("best", "best_loss_validation_accuracy")):
            for threshold in TARGETS:
                eligible = []
                for group, rows in groups.items():
                    if group[0] != model or any(row["status"] != "ok" for row in rows):
                        continue
                    mean = average(rows, metric)
                    if mean * 100 + 1e-7 >= threshold:
                        eligible.append((int(rows[0]["parameters"]), -mean, group, rows))
                result = dict(model=model, checkpoint=stage, threshold=threshold,
                              reached=int(bool(eligible)))
                if eligible:
                    parameters, mean, group, rows = min(eligible)
                    result.update(dict(zip(GROUP, group)), parameters=parameters,
                                  accuracy=-mean, seeds_at_target=sum(
                                      float(row[metric]) * 100 + 1e-7 >= threshold
                                      for row in rows))
                minima.append(result)
    save(out / "summary.csv", summary, GROUP + ("metric", "mean", "median", "minimum",
         "maximum", "stdev", "n", "valid", "failed", "values", "successes", "misses"))
    save(out / "parameter-efficiency.csv", efficiency, GROUP + (
        "parameters", "difference_from_28", "nearest_ff", "validation_accuracy",
        "test_accuracy", "training_seconds", "inference_us", "inference_bytes",
        "n", "valid", "failed"))
    save(out / "minimum-configurations.csv", minima)


def paired_comparisons(runs, out):
    models = {(group_of(row), row["seed"]): row for row in runs}
    pairs = []
    metrics = ("validation_accuracy", "test_accuracy", "validation_loss", "test_loss",
               "training_seconds", "class_inference_us", "forward_macs", "inference_bytes")
    for row in runs:
        if row["model"] != "rrn-adaptive":
            continue
        references = (("rrn-fixed-k", "", "", row["max_iterations"], "0.00"),
                      ("forward", "0", "3", "", ""), ("forward", "1", "2", "", ""))
        for key in references:
            reference = models[key, row["seed"]]
            pair = {field: row[field] for field in KEYS}
            pair.update({f"reference_{field}": value for field, value in zip(GROUP, key)})
            pair.update(status=row["status"], reference_status=reference["status"])
            if row["status"] == reference["status"] == "ok":
                pair.update({f"delta_{field}": float(row[field]) - float(reference[field])
                             for field in metrics})
            pairs.append(pair)
    save(out / "paired-comparisons.csv", pairs)


def environment(data, env):
    cpu_info = Path("/proc/cpuinfo").read_text()
    cpu = next(line.partition(":")[2].strip() for line in cpu_info.splitlines()
               if line.startswith("model name"))
    cmd = shlex.split(env.get("RRN_CC", "gcc"))
    compiler = subprocess.check_output(cmd + ["--version"], text=True, env=env)
    return {"dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest()
            if data.is_file() else "", "platform": platform.platform(),
            "cpu": cpu, "compiler": compiler.splitlines()[0],
            "compiler_flags": env.get("RRN_CFLAGS", "")}


def main(binary, data, out):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LC_ALL="C")
    metadata = environment(data, env)
    plan = list(csv.DictReader(subprocess.check_output([binary, "--list"],
                               text=True, env=env).splitlines()))
    if len(plan) != 150 or len({tuple(row[field] for field in KEYS) for row in plan}) != 150:
        raise ValueError("Invalid 150-run condition/seed plan")
    names = {"epoch": "training-trace", "stability": "numerical-stability",
             "step": "routing-trace", "route": "routing-samples",
             "route_stats": "routing-statistics", "distribution": "routing-distribution",
             "quality": "quality-checkpoints", "latency": "inference-latency"}
    fields = dict(FIELDS, route_stats=ROUTING_STATS, distribution=DISTRIBUTION)
    fields["stability"] += ("failure_batch", "failure_reason")
    fields["epoch"] = ("epoch", "samples", "training_seconds") + tuple(
        field for field in FIELDS["epoch"] if field not in ("epoch", "samples", "training_seconds"))
    runs = []
    with ExitStack() as stack:
        streams = {tag: writer(stack.enter_context(
            (out / f"{name}.csv").open("w", newline="")), KEYS + fields[tag])
                   for tag, name in names.items()}
        for i, item in enumerate(plan, 1):
            output = subprocess.run([binary, "--run", item["condition"], item["seed"],
                                     str(data)], text=True, env=env, capture_output=True)
            run = collect(item, output, streams, metadata)
            runs.append(run)
            print(f"[{i:3}/{len(plan)}] {item['model']} {item['condition']} "
                  f"seed={item['seed']} {run['status']}\n", flush=True)
    columns = sorted(set().union(*(row.keys() for row in runs)) - set(KEYS))
    save(out / "runs.csv", runs, KEYS + tuple(columns))
    save(out / "selected-test.csv", runs, KEYS + (
        "status", "test_loss", "test_accuracy", "best_test_loss", "best_test_accuracy",
        "test_soft_loss", "test_soft_accuracy", "best_test_soft_loss",
        "best_test_soft_accuracy", "best_loss_epoch", "failure_reason"))
    aggregate(runs, out)
    paired_comparisons(runs, out)
    failed = sum(row["status"] != "ok" for row in runs)
    print(f"{len(runs) - failed}/{len(runs)} completed; {failed} failed. CSV: {out}")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])))
