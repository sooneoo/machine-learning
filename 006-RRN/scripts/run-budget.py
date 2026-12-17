#!/usr/bin/env python3
"""Measure the compact C layouts, pick validation minima, then unlock the test set."""
import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import math
import os
import statistics
import subprocess
import sys

from run import CONFIG, FIELDS, environment, parse, save, writer

KEYS = ("profile", "mode", "feature_mask", "seed")
GROUP = ("profile", "mode", "feature_mask")
FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
METRICS = (
    "training_accuracy", "validation_accuracy", "validation_loss", "test_accuracy",
    "test_loss", "best_validation_loss", "class_inference_us", "training_seconds",
    "parameters_used", "validation_macs", "mean_steps", "router_stops",
    "different_classes_vs_fixed", "fixed_path_accuracy", "fixed_path_loss",
    "inference_bytes", "train_bytes", "training_peak_mib"
)
THRESHOLDS = (85, 90, 93)


def group_key(row):
    return tuple(row[k] for k in GROUP)


def mask_names(mask):
    return "+".join(name for i, name in enumerate(FEATURES) if mask & (1 << i))


def number_average(rows, field):
    return statistics.fmean(float(row[field]) for row in rows)


def assess_routes(run, samples, steps, split):
    selected = [r for r in samples if r["checkpoint"] == "final" and r["split"] == split]
    final_step = {r["source_row"]: r for r in steps if r["checkpoint"] == "final"
                  and r["split"] == split and r["iteration"] == "4"}
    if not selected or len(selected) != len(final_step):
        raise ValueError(f"Missing final forward paths for {split}")
    inputs, states, edges = (int(run[k]) for k in ("inputs", "states", "recurrent_edges"))
    lengths, macs, used, fixed_losses = [], [], [], []
    changed = fixed_correct = stops = 0

    for row in selected:
        count = int(row["iterations"])
        routes = int(row["router_calls"])
        lengths.append(count)
        stops += int(row["router_stop"])
        macs.append(states * inputs * count + edges * (count - 1) + states * routes)
        involved = states * (inputs + 1) + int(run["recurrent_parameters"]) * (count > 1)
        used.append(involved + (states + 1) * (routes > 0))
        logits = tuple(float(final_step[row["source_row"]][f"logit_{j}"]) for j in range(3))
        fixed = max(range(3), key=logits.__getitem__)
        target = int(row["class"])
        fixed_correct += fixed == target
        changed += fixed != int(row["prediction"])
        largest = logits[fixed]
        fixed_losses.append(largest - logits[target]
                            + math.log(sum(math.exp(value - largest) for value in logits)))

    prefix = "" if split == "validation" else "test_"
    fields = {
        f"{split}_macs": statistics.fmean(macs),
        prefix + "parameters_used": statistics.fmean(used),
        prefix + "mean_steps": statistics.fmean(lengths),
        prefix + "router_stops": stops,
        prefix + "multiple_lengths": int(max(lengths) != min(lengths)),
        prefix + "different_classes_vs_fixed": changed,
        prefix + "fixed_path_accuracy": fixed_correct / len(selected),
        prefix + "fixed_path_loss": statistics.fmean(fixed_losses),
    }
    fields.update({f"{prefix}stops_at_{step}": lengths.count(step) for step in range(1, 5)})
    return fields


def run_one(binary, data, item, env, streams, held_out):
    params = [item["profile_id"], item["feature_mask"], item["mode"], item["seed"]]
    command = [binary, "--budget-run", *params, str(data)]
    if held_out:
        command.append("--test")
    output = subprocess.run(command, env=env, text=True, capture_output=True)
    records = parse(output.stdout)
    run = dict(item, **CONFIG, max_iterations=4, lambda_c=0,
               features=mask_names(int(item["feature_mask"])),
               phase="test" if held_out else "validation", exit_code=output.returncode,
               status="failed")
    key = {field: run[field] for field in KEYS}

    if not held_out:
        for record, stream in streams.items():
            stream.writerows(dict(key, **row) for row in records[record])

    if output.returncode or not records["result"]:
        detail = records["failure"][-1] if records["failure"] else {}
        return dict(run, **detail, stderr=output.stderr.strip())

    if len(records["epoch"]) != CONFIG["epochs"] or len(records["quality"]) != (7 if held_out else 5):
        raise ValueError(f"Incomplete successful run: {key}")
    if not held_out and any(r["split"] == "test" for r in records["quality"]):
        raise ValueError("A validation run accessed the test split.")
    run.update(records["result"][0])
    if int(records["memory"][0]["parameters"]) != int(item["parameters"]):
        raise ValueError(f"Wrong parameter count: {key}")
    run.update(records["memory"][0])
    run["status"] = "ok"
    run["fixed_recurrent_coefficients"] = int(item["profile"] == "fixed2")
    layout = next(int(line.split(",", 1)[1]) for line in output.stdout.splitlines()
                  if line.startswith("layout_bytes,"))
    run["inference_bytes"] = (layout + int(run["parameter_bytes"])
                              + int(run["inference_activation_bytes"]) + 12)
    run["train_bytes"] = layout + int(run["training_algorithm_bytes"])
    run["layout_bytes"] = layout

    for timing in records["timing"]:
        prefix = "class_" if timing["mode"] == "class" else ""
        run[prefix + "inference_us"] = timing["median_us"]

    for row in records["quality"]:
        if row["checkpoint"] == "initial":
            continue
        name = "training" if row["split"] == "train" else row["split"]
        prefix = ("best_" if row["checkpoint"] == "best" else "") + name
        run[prefix + "_accuracy"] = row["accuracy"]
        run[prefix + "_loss"] = row["loss"]

    run.update(assess_routes(run, records["route"], records["step"], "validation"))
    if held_out:
        run.update(assess_routes(run, records["route"], records["step"], "test"))
    return run


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    summary = []

    for key, records in groups.items():
        valid = [r for r in records if r["status"] == "ok"]
        sample = records[0]
        result = dict(zip(GROUP, key), parameters=int(sample["parameters"]),
                      features=sample["features"], inputs=int(sample["inputs"]),
                      n=len(records), valid=len(valid), failed=len(records) - len(valid))
        if valid:
            for field in METRICS:
                values = [float(r[field]) for r in valid if field in r]
                if values:
                    result[field] = statistics.fmean(values)
                    if len(values) > 1:
                        result[field + "_sd"] = statistics.stdev(values)
            result["seeds_with_multiple_lengths"] = sum(r["multiple_lengths"] for r in valid)
            for threshold in THRESHOLDS:
                result[f"seeds_at_{threshold}"] = sum(
                    float(r["validation_accuracy"]) * 100 + 1e-7 >= threshold for r in valid)
            result["same_weights_fixed_class_changes"] = sum(
                r["different_classes_vs_fixed"] for r in valid)
        summary.append(result)
    return sorted(summary, key=lambda r: (r["mode"], r["parameters"], r["profile"],
                                          int(r["feature_mask"])))


def select(summary):
    selections = []
    filters = {
        "all": lambda row: True,
        "four-features": lambda row: row["inputs"] == 4,
        "learned-recurrence": lambda row: row["profile"] != "fixed2",
    }
    for mode in ("fixed", "adaptive"):
        for family, allow in filters.items():
            for threshold in THRESHOLDS:
                for routed in ((False, True) if mode == "adaptive" else (False,)):
                    candidates = [r for r in summary if r["valid"] == 5 and r["mode"] == mode
                                  and allow(r) and r[f"seeds_at_{threshold}"] >= 4
                                  and r["validation_accuracy"] * 100 + 1e-7 >= threshold
                                  and (not routed or r["seeds_with_multiple_lengths"] >= 4)]
                    entry = dict(mode=mode, family=family, threshold=threshold,
                                 require_routing=int(routed), reached=int(bool(candidates)))
                    if candidates:
                        best = min(candidates, key=lambda r: (r["parameters"],
                                   -r["validation_accuracy"], r["validation_loss"],
                                   r["profile"], int(r["feature_mask"])))
                        entry.update(best)
                    selections.append(entry)
    return selections


def main(binary, data, out):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LC_ALL="C")
    plan = list(csv.DictReader(subprocess.check_output([binary, "--budget-list"],
                                                       env=env, text=True).splitlines()))
    if len(plan) != 230 or len({tuple(r[k] for k in KEYS) for r in plan}) != 230:
        raise ValueError("Expected 230 unique runs before selecting the held-out models.")

    save(out / "environment.csv", [environment(data, env)])
    runs = []
    with ExitStack() as stack:
        datasets = {"epoch": "training-trace", "route": "routing-samples",
                    "stability": "numerical-stability"}
        streams = {tag: writer(stack.enter_context(
            (out / f"{name}.csv").open("w", newline="")), KEYS + FIELDS[tag])
                   for tag, name in datasets.items()}
        for i, item in enumerate(plan, 1):
            run = run_one(binary, data, item, env, streams, False)
            runs.append(run)
            print(f"[{i:3}/{len(plan)}] {item['profile']} {item['mode']} "
                  f"mask={item['feature_mask']} seed={item['seed']} {run['status']}", flush=True)

    summary = aggregate(runs)
    minima = select(summary)
    save(out / "runs.csv", runs)
    save(out / "summary.csv", summary)
    save(out / "minimum-configurations.csv", minima)
    candidates = {group_key(row) for row in minima if row["reached"]}
    candidates.update((("dense3", "adaptive", "15"), ("dense3", "fixed", "15")))
    baseline = {(*group_key(row), row["seed"]): row for row in runs}
    tests = []
    for item in plan:
        if group_key(item) in candidates:
            run = run_one(binary, data, item, env, {}, True)
            original = baseline[*group_key(item), item["seed"]]
            if run["status"] == original["status"] == "ok":
                if any(run[field] != original[field] for field in (
                        "validation_accuracy", "validation_loss", "best_loss_epoch",
                        "mean_steps", "fixed_path_accuracy")):
                    raise ValueError("Held-out replay does not reproduce validation.")
            tests.append(run)

    save(out / "selected-test.csv", tests)
    save(out / "selected-test-summary.csv", aggregate(tests))
    failed = sum(row["status"] != "ok" for row in runs + tests)
    print(f"Validation: {len(runs)} runs; held-out replay: {len(tests)} runs; failed: {failed}.")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])))
