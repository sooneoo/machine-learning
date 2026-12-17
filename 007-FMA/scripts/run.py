#!/usr/bin/env python3
"""Run the registered experiment, lock validation selections, then test."""
import csv
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics as st
import subprocess as sp
import sys
import time

KEYS = ("name", "seed", "split_seed", "phase")
GOALS = (85, 90, 93)
SEEDS = range(42, 47)
FIELDS = {
    "epoch": ("epoch", "samples", "training_loss_online", "validation_loss",
              "validation_accuracy", "training_seconds", "training_loss", "training_accuracy"),
    "stability": ("epoch", "activation_max", "gradient_max", "gradient_norm",
                  "activation_nan", "activation_inf", "gradient_nan", "gradient_inf",
                  "state_nan", "state_inf"),
    "quality": ("checkpoint", "split", "epoch", "loss", "accuracy"),
    "timing": ("backend", "output", "mean_us", "median_us", "samples_per_second"),
    "latency": ("backend", "source_row", "median_us"),
    "threshold": ("threshold", "epoch", "seconds"),
    "memory": ("parameters", "parameter_bytes", "gradient_bytes", "adam_moments_bytes",
               "adam_control_bytes", "training_trace_bytes", "backward_workspace_bytes",
               "inference_workspace_bytes", "dataset_bytes", "training_algorithm_bytes"),
    "result": ("training_seconds", "training_peak_mib", "best_loss_epoch",
               "best_accuracy_epoch", "best_validation_accuracy", "activation_max",
               "gradient_max", "gradient_norm"),
    "graph": ("nodes", "operand_edges_with_outputs", "graph_depth", "live_slots",
              "constants", "parameter_uses", "constant_uses", "topology_data_bytes",
              "schedule_bytes", "constant_bytes", "structural_features"),
    "match": ("matched_samples", "max_logit_difference"),
    "sensitivity": tuple(f"sensitivity_{i}" for i in range(4)),
    "reference_layout": ("layout_bytes",),
    "failure": ("failure_epoch", "failure_batch", "failure_reason"),
}
CONFIG = {"epochs": 1000, "batch": 16, "learning_rate": 0.001, "precision": "FP32",
          "shuffle_seed": "0xa6c172e34b592d08", "beta1": 0.9, "beta2": 0.999,
          "epsilon": 1e-8}
MEASURES = ("training_accuracy", "training_loss", "validation_accuracy", "validation_loss",
            "test_accuracy", "test_loss", "best_validation_accuracy", "best_test_accuracy",
            "best_test_loss", "training_seconds", "inference_us", "probability_us",
            "class_samples_per_second", "probability_samples_per_second",
            "interpreter_us", "interpreter_probability_us",
            "training_peak_mib", "activation_max", "gradient_max", "gradient_norm",
            "inference_bytes", "interpreter_bytes", "training_algorithm_bytes",
            "operation_slots", "math_fma", "nodes", "tanh")
TEST_REFERENCE = "ff-2-0"


def writer(stream, fields):
    output = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
    output.writeheader()
    return output


def save(path, records, fields=None):
    columns = fields or tuple(dict.fromkeys(k for row in records for k in row))
    with path.open("w", newline="") as stream:
        writer(stream, columns).writerows(records)


def parse(text):
    rows = defaultdict(list)
    for tag, *values in csv.reader(text.splitlines()):
        if tag in FIELDS:
            if len(values) != len(FIELDS[tag]):
                raise ValueError(f"{tag}: invalid field count {len(values)}")
            rows[tag].append(dict(zip(FIELDS[tag], values)))
    return rows


def environment(binary, data, manifest):
    cc = shlex.split(os.environ.get("FMA_CC", "gcc"))
    cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
               if l.startswith("model name"))
    asm = sp.check_output(["objdump", "-d", binary], text=True)
    symbols = {}
    symbol = ""
    for line in asm.splitlines():
        if line.endswith(">:"):
            symbol = line.split("<", 1)[-1][:-2]
            symbols.setdefault(symbol, [0, 0])
        if symbol and re.search(r"\bvfn?m(?:add|sub)", line):
            symbols[symbol][0] += 1
        if symbol and "call" in line and "fmaf@" in line:
            symbols[symbol][1] += 1
    native = sum(pair[0] for pair in symbols.values())
    env = dict(platform=platform.platform(), cpu=cpu,
               compiler=sp.check_output(cc + ["--version"], text=True).splitlines()[0],
               compiler_flags=os.environ.get("FMA_CFLAGS", ""),
               iris_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
               manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               runner_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
               native_fma_in_executable=native,
               native_fma_in_interpreter=symbols.get("evaluate", [0, 0])[0],
               native_fma_in_direct_example=symbols.get("f0", [0, 0])[0],
               native_fma_in_reference19=symbols.get("ff_network_logits_2_0", [0, 0])[0],
               libm_fmaf_calls_in_interpreter=symbols.get("evaluate", [0, 0])[1])
    stack = {}
    stack_path = manifest.parent / "candidates.su"
    if stack_path.is_file():
        for line in stack_path.read_text().splitlines():
            location, size, _ = line.split("\t")
            stack[location.rsplit(":", 1)[-1]] = int(size)
    return env, symbols, stack


def parameters_used(plan, row, symbols, stack):
    nodes = int(row.get("nodes", 0))
    p = int(row["parameter_bytes"])
    in_work = int(row["inference_workspace_bytes"]) + 12
    if plan["kind"] == "graph":
        name = f"f{plan['index']}"
        extra = sum(int(row[k]) for k in ("topology_data_bytes", "schedule_bytes", "constant_bytes"))
        row.update(math_fma=nodes, math_multiply=0, math_add=0, tanh=0,
                   logical_arithmetic=2*nodes, operation_slots=nodes,
                   native_direct_fma_sites=symbols.get(name, [0, 0])[0],
                   direct_libm_fmaf_call_sites=symbols.get(name, [0, 0])[1],
                   interpreter_bytes=p + in_work + extra,
                   inference_bytes=p + 12 + int(row["constant_bytes"]))
        if name in stack:
            row["direct_stack_bytes"] = stack[name]
            row["inference_bytes"] += stack[name]
        row["training_algorithm_bytes"] = int(row["training_algorithm_bytes"]) + extra
    else:
        d = int(plan["mask"]).bit_count()
        w, k, depth = (int(plan[key]) for key in ("width", "heads", "depth"))
        macs = (d + k) * w + 2 * depth * w * w
        extra = int(row.get("layout_bytes", 0))
        row.update(math_fma=0, math_multiply=macs, math_add=macs, tanh=(depth+1)*w,
                   logical_arithmetic=2*macs, operation_slots=macs,
                   inference_bytes=p+in_work+extra, parameter_uses=int(row["parameters"]))
        row["training_algorithm_bytes"] = int(row["training_algorithm_bytes"]) + extra
    row.update(argmax_comparisons=2, softmax_exp=3, softmax_add=3,
               softmax_subtract=3, softmax_mul=3, softmax_div=1, softmax_comparisons=2)


def one(binary, data, plan, seed, split, phase, streams, symbols, stack):
    key = dict(name=plan["name"], seed=seed, split_seed=split, phase=phase)
    command = [binary, "--run", plan["kind"], plan["index"], str(seed), str(split), str(data)]
    if phase in ("test", "robustness"):
        command.append("--test")
    output = sp.run(command, text=True, capture_output=True)
    rows = parse(output.stdout)
    run = dict(plan, **CONFIG, seed=seed, split_seed=split, phase=phase,
               status="failed", exit_code=output.returncode)
    for tag, stream in streams.items():
        stream.writerows(dict(key, **r) for r in rows[tag])

    if output.returncode or not rows["result"]:
        run.update(rows["failure"][-1] if rows["failure"]
                   else {"failure_reason": "missing_result"})
        run["stderr"] = output.stderr.strip()
        return run

    if len(rows["epoch"]) != 1000 or len(rows["quality"]) != (7 if "--test" in command else 5):
        raise ValueError(f"Incomplete successful run: {key}")
    if "--test" not in command and any(r["split"] == "test" for r in rows["quality"]):
        raise ValueError(f"Test access before validation was frozen: {key}")
    if int(rows["memory"][0]["parameters"]) != int(plan["parameters"]):
        raise ValueError(f"Wrong parameter count: {key}")
    for tag in ("result", "memory", "graph", "match", "sensitivity", "reference_layout"):
        if rows[tag]:
            run.update(rows[tag][0])
    run["status"] = "ok"

    for r in rows["quality"]:
        if r["checkpoint"] == "initial":
            continue
        split_name = "training" if r["split"] == "train" else r["split"]
        prefix = ("best_" if r["checkpoint"] == "best" else "") + split_name
        for field in ("accuracy", "loss"):
            destination = prefix + "_" + field
            if destination == "best_validation_accuracy":
                destination = "best_loss_validation_accuracy"
            run[destination] = r[field]

    for r in rows["timing"]:
        prefix = "interpreter_" if r["backend"] == "interpreter" else ""
        name = "inference" if r["output"] == "class" else "probability"
        run[prefix + name + "_us"] = r["median_us"]
        speed = "class" if r["output"] == "class" else "probability"
        run[prefix + speed + "_samples_per_second"] = r["samples_per_second"]
        if prefix and name == "inference":
            run["interpreter_us"] = r["median_us"]

    for r in rows["threshold"]:
        prefix = f"target_{r['threshold']}"
        epoch = int(r["epoch"])
        run[prefix + "_reached"] = int(epoch > 0)
        if epoch:
            run.update({prefix + "_epoch": epoch, prefix + "_samples": epoch*90,
                        prefix + "_seconds": r["seconds"]})
    parameters_used(plan, run, symbols, stack)
    return run


def aggregate(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run["name"], run["split_seed"], run["phase"]].append(run)
    result = []
    for group in groups.values():
        reference = group[0]
        item = {k: reference[k] for k in ("kind", "index", "name", "family", "mask",
                "heads", "width", "depth", "base", "parameters", "split_seed", "phase")}
        valid = [r for r in group if r["status"] == "ok"]
        item.update(n=len(group), valid=len(valid), failed=len(group)-len(valid),
                    parameters=int(item["parameters"]), mask=int(item["mask"]))
        for field in MEASURES + tuple(f"target_{t}_seconds" for t in (80, 85, 90, 92, 93)):
            values = [float(r[field]) for r in valid if field in r]
            if values:
                item[field] = st.fmean(values)
                if len(values) > 1:
                    item[field + "_sd"] = st.stdev(values)
        for t in GOALS:
            item[f"seeds_at_{t}"] = sum(float(r["validation_accuracy"]) * 100 + 1e-7 >= t
                                        for r in valid)
        if reference["kind"] == "graph":
            item["seeds_with_full_sensitivity"] = sum(
                all(float(r[f"sensitivity_{i}"]) > 1e-6 for i in range(4)
                    if item["mask"] & (1 << i)) for r in valid)
        result.append(item)
    return result


def success(r, target):
    return (r["valid"] == 5 and r[f"seeds_at_{target}"] >= 4
            and r["validation_accuracy"] * 100 + 1e-7 >= target)


def rank(r):
    return r["parameters"], -r["validation_accuracy"], r["validation_loss"], r["name"]


def selection(summary):
    minima, pareto, selected = [], [], {TEST_REFERENCE}
    robust = {TEST_REFERENCE}
    ablate = set()

    for label, full in (("all-four", True), ("reduced", False)):
        candidates = [r for r in summary if (r["mask"] == 15) == full]
        for family in ("ffn", "affine", "fixed", "learned", "fma-overall"):
            members = [r for r in candidates if r["family"] == family
                       or (family == "fma-overall" and r["kind"] == "graph")]
            for target in GOALS:
                options = [r for r in members if success(r, target)]
                record = dict(series=label, category=family, threshold=target, reached=int(bool(options)))
                if options:
                    winner = min(options, key=rank)
                    record.update(winner)
                    selected.add(winner["name"])
                    if family == "fma-overall" and target == 90:
                        robust.add(winner["name"])
                        if not full:
                            peers = [r for r in candidates if r["family"]=="ffn"
                                     and r["mask"]==winner["mask"] and r["valid"]==5]
                            if peers:
                                qualified = [r for r in peers if success(r, 90)]
                                peer = min(qualified, key=rank) if qualified else min(
                                    peers, key=lambda r: (-r["validation_accuracy"],
                                                          r["validation_loss"], rank(r)))
                                robust.add(peer["name"])
                minima.append(record)
            if family in ("fixed", "learned"):
                good = [r for r in members if r["valid"] == 5]
                if good:
                    ablate.add(min(good, key=lambda r: (-r["validation_accuracy"],
                                r["validation_loss"], r["parameters"], r["name"]))["name"])
                    affordable = [r for r in good if success(r, 90)]
                    if affordable:
                        ablate.add(min(affordable, key=rank)["name"])

        def costs(r):
            return (-r["validation_accuracy"], r["parameters"], r["operation_slots"],
                    r["tanh"], r["inference_bytes"], r["inference_us"])
        good = [r for r in candidates if r["valid"] == 5]
        front = []
        for r in good:
            value = costs(r)
            if not any(all(a <= b for a,b in zip(costs(s),value))
                       and any(a < b for a,b in zip(costs(s),value)) for s in good):
                front.append(r)
                pareto.append(dict(series=label, **r))
        if front:
            for field in ("parameters", "inference_us"):
                selected.add(min(front, key=lambda r: (r[field], rank(r)))["name"])
            selected.add(min(front, key=lambda r: (-r["validation_accuracy"], rank(r)))["name"])
    return minima, pareto, selected, robust, ablate


def execute(binary, data, plan, phase, splits, streams, symbols, stack):
    runs = []
    candidates = [(row, seed) for seed in SEEDS
                  for row in (plan if seed % 2 == 0 else reversed(plan))]
    for split in splits:
        for i, (row, seed) in enumerate(candidates, 1):
            run = one(binary, data, row, seed, split, phase, streams, symbols, stack)
            runs.append(run)
            print(f"[{phase} {split} {i}/{len(candidates)}] {row['name']} {seed} {run['status']}\n",
                  flush=True)
    return runs


def main(binary, data, manifest, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["LC_ALL"] = "C"
    catalog = list(csv.DictReader(sp.check_output([binary, "--list"], text=True).splitlines()))
    core = [r for r in catalog if r["family"] != "ablation"]
    if len(core) != 457 or len({r["name"] for r in catalog}) != len(catalog):
        raise ValueError("Unexpected search plan")
    env, symbols, stack = environment(binary, data, manifest)
    shutil.copyfile(manifest, out / "graph-configurations.json")
    save(out / "candidate-plan.csv", catalog)
    save(out / "environment.csv", [env])
    with ExitStack() as context:
        names = {"epoch": "training-trace", "latency": "inference-latency",
                 "stability": "numerical-stability"}
        streams = {tag: writer(context.enter_context((out / f"{name}.csv").open("w")),
                   KEYS + FIELDS[tag]) for tag,name in names.items()}
        runs = execute(binary, data, core, "validation", (51,), streams, symbols, stack)
        cost_core = time.monotonic() - start
        summary = aggregate(runs)
        minima, pareto, selected, robust, bases = selection(summary)
        ablated = [r for r in catalog if r["base"] in bases]
        if len(ablated) != len(bases):
            raise ValueError("A selected nonlinear graph has no ablation")
        selected |= bases | {r["name"] for r in ablated}
        original = {r["name"]: r for r in core}
        selected |= {f"affine-2-{original[name]['mask']}" for name in bases}
        save(out / "minimum-configurations.csv", minima)
        save(out / "pareto.csv", pareto)
        save(out / "selection-lock.csv", [r for r in catalog if r["name"] in selected])
        controls = execute(binary, data, ablated, "ablation-validation", (51,),
                           streams, symbols, stack)
        test = execute(binary, data, [r for r in catalog if r["name"] in selected],
                       "test", (51,), {}, symbols, stack)
        checks = execute(binary, data, [r for r in core if r["name"] in robust],
                         "robustness", (52, 53), {}, symbols, stack)

    matched = {(r["name"], r["seed"]): r for r in runs+controls}
    for r in test:
        a = matched[r["name"], r["seed"]]
        if r["status"] == a["status"] == "ok":
            for metric in ("training_loss", "validation_loss", "validation_accuracy",
                           "best_loss_epoch"):
                if r[metric] != a[metric]:
                    raise ValueError(f"Replay mismatch for {r['name']} seed {r['seed']}: {metric}")
    all_runs = runs+controls+test+checks
    save(out / "runs.csv", all_runs)
    save(out / "summary.csv", summary)
    save(out / "selected-test.csv", test)
    save(out / "selected-test-summary.csv", aggregate(test))
    save(out / "additional-splits.csv", aggregate(checks))
    save(out / "ablation-results.csv", [r for r in aggregate(test)
         if r["name"] in bases or r["base"] or r["name"] in selected
         and r["family"] == "affine"] )
    details = tuple(k for k in FIELDS["graph"]+FIELDS["match"]+FIELDS["sensitivity"])
    save(out / "graph-statistics.csv", [r for r in runs+controls if r["kind"]=="graph"],
         KEYS + ("mask", "heads", "parameters", "status") + details +
         ("direct_stack_bytes", "native_direct_fma_sites", "direct_libm_fmaf_call_sites",
          "operation_slots", "inference_bytes", "interpreter_bytes"))
    pareto_names = {point["name"] for point in pareto}
    save(out / "parameter-efficiency.csv", [{**r,
        "params_delta_ff19": r["parameters"]-19,
        "on_pareto": int(r["name"] in pareto_names)}
         for r in summary])
    failures = sum(r["status"] != "ok" for r in all_runs)
    save(out / "search-cost.csv", [dict(validation_candidates=len(core),
         validation_runs=len(runs), ablation_runs=len(controls), test_runs=len(test),
         additional_split_runs=len(checks), failures=failures, validation_wall_seconds=cost_core,
         total_wall_seconds=time.monotonic()-start,
         validation_training_seconds=sum(float(r.get("training_seconds",0)) for r in runs))])
    print(f"{len(all_runs)} executions; {failures} failures; outputs in {out}")
    return int(any(r["status"] != "ok" and not r.get("failure_reason","").startswith("nonfinite")
                   for r in all_runs))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
