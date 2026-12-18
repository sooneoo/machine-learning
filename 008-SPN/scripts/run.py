#!/usr/bin/env python3
"""Run the fixed SPN experiment and archive every candidate."""
import csv
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

BINARY, DATA, MANIFEST, OUT = map(Path, sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = range(42, 47)
GOALS = (85, 90, 93)
REFS = ("ff-2-0", "ff-control-15-2-2", "learned-single-3-15", "affine-2-15")
KEY = "name seed split_seed phase".split()
SCHEMAS = {
    "clock": "epoch wall_seconds",
    "candidate": "checkpoint attempt operation source target replacement neutral valid completed parameters nodes features samples updates validation_loss validation_accuracy objective training_seconds candidate_seconds failure_epoch failure_batch failure_reason",
    "selected": "checkpoint attempt",
    "spn_epoch": "epoch samples updates training_seconds wall_seconds training_loss training_accuracy validation_loss validation_accuracy parameters nodes edges depth live_slots structural_features inference_bytes accepted objective activation_max gradient_max gradient_norm",
    "epoch": "epoch samples training_loss_online validation_loss validation_accuracy training_seconds training_loss training_accuracy",
    "search": "samples updates training_seconds wall_seconds accepted proposals invalid rejected candidate_failures activation_max gradient_max gradient_norm",
    "spn_layout": "parameters nodes edges depth live_slots parameter_uses constant_uses structural_features inference_bytes reserved_network_bytes reserved_optimizer_bytes reserved_search_bytes",
    "quality": "checkpoint split epoch loss accuracy",
    "timing": "backend output mean_us median_us samples_per_second",
    "latency": "backend source_row median_us",
    "failure": "failure_epoch failure_batch failure_reason",
    "sensitivity": "sensitivity_0 sensitivity_1 sensitivity_2 sensitivity_3",
    "memory": "parameters parameter_bytes gradient_bytes adam_moments_bytes adam_control_bytes training_trace_bytes backward_workspace_bytes inference_workspace_bytes dataset_bytes training_algorithm_bytes",
    "result": "training_seconds training_peak_mib best_loss_epoch best_accuracy_epoch best_validation_accuracy activation_max gradient_max gradient_norm",
    "graph": "nodes edges depth live_slots constants parameter_uses constant_uses topology_data_bytes schedule_bytes constant_bytes structural_features",
    "reference_layout": "layout_bytes",
    "stability": "epoch activation_max gradient_max gradient_norm activation_nan activation_inf gradient_nan gradient_inf state_nan state_inf",
    "threshold": "threshold epoch seconds",
}
FIELDS = {key: value.split() for key, value in SCHEMAS.items()}
plan = []
runs = []
streams = defaultdict(list)


def write(name, rows, fields=None):
    rows = list(rows)
    columns = fields or list(dict.fromkeys(k for r in rows for k in r))
    if not columns:
        columns = KEY
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse(text, spn):
    result = defaultdict(list)
    for tag, *values in csv.reader(text.splitlines()):
        if tag == "epoch" and spn:
            tag = "spn_epoch"
        if tag in FIELDS:
            if len(values) != len(FIELDS[tag]):
                raise ValueError(f"{tag}: {values}")
            result[tag].append(dict(zip(FIELDS[tag], values)))
    return result


def launch(name, seed, split, phase, command, spn=False, epochs=1000, **extra):
    key = dict(name=name, seed=seed, split_seed=split, phase=phase)
    plan.append(dict(key, **extra, epochs=epochs, command=" ".join(map(str, command))))
    env = dict(os.environ, SPN_REFERENCE_EPOCHS=str(epochs), LC_ALL="C")
    start = time.monotonic()
    proc = subprocess.run(list(map(str, command)), capture_output=True, text=True, env=env)
    wall = time.monotonic()-start
    raw = OUT / "raw"
    raw.mkdir(exist_ok=True)
    label = f"{name}-{seed}-{split}-{phase}"
    (raw / (label+".log")).write_text(proc.stdout)
    (raw / (label+".stderr")).write_text(proc.stderr)
    rows = parse(proc.stdout, spn)
    run = dict(key, **extra, epochs=epochs, process_seconds=wall,
               exit_code=proc.returncode, status="ok" if proc.returncode == 0 else "failed")
    for tag in ("memory", "result", "search", "graph", "spn_layout",
                "sensitivity", "reference_layout", "failure"):
        if rows[tag]:
            run.update(rows[tag][-1])
    if not spn and rows["memory"]:
        if rows["graph"]:
            run["inference_bytes"] = sum(int(run[f]) for f in (
                "parameter_bytes","inference_workspace_bytes","topology_data_bytes",
                "schedule_bytes","constant_bytes"))+12
        else:
            run["inference_bytes"] = int(run["parameter_bytes"])+12+int(
                run["inference_workspace_bytes"])+int(run.get("layout_bytes",0))
        run.update(samples=epochs*90, updates=epochs*6, wall_seconds=wall)
    if not spn and rows["clock"]:
        run["wall_seconds"] = rows["clock"][-1]["wall_seconds"]
        clock = {r["epoch"]: r["wall_seconds"] for r in rows["clock"]}
        for epoch in rows["epoch"]:
            epoch["wall_seconds"] = clock[epoch["epoch"]]
            epoch["updates"] = int(epoch["epoch"])*6
    if not spn and rows["graph"]:
        stack = MANIFEST.parent/"candidates.su"
        if stack.exists():
            name_symbol = "f"+reference_plan[name]["index"]
            for line in stack.read_text().splitlines():
                loc, size, *_ = line.split("\t")
                if loc.rsplit(":",1)[-1] == name_symbol:
                    run["direct_inference_bytes"] = (int(run["parameter_bytes"])
                        +12+int(run["constant_bytes"])+int(size))
                    break
    for q in rows["quality"]:
        if q["checkpoint"] == "initial":
            continue
        if q["split"] == "test" and phase not in ("test","split-test","locked-test","static-search-test"):
            raise ValueError("Premature holdout")
        prefix = ("best_" if q["checkpoint"] == "best" else "") + q["split"]
        run[prefix+"_loss"] = q["loss"]
        run[prefix+"_accuracy"] = q["accuracy"]
    for row in rows["timing"]:
        backend = "interpreter" if spn else row["backend"]
        run[backend+"_"+row["output"]+"_us"] = row["median_us"]
        run[backend+"_"+row["output"]+"_throughput"] = row["samples_per_second"]
    if rows["failure"]:
        run["failure_reason"] = rows["failure"][-1]["failure_reason"]
    if not proc.returncode and not rows["result"]:
        raise ValueError(f"Missing successful result {key}")
    if spn and not proc.returncode:
        # All epochs on the selected lineage, plus every charged trial.
        selected = {int(r["checkpoint"]): int(r["attempt"]) for r in rows["selected"]}
        candidates = rows["candidate"]
        control = {r["checkpoint"]: float(r["objective"]) for r in candidates
                   if r["attempt"] == "0"}
        for row in candidates:
            row["delta_j"] = (float(row["objective"])-control[row["checkpoint"]]
                              if row["completed"]=="1" else "")
            row["accepted"] = int(selected[int(row["checkpoint"])] == int(row["attempt"]))
        samples = sum(int(r["samples"]) for r in candidates)
        updates = sum(int(r["updates"]) for r in candidates)
        control_epochs = 1000 if extra.get("locked") else 1000 - 25*int(extra["fine"])
        assert int(run["samples"]) == samples+90*control_epochs, key
        assert int(run["updates"]) == updates+6*control_epochs, key
        assert int(run["proposals"]) == len([r for r in candidates if r["attempt"]!="0"]),key
        assert int(run["invalid"]) == len([r for r in candidates if r["valid"]=="0"]),key
    for threshold in rows["threshold"]:
        if int(threshold["epoch"]):
            goal = threshold["threshold"]
            run[f"target_{goal}_epoch"] = threshold["epoch"]
            run[f"target_{goal}_seconds"] = threshold["seconds"]
            if spn:
                measured = next(r for r in rows["spn_epoch"]
                                if r["epoch"] == threshold["epoch"])
                run[f"target_{goal}_samples"] = measured["samples"]
                run[f"target_{goal}_wall_seconds"] = measured["wall_seconds"]
            else:
                run[f"target_{goal}_samples"] = 90*int(threshold["epoch"])
    for tag, values in rows.items():
        streams[tag].extend(dict(key, **r) for r in values)
    runs.append(run)
    return run, rows


def spn_run(name, seed, split=51, mode="full", limit=32, fine=10,
            penalty=1, initial="bias", phase="validation", locked=None):
    directory = OUT/"graphs"/f"{name}-{seed}-{split}-{phase}"
    directory.mkdir(parents=True, exist_ok=True)
    return launch(name, seed, split, phase, [BINARY,"--spn",mode,seed,split,DATA,
                   directory,limit,fine,penalty,locked or initial], True,
                  mode=mode, limit=limit, fine=fine, penalty=penalty,
                  initial=initial, graph_directory=str(directory.relative_to(OUT)),
                  locked=str(locked) if locked else "")


def reference(name, seed, split=51, epochs=1000, phase="validation"):
    item = reference_plan[name]
    return launch(name, seed, split, phase, [BINARY,"--run",item["kind"],item["index"],
            seed,split,DATA]+(["--test"] if phase in ("test","split-test","static-search-test") else []),
            epochs=epochs, kind=item["kind"], heads=item["heads"])


def select_checkpoint(run, rows, minimum=False):
    candidates = rows["spn_epoch"]
    if run["name"] == "random" or minimum:
        eligible = [r for r in candidates if int(r["structural_features"]) == 15
                    and float(r["validation_accuracy"]) >= .9]
        if eligible and minimum:
            return min(eligible, key=lambda r: (int(r["parameters"]),int(r["nodes"]),
                       int(r["inference_bytes"]),float(r["validation_loss"]),int(r["epoch"])))
        full = [r for r in candidates if int(r["structural_features"]) == 15]
        if full:
            return min(full, key=lambda r: (-float(r["validation_accuracy"]),
                       float(r["validation_loss"]),int(r["parameters"]),int(r["epoch"])))
    return candidates[-1]


def held_graph(run, checkpoint, label):
    path = OUT/run["graph_directory"]/f"checkpoint-{int(checkpoint['epoch'])//40:02}.graph"
    command = [BINARY,"--evaluate",path,run["split_seed"],DATA]
    plan.append(dict(name=run["name"],seed=run["seed"],split_seed=run["split_seed"],
                     phase="held-graph-"+label,epochs=0,command=" ".join(map(str,command))))
    proc = subprocess.run(list(map(str,command)),capture_output=True,text=True,check=True)
    raw = OUT/"raw"/f"{run['name']}-{run['seed']}-{run['split_seed']}-{label}-held.log"
    raw.write_text(proc.stdout)
    rows = parse(proc.stdout,False)["quality"]
    return [dict(name=run["name"],seed=run["seed"],split_seed=run["split_seed"],
                 selection=label,graph=str(path.relative_to(OUT)),epoch=checkpoint["epoch"],
                 parameters=checkpoint["parameters"],structural_features=checkpoint["structural_features"],
                 **{f:r[f] for f in ("split","loss","accuracy")}) for r in rows]


def numeric(value):
    try:
        return math.isfinite(float(value))
    except (ValueError,TypeError):
        return False


def summaries(records):
    groups=defaultdict(list)
    for r in records:
        groups[r["name"],r["split_seed"],r["phase"],r["epochs"]].append(r)
    result=[]
    for (name,split,phase,epochs),group in sorted(groups.items()):
        valid=[r for r in group if r["status"]=="ok"]
        common=dict(name=name,split_seed=split,phase=phase,epochs=epochs,
                    n=len(group),valid=len(valid),failed=len(group)-len(valid))
        result.append(dict(common,metric="status"))
        metrics=set(k for r in valid for k,v in r.items() if numeric(v)) - set(KEY)
        for key in sorted(metrics):
            vals=[float(r[key]) for r in valid if numeric(r.get(key))]
            result.append(dict(common,metric=key,mean=statistics.mean(vals),
                 median=statistics.median(vals),minimum=min(vals),maximum=max(vals),
                 stdev=statistics.stdev(vals) if len(vals)>1 else "",measured=len(vals)))
    return result


def minima(records):
    groups=defaultdict(list)
    for r in records:
        if r["phase"]=="validation":
            groups[r["name"]].append(r)
    result=[]
    for name,group in sorted(groups.items()):
        valid=[r for r in group if r["status"]=="ok"]
        full=[r for r in valid if int(r.get("structural_features",15))==15]
        for goal in GOALS:
            successes=[r for r in full if float(r["validation_accuracy"])*100+1e-6>=goal]
            mean=statistics.mean(float(r["validation_accuracy"]) for r in valid) if valid else 0
            result.append(dict(name=name,threshold=goal,mean_accuracy=mean,
                  completed=len(valid),full_inputs=len(full),seeds_at_target=len(successes),
                  robust=len(full)==5 and len(successes)>=4 and mean*100+1e-6>=goal,
                  minimum_successful_parameters=min((int(r["parameters"]) for r in successes),default=""),
                  median_parameters=statistics.median(int(r["parameters"]) for r in valid) if valid else ""))
    return result


reference_plan = {r["name"]:r for r in csv.DictReader(
    subprocess.check_output([BINARY,"--list"],text=True).splitlines())}
env = dict(platform=platform.platform(),cpu=next(l.split(":",1)[1].strip()
    for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),
    compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
    compiler_flags=os.environ.get("FMA_CFLAGS","-O2 -march=native"),
    iris_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
    manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
    runner_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest())
asm=subprocess.check_output(["objdump","-d",BINARY],text=True)
env["native_fma_sites"]=len(re.findall(r"\bvfn?m(?:add|sub)",asm))
env["libm_fmaf_call_sites"]=len(re.findall(r"call.*fmaf@",asm))
write("environment.csv",[env])
series=[("growth",{}),("prune",{}),("full",{}),("unpenalized",{"penalty":0}),
        ("weak",{"penalty":.25}),("strong",{"penalty":4}),("random",{}),
        ("long",{"fine":40}),("reduced",{})]
series += [(f"cap-{n}",{"limit":n}) for n in (4,8,12,16,24)]
series += [(f"affine-{n}",{"initial":"affine","limit":n}) for n in (12,16,24,32)]
main_runs=[]
for name,opts in series:
    mode=name if name in ("growth","prune","random","reduced") else "full"
    for seed in SEEDS:
        run,rows=spn_run(name,seed,mode=mode,**opts)
        main_runs.append((run,rows))
    print(name,flush=True)
for name in REFS:
    for seed in SEEDS:
        reference(name,seed)

# Matched total work for each primary seed, with a record of the precise match.
for run,_ in main_runs:
    if run["name"]=="full" and run["status"]=="ok":
        epochs=math.ceil(int(run["samples"])/90)
        for name in REFS:
            reference(name,run["seed"],epochs=epochs, phase="matched-budget")
# Static search at the same 2000-epoch budget, sampled before observing outcomes.
static_choices=[]
def bounded(model):
    levels = [0]*44
    for a,b,c in model["nodes"]:
        levels.append(1+max(levels[a],levels[b],levels[c]))
    return len(model["nodes"]) <= 64 and max(levels) <= 16

compatible={m["name"] for m in json.loads(MANIFEST.read_text()) if bounded(m)}
names=sorted(name for name,item in reference_plan.items()
             if item["kind"]=="graph" and item["mask"]=="15"
             and item["family"]!="ablation" and int(item["parameters"])<=32
             and name in compatible)
for seed in SEEDS:
    candidates=random.Random(8220+seed).sample(names,4)
    trial=[reference(name,seed,epochs=500,phase="static-search")[0] for name in candidates]
    ready=[r for r in trial if r["status"]=="ok"]
    if ready:
        static_choices.append(max(ready,key=lambda r:(float(r["validation_accuracy"]),
                              -float(r["validation_loss"]),-int(r["parameters"]))))

# Preselect all files before evaluating the first held-out record.
primary=[(r,t) for r,t in main_runs if r["name"]=="full" and r["status"]=="ok"]
random_runs=[(r,t) for r,t in main_runs if r["name"]=="random" and r["status"]=="ok"]
pool=[(r,select_checkpoint(r,t,True)) for r,t in main_runs
      if r["status"]=="ok" and r["name"]!="reduced"]
qualified=[(r,c) for r,c in pool if int(c["structural_features"])==15
           and float(c["validation_accuracy"])>=.9]
if qualified:
    locked_run,locked_cp=min(qualified,key=lambda rc:(int(rc[1]["parameters"]),
            int(rc[1]["nodes"]),float(rc[1]["validation_loss"]),rc[0]["name"],rc[0]["seed"]))
else:
    locked_run,locked_cp=max(pool,key=lambda rc:float(rc[1]["validation_accuracy"]))
locked_path=OUT/locked_run["graph_directory"]/f"checkpoint-{int(locked_cp['epoch'])//40:02}.graph"
locked_runs=[spn_run("locked",seed,locked=locked_path,phase="locked") for seed in SEEDS]
additional=[]
for split in (52,53):
    for seed in SEEDS:
        additional.append(spn_run("full",seed,split=split))
        for name in REFS:
            reference(name,seed,split=split)
write("selection.csv",[dict(name=locked_run["name"],seed=locked_run["seed"],
      graph=str(locked_path),epoch=locked_cp["epoch"],validation_accuracy=locked_cp["validation_accuracy"])])
selected=[]
for run,rows in primary+random_runs+additional+locked_runs:
    if run["status"]!="ok":
        continue
    selected.extend(held_graph(run,rows["spn_epoch"][-1],"final"))
    selected.extend(held_graph(run,select_checkpoint(run,rows,True),"minimum_or_best"))
selected.extend(held_graph(locked_run,locked_cp,"selected_locked_source"))
for split in (51,52,53):
    for name in REFS:
        for seed in SEEDS:
            _,rows=reference(name,seed,split=split,phase="test" if split==51 else "split-test")
            for q in rows["quality"]:
                if q["checkpoint"]!="initial":
                    selected.append(dict(name=name,seed=seed,split_seed=split,
                                         selection=q["checkpoint"],**q))
for selected_static in static_choices:
    _,rows=reference(selected_static["name"],selected_static["seed"],epochs=500,
                     phase="static-search-test")
    for q in rows["quality"]:
        if q["checkpoint"]!="initial":
            selected.append(dict(name=selected_static["name"],seed=selected_static["seed"],
                split_seed=51,selection="static-search-"+q["checkpoint"],**q))
write("static-search-selected.csv",static_choices)
write("selected-test.csv",selected)
summary=summaries(runs)
write("experiment-plan.csv",plan)
write("runs.csv",runs)
write("summary.csv",summary)
write("training-trace.csv",streams["spn_epoch"]+streams["epoch"])
# Compare validation at the last measured checkpoint within the actual SPN wall time.
time_pairs=[]
for run,_ in primary:
    for name in REFS:
        candidates=[r for r in streams["epoch"] if r["name"]==name
             and r["seed"]==run["seed"] and r["split_seed"]==51
             and r["phase"]=="matched-budget"
             and float(r["wall_seconds"]) <= float(run["wall_seconds"])]
        if candidates:
            matched=max(candidates,key=lambda r:int(r["epoch"]))
            time_pairs.append(dict(name=name,seed=run["seed"],
                spn_wall_seconds=run["wall_seconds"],spn_accuracy=run["validation_accuracy"],
                reference_epoch=matched["epoch"],reference_wall_seconds=matched["wall_seconds"],
                reference_accuracy=matched["validation_accuracy"]))
write("time-matched.csv",time_pairs)
write("structure-trace.csv",streams["spn_epoch"])
write("mutation-candidates.csv",streams["candidate"])
write("search-cost.csv",streams["search"])
write("graph-statistics.csv",streams["spn_layout"]+streams["graph"])
write("numerical-stability.csv", streams["stability"]+streams["failure"]+
      [{k:r[k] for k in KEY+["epoch","activation_max","gradient_max","gradient_norm"]}
       for r in streams["spn_epoch"]]+
      [r for r in streams["candidate"] if r["failure_reason"]])
write("inference-latency.csv",streams["timing"]+streams["latency"])
write("minimum-configurations.csv",minima([r for r in runs if r["split_seed"]==51]))
write("parameter-efficiency.csv", [r for r in summary if r["metric"] in
      ("parameters","inference_bytes","validation_accuracy","validation_loss","interpreter_class_us",
       "reference_class_us","static_class_us","samples","updates","wall_seconds")])
write("ablation-results.csv",[r for r in summary if r["phase"]=="validation" and r["split_seed"]==51])
write("additional-splits.csv",[r for r in runs if r["split_seed"] in (52,53)])
# Archive category directories with stable names and preserve per-run provenance.
categories = ("initial", "checkpoints", "final")
for category in categories:
    destination = OUT/"graphs"/category
    destination.mkdir(exist_ok=True)
    for file in destination.glob("*.graph"):
        # Remove only duplicate category-prefixed copies left by older exports.
        if file.name.startswith(tuple(c+"-" for c in categories)):
            file.unlink()
for directory in (OUT/"graphs").iterdir():
    if not directory.is_dir() or directory.name in categories:
        continue
    for file in directory.glob("*.graph"):
        kind=file.name.split("-")[0]
        dest=OUT/"graphs"/("checkpoints" if kind=="checkpoint" else
            "final" if kind in ("final","best") else "initial")
        shutil.copyfile(file,dest/(directory.name+"-"+file.name))
print(f"{len(runs)} recorded runs, {len(streams['candidate'])} candidate records",flush=True)
