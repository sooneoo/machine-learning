#!/usr/bin/env python3
"""Measure R1 without modifying the baseline archive or its result directory."""
import csv
from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BINARY, DATA, MANIFEST, OUT = map(Path, sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
BASE = ROOT / ".cache/linux_x86_64/results"
ARCHIVE = ROOT / "008-SPN-vysledky.zip"
KEYS = ("name", "seed", "split_seed", "phase")
SEEDS = range(42, 47)
REFS = ("ff-2-0", "ff-control-15-2-2", "learned-single-3-15", "affine-2-15")
GOALS = (85, 90, 93)
FIELDS = {k: v.split() for k, v in {
    "r1_candidate": "checkpoint attempt structural_phase operation source target replacement neutral valid completed eligible accepted reason parameters nodes inference_bytes structural_features depth correct validation_loss structural_cost samples updates training_seconds candidate_seconds activation_max gradient_max gradient_norm failure_epoch failure_batch failure_reason",
    "r1_epoch": "checkpoint epoch structural_phase samples updates training_seconds wall_seconds training_loss training_accuracy validation_loss validation_accuracy parameters nodes edges structural_features inference_bytes depth structural_cost activation_max gradient_max gradient_norm sensitivity_0 sensitivity_1 sensitivity_2 sensitivity_3",
    "r1_work": "checkpoint structural_phase samples updates training_seconds completed failure_reason activation_max gradient_max gradient_norm",
    "r1_interval": "checkpoint structural_phase epoch samples updates interval_seconds status",
    "r1_transition": "checkpoint from_phase to_phase reason interval_seconds",
    "r1_rollback": "checkpoint restored_epoch reason",
    "r1_anchor": "checkpoint epoch parameters nodes inference_bytes correct validation_loss",
    "r1_selected": "checkpoint attempt",
    "r1_result": "epoch samples updates training_seconds wall_seconds accepted proposals invalid rejected candidate_failures numeric_valid compressed anchored stop training_peak_mib activation_max gradient_max gradient_norm reserved_network_bytes reserved_optimizer_bytes reserved_search_bytes",
    "r1_final": "parameters nodes edges structural_features inference_bytes depth correct validation_loss sensitivity_0 sensitivity_1 sensitivity_2 sensitivity_3",
    "candidate": "checkpoint attempt operation source target replacement neutral valid completed parameters nodes structural_features samples updates validation_loss validation_accuracy objective training_seconds candidate_seconds failure_epoch failure_batch failure_reason",
    "selected": "checkpoint attempt",
    "spn_epoch": "epoch samples updates training_seconds wall_seconds training_loss training_accuracy validation_loss validation_accuracy parameters nodes edges depth live_slots structural_features inference_bytes accepted objective activation_max gradient_max gradient_norm",
    "epoch": "epoch samples training_loss_online validation_loss validation_accuracy training_seconds training_loss training_accuracy",
    "clock": "epoch wall_seconds",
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
}.items()}
CONFIGS = {
    "growth-free": ("growth", .02, 1, 0),
    "no-stabilize": ("no-stabilize", .02, 1, 0),
    "fixed": ("fixed", .02, 1, 0),
    "adaptive": ("adaptive", .02, 1, 0),
    "gradual": ("fixed", .02, 1, 1),
    "tolerance-0": ("fixed", 0, 1, 0),
    "tolerance-005": ("fixed", .05, 1, 0),
    "reduced": ("fixed", .02, 0, 0),
}
runs, plan = [], []
streams = defaultdict(list)
raw = OUT / "raw"
raw.mkdir(exist_ok=True)
reference_plan = {r["name"]: r for r in csv.DictReader(
    subprocess.check_output([BINARY, "--list"], text=True).splitlines())}


def write(name, rows, fields=None):
    rows = list(rows)
    columns = fields or list(dict.fromkeys(k for r in rows for k in r)) or KEYS
    with (OUT/name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse(text, kind):
    result = defaultdict(list)
    for tag, *values in csv.reader(text.splitlines()):
        if tag == "epoch" and kind == "spn":
            tag = "spn_epoch"
        if tag in FIELDS:
            if len(values) != len(FIELDS[tag]):
                raise ValueError(f"{tag}: {values}")
            result[tag].append(dict(zip(FIELDS[tag], values)))
    return result


def launch(name, seed, split, phase, command, kind, epochs=1000, **extra):
    key = dict(name=name, seed=seed, split_seed=split, phase=phase)
    plan.append(dict(key, **extra, kind=kind, epochs=epochs, command=" ".join(map(str, command))))
    start = time.monotonic()
    proc = subprocess.run(list(map(str, command)), text=True, capture_output=True,
                          env=dict(os.environ, SPN_REFERENCE_EPOCHS=str(epochs), LC_ALL="C"))
    process = time.monotonic() - start
    label = f"{name}-{seed}-{split}-{phase}"
    (raw/(label+".log")).write_text(proc.stdout)
    (raw/(label+".stderr")).write_text(proc.stderr)
    rows = parse(proc.stdout, kind)
    r = dict(key, **extra, kind=kind, epochs=epochs, process_seconds=process,
             status="ok" if proc.returncode == 0 else "failed", exit_code=proc.returncode)
    tags = ("memory", "result", "search", "graph", "spn_layout", "sensitivity",
            "reference_layout", "failure", "r1_result", "r1_final")
    for tag in tags:
        if rows[tag]:
            r.update(rows[tag][-1])
    if proc.returncode:
        r["failure_reason"] = r.get("failure_reason") or proc.stderr.strip()
    if kind == "reference" and rows["memory"]:
        r.update(samples=epochs*90, updates=epochs*6)
        clock = {q["epoch"]: q["wall_seconds"] for q in rows["clock"]}
        for q in rows["epoch"]:
            q["wall_seconds"] = clock[q["epoch"]]
            q["updates"] = int(q["epoch"])*6
        if clock:
            r["wall_seconds"] = rows["clock"][-1]["wall_seconds"]
        if rows["graph"]:
            r["inference_bytes"] = 12 + sum(int(r[f]) for f in (
                "parameter_bytes","inference_workspace_bytes","topology_data_bytes",
                "schedule_bytes","constant_bytes"))
        else:
            r["inference_bytes"] = (12+int(r["parameter_bytes"])
                +int(r["inference_workspace_bytes"])+int(r.get("layout_bytes",0)))
            r["structural_features"] = 15
    for q in rows["quality"]:
        if q["split"] == "test" and phase != "test":
            raise ValueError("Held-out evaluation before selection")
        if q["checkpoint"] == "initial":
            continue
        prefix = ("best_" if q["checkpoint"]=="best" else "")+q["split"]
        r[prefix+"_loss"] = q["loss"]
        r[prefix+"_accuracy"] = q["accuracy"]
    for row in rows["timing"]:
        backend = "interpreter" if kind != "reference" else row["backend"]
        r[backend+"_"+row["output"]+"_us"] = row["median_us"]
        r[backend+"_"+row["output"]+"_throughput"] = row["samples_per_second"]
    if kind == "r1" and r["status"] == "ok":
        assert int(r["samples"]) <= 180000 and int(r["updates"]) <= 12000
        assert int(r["epoch"]) <= 1000
        assert int(r["proposals"]) == sum(q["attempt"]!="0" for q in rows["r1_candidate"])
        assert int(r["invalid"]) == sum(q["valid"]=="0" for q in rows["r1_candidate"])
        entries=rows["r1_candidate"]+rows["r1_work"]
        assert sum(int(q["samples"]) for q in entries)==int(r["samples"]),key
        assert sum(int(q["updates"]) for q in entries)==int(r["updates"]),key
        assert sum(int(q["samples"]) for q in rows["r1_interval"])==int(r["samples"]),key
        assert sum(int(q["updates"]) for q in rows["r1_interval"])==int(r["updates"]),key
        r["compression_entered"]=int(bool(rows["r1_anchor"]))
        r["compression_mutations"]=sum(q["accepted"]=="1" and q["attempt"]!="0"
            and q["structural_phase"]=="compress" for q in rows["r1_candidate"])
        r["growth_mutations"]=sum(q["accepted"]=="1" and q["attempt"]!="0"
            and q["structural_phase"]=="growth" for q in rows["r1_candidate"])
        for anchor in rows["r1_anchor"]:
            r.update({f"anchor_{k}":v for k,v in anchor.items()})
    for tag, values in rows.items():
        streams[tag].extend(dict(key, **q) for q in values)
    runs.append(r)
    return r, rows


def directory(name, seed, split, phase):
    path = OUT/"graphs"/f"{name}-{seed}-{split}-{phase}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def r1(name, seed, split=51, base=None, limit=32):
    config = CONFIGS[base or name]
    mode, tolerance, full, gradual = config
    path = directory(name, seed, split, "validation")
    command = [BINARY,"--r1",mode,seed,split,DATA,path,limit,tolerance,full,gradual]
    return launch(name,seed,split,"validation",command,"r1",mode=mode,
                  tolerance=tolerance,require_full=full,gradual=gradual,limit=limit,
                  graph_directory=str(path.relative_to(OUT)),base_variant=base or name)


def baseline(name, seed, split=51, locked=None, phase="validation"):
    path = directory(name,seed,split,phase)
    mode = "growth" if name=="baseline-growth" else "full"
    return launch(name,seed,split,phase,[BINARY,"--spn",mode,seed,split,DATA,path,
            32,10,1,locked or "bias"],"spn",graph_directory=str(path.relative_to(OUT)),
            locked=str(locked) if locked else "")


def reference(name, seed, split=51, phase="validation", epochs=1000):
    item=reference_plan[name]
    return launch(name,seed,split,phase,[BINARY,"--run",item["kind"],item["index"],
            seed,split,DATA]+(["--test"] if phase=="test" else []),"reference",
            epochs=epochs)


def eligible(r, goal=90, full=True):
    return r["status"]=="ok" and r.get("numeric_valid","1")=="1" and (
        not full or int(r.get("structural_features",0))==15) and (
        float(r.get("validation_accuracy",0))*100+1e-6>=goal)


def robust(group, goal=90, full=True):
    return len(group)==5 and all(r["status"]=="ok" and r.get("numeric_valid","1")=="1"
           and (not full or int(r.get("structural_features",0))==15) for r in group
           ) and sum(eligible(r,goal,full) for r in group)>=4 and (
           statistics.mean(float(r["validation_accuracy"]) for r in group)*100+1e-6>=goal)


def select(groups):
    def rank(name):
        group=groups[name]
        return (-int(robust(group)), -sum(eligible(r) for r in group),
                -statistics.mean(float(r.get("validation_accuracy",0)) for r in group),
                statistics.median(int(r.get("parameters",32)) for r in group),name)
    return min(groups,key=rank)


def graph_path(r, row):
    folder=OUT/r["graph_directory"]
    if r["kind"]=="r1":
        return folder/f"{row['structural_phase']}-{int(row['checkpoint']):02}.graph"
    return folder/f"checkpoint-{int(row['epoch'])//40:02}.graph"


def feasible_checkpoint(r,row,goal=90):
    return float(row["validation_accuracy"])*100+1e-6>=goal and (
        int(row["structural_features"])==15) and r.get("numeric_valid","1")=="1"


def choose_min(r,rows):
    values=rows["r1_epoch"] if r["kind"]=="r1" else rows["spn_epoch"]
    good=[q for q in values if feasible_checkpoint(r,q)]
    return min(good,key=lambda q:(int(q["parameters"]),int(q["nodes"]),
          int(q["inference_bytes"]),float(q["validation_loss"]),int(q["epoch"]))) if good else None


def hold_graph(r,path,selection,epoch):
    command=[BINARY,"--evaluate",path,r["split_seed"],DATA]
    plan.append(dict(name=r["name"],seed=r["seed"],split_seed=r["split_seed"],
                     phase="held-"+selection,kind="evaluate",epochs=0,
                     command=" ".join(map(str,command))))
    text=subprocess.check_output(list(map(str,command)),text=True)
    (raw/f"{r['name']}-{r['seed']}-{r['split_seed']}-{selection}-held.log").write_text(text)
    return [dict(name=r["name"],seed=r["seed"],split_seed=r["split_seed"],
                 selection=selection,graph=str(path),epoch=epoch,
                 **{k:q[k] for k in ("split","loss","accuracy")})
            for q in parse(text,"reference")["quality"]]


def numeric(v):
    try:
        return math.isfinite(float(v))
    except (ValueError,TypeError):
        return False


def summaries():
    groups=defaultdict(list)
    for r in runs:
        groups[r["name"],r["split_seed"],r["phase"],r["epochs"]].append(r)
    rows=[]
    for (name,split,phase,epochs),group in sorted(groups.items()):
        valid=[r for r in group if r["status"]=="ok"]
        common=dict(name=name,split_seed=split,phase=phase,epochs=epochs,
                    n=len(group),valid=len(valid),failed=len(group)-len(valid))
        rows.append(dict(common,metric="status"))
        metrics=set(k for r in valid for k,v in r.items() if numeric(v))-set(KEYS)
        for metric in sorted(metrics):
            vals=[float(r[metric]) for r in valid if numeric(r.get(metric))]
            rows.append(dict(common,metric=metric,mean=statistics.mean(vals),
                 median=statistics.median(vals),minimum=min(vals),maximum=max(vals),
                 stdev=statistics.stdev(vals) if len(vals)>1 else "",measured=len(vals)))
    return rows


def minima():
    groups=defaultdict(list)
    for r in runs:
        if r["phase"]=="validation":
            groups[r["name"],r["split_seed"]].append(r)
    rows=[]
    for (name,split),group in sorted(groups.items()):
        full=name!="reduced"
        complete=[r for r in group if r["status"]=="ok"]
        for goal in GOALS:
            hits=[r for r in group if eligible(r,goal,full)]
            params=[int(r["parameters"]) for r in complete]
            rows.append(dict(name=name,split_seed=split,threshold=goal,completed=len(complete),
                mean_accuracy=statistics.mean(float(r["validation_accuracy"]) for r in complete),
                full_inputs=sum(int(r.get("structural_features",0))==15 for r in complete),
                seeds_at_target=len(hits),robust=robust(group,goal,full),
                minimum_successful_parameters=min((int(r["parameters"]) for r in hits),default=""),
                median_parameters=statistics.median(params),maximum_parameters=max(params),
                parameter_stdev=statistics.stdev(params) if len(params)>1 else "",
                empirical_full=sum(all(float(r.get(f"sensitivity_{i}",0))>0
                    for i in range(4)) for r in complete if r.get("sensitivity_0") is not None)
                    if any(r.get("sensitivity_0") is not None for r in complete) else "",
                compression_entered=sum(r.get("compression_entered")==1 for r in complete),
                compression_completed=sum(r.get("compressed")=="1" for r in complete)))
    return rows


def pareto(r,rows):
    anchors=rows["r1_anchor"]
    if not anchors:
        return []
    anchor=anchors[-1]
    tol=float(r["tolerance"])
    points=[]
    for q in rows["r1_epoch"]:
        if q["structural_phase"]!="compress":
            continue
        correct=round(float(q["validation_accuracy"])*30)
        if (correct>=27 and correct+1>=int(anchor["correct"])
                and float(q["validation_loss"])<=float(anchor["validation_loss"])+tol+1e-8
                and (r["require_full"]==0 or int(q["structural_features"])==15)):
            points.append(dict(q,correct=correct,graph=str(graph_path(r,q).relative_to(OUT))))
    folder=OUT/r["graph_directory"]
    path=folder/f"anchor-{int(anchor['checkpoint']):02}.graph"
    points.append(dict(anchor,graph=str(path.relative_to(OUT)),structural_phase="anchor",
                       validation_accuracy=int(anchor["correct"])/30))
    def vector(q):
        return (int(q["parameters"]),int(q["nodes"]),int(q["inference_bytes"]),
                float(q["validation_loss"]),-int(q["correct"]))
    return [dict({k:r[k] for k in KEYS},**q) for q in points if not any(
        all(a<=b for a,b in zip(vector(other),vector(q))) and vector(other)!=vector(q)
        for other in points)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


before={str(p):sha(p) for p in (BASE/"runs.csv",ARCHIVE) if p.is_file()}
env=dict(platform=platform.platform(),cpu=next(l.split(":",1)[1].strip()
    for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),
    compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
    compiler_flags=os.environ.get("FMA_CFLAGS","-O2 -march=native"),
    iris_sha256=sha(DATA),manifest_sha256=sha(MANIFEST),runner_sha256=sha(BINARY),
    baseline_commit="e25be42",warmups=1,series=7,passes=24,inputs=128)
asm=subprocess.check_output(["objdump","-d",BINARY],text=True)
env["native_fma_sites"]=len(re.findall(r"\bvfn?m(?:add|sub)",asm))
env["libm_fmaf_call_sites"]=len(re.findall(r"call.*fmaf@",asm))
write("environment.csv",[env])
main={}
for name in CONFIGS:
    main[name]=[r1(name,seed) for seed in SEEDS]
    print(name,flush=True)
groups={name:[r for r,_ in values] for name,values in main.items() if name!="reduced"}
winner=select(groups)
for limit in (4,8,12,16,24):
    name=f"cap-{limit}"
    main[name]=[r1(name,seed,base=winner,limit=limit) for seed in SEEDS]
    print(name,flush=True)

# Select the best full-input graph only from validation on split 51.
choices=[]
for name,values in main.items():
    if name=="reduced":
        continue
    for r,rows in values:
        q=choose_min(r,rows)
        if q is not None:
            choices.append((r,q))
if choices:
    source,chosen=min(choices,key=lambda rc:(int(rc[1]["parameters"]),int(rc[1]["nodes"]),
                            int(rc[1]["inference_bytes"]),float(rc[1]["validation_loss"]),
                            rc[0]["name"],rc[0]["seed"]))
    selected_graph=graph_path(source,chosen)
else:
    source,chosen=max(((r,rows["r1_epoch"][-1]) for values in main.values()
        for r,rows in values if rows["r1_epoch"]),key=lambda rc:float(rc[1]["validation_accuracy"]))
    selected_graph=graph_path(source,chosen)
baseline_graph=BASE/"graphs/cap-4-44-51-validation/checkpoint-25.graph"
if not baseline_graph.exists() and ARCHIVE.exists():
    baseline_graph=OUT/"known-baseline.graph"
    with zipfile.ZipFile(ARCHIVE) as z:
        baseline_graph.write_bytes(z.read("results/graphs/cap-4-44-51-validation/checkpoint-25.graph"))
write("selection.csv",[dict(variant=winner,robust=robust(groups[winner]),
     graph_name=source["name"],graph_seed=source["seed"],graph=str(selected_graph),
     graph_epoch=chosen["epoch"],graph_validation_accuracy=chosen["validation_accuracy"],
     graph_parameters=chosen["parameters"],
     **{f"sensitivity_{i}":chosen.get(f"sensitivity_{i}","") for i in range(4)})])

# No use of split 52/53 or test data influenced the selection above.
comparison=[]
for split in (51,52,53):
    for seed in SEEDS:
        for name in ("baseline-full","baseline-growth"):
            comparison.append(baseline(name,seed,split))
        for name in REFS:
            reference(name,seed,split)
        if baseline_graph.exists():
            comparison.append(baseline("locked-baseline",seed,split,locked=baseline_graph))
        comparison.append(baseline("locked-r1",seed,split,locked=selected_graph))
        if split!=51:
            comparison.append(r1(winner,seed,split))
for r,_ in main[winner]:
    if r["status"]=="ok":
        epochs=math.ceil(int(r["samples"])/90)
        for name in REFS:
            reference(name,r["seed"],phase="matched-budget",epochs=epochs)

# Precompute every selected checkpoint before any held-out evaluation.
selections=[]
for values in list(main.values())+[comparison]:
    for r,rows in values:
        if r["status"]!="ok":
            continue
        path=OUT/r["graph_directory"]
        final=path/("final-00.graph" if r["kind"]=="r1" else "final-25.graph")
        selections.append((r,final,"final",r.get("epoch",1000)))
        q=choose_min(r,rows)
        if q is not None:
            selections.append((r,graph_path(r,q),"minimum",q["epoch"]))
held=[]
for r,path,label,epoch in selections:
    held.extend(hold_graph(r,path,label,epoch))
for split in (51,52,53):
    for seed in SEEDS:
        for name in REFS:
            _,rows=reference(name,seed,split,phase="test")
            held.extend(dict(name=name,seed=seed,split_seed=split,selection=q["checkpoint"],**q)
                        for q in rows["quality"] if q["checkpoint"]!="initial")

summary=summaries()
write("runs.csv",runs)
write("summary.csv",summary)
write("experiment-plan.csv",plan)
write("training-trace.csv",streams["r1_epoch"]+streams["spn_epoch"]+streams["epoch"])
write("structure-trace.csv",streams["r1_epoch"]+streams["spn_epoch"])
write("phase-trace.csv",streams["r1_transition"]+streams["r1_rollback"]+
      streams["r1_anchor"]+streams["r1_interval"])
write("base-training-work.csv",streams["r1_work"])
phase_groups=defaultdict(list)
for q in streams["r1_interval"]:
    phase_groups[tuple(q[k] for k in KEYS)+ (q["structural_phase"],)].append(q)
write("phase-summary.csv",[dict(zip(KEYS+("structural_phase",),key),
    intervals=len(values),samples=sum(int(q["samples"]) for q in values),
    updates=sum(int(q["updates"]) for q in values),
    seconds=sum(float(q["interval_seconds"]) for q in values),
    rollbacks=sum(q["status"]=="rollback" for q in values))
    for key,values in phase_groups.items()])
write("mutation-candidates.csv",streams["r1_candidate"]+streams["candidate"])
write("search-cost.csv",streams["r1_result"]+streams["search"])
compression=[]
for values in list(main.values())+[comparison]:
    for r,rows in values:
        if r["kind"]!="r1":
            continue
        row=dict({k:r[k] for k in KEYS},**{k:v for k,v in r.items()
            if k.startswith("anchor_") or k in ("parameters","nodes","edges","depth",
            "inference_bytes","validation_accuracy","validation_loss","correct",
            "anchored","compressed","stop","epoch")})
        for phase in ("growth","stabilize","compress"):
            points=[q for q in rows["r1_epoch"] if q["structural_phase"]==phase]
            if points:
                row.update({phase+"_end_"+k:points[-1][k] for k in
                    ("epoch","parameters","nodes","edges","inference_bytes",
                     "validation_accuracy","validation_loss")})
        if "anchor_parameters" in r:
            for field in ("parameters","nodes","inference_bytes","validation_loss"):
                row["delta_"+field]=float(r[field])-float(r["anchor_"+field])
            row["delta_edges"]=int(r["edges"])-(3*int(r["anchor_nodes"])+3)
        compression.append(row)
write("compression-results.csv",compression)
write("pareto.csv",[p for values in list(main.values())+[comparison]
    for r,rows in values if r["kind"]=="r1" for p in pareto(r,rows)])
write("minimum-configurations.csv",minima())
write("numerical-stability.csv",streams["stability"]+streams["failure"]+
      [{k:q[k] for k in KEYS+("checkpoint","epoch","structural_phase","activation_max",
                             "gradient_max","gradient_norm","depth")} for q in streams["r1_epoch"]]
      +[{k:q[k] for k in KEYS+("checkpoint","attempt","structural_phase","activation_max",
                             "gradient_max","gradient_norm","depth","failure_reason")} for q in streams["r1_candidate"]])
write("inference-latency.csv",streams["timing"]+streams["latency"])
write("ablation-results.csv",[r for r in summary if r["phase"]=="validation" and r["split_seed"]==51])
write("selected-test.csv",held)
write("additional-splits.csv",[r for r in runs if r["split_seed"]!=51])
# Cost-matched comparisons at the last measured checkpoint and actual wall time.
cost_match=[]
for r,rows in main[winner]:
    for name in ("baseline-full","baseline-growth",*REFS):
        baseline_rows=streams["spn_epoch"] if name.startswith("baseline") else streams["epoch"]
        phase="validation" if name.startswith("baseline") else "matched-budget"
        candidates=[q for q in baseline_rows if q["name"]==name and q["seed"]==r["seed"]
                    and q["split_seed"]==51 and q["phase"]==phase]
        for metric,limit in (("updates",int(r["updates"])),("wall_seconds",float(r["wall_seconds"]))):
            prior=[q for q in candidates if float(q[metric])<=limit]
            if prior:
                match=max(prior,key=lambda q:float(q[metric]))
                cost_match.append(dict(name=name,seed=r["seed"],criterion=metric,
                    r1_value=limit,r1_accuracy=r["validation_accuracy"],
                    matched_value=match[metric],matched_accuracy=match["validation_accuracy"]))
write("cost-matched.csv",cost_match)
# Directly compare phase ablations at the last exact common work checkpoint.
matched_phases=[]
for seed in SEEDS:
    fixed={int(q["updates"]):q for q in streams["r1_epoch"]
        if q["name"]=="fixed" and q["seed"]==seed and q["split_seed"]==51}
    for other in ("growth-free","no-stabilize","adaptive","gradual"):
        alternative={int(q["updates"]):q for q in streams["r1_epoch"]
            if q["name"]==other and q["seed"]==seed and q["split_seed"]==51}
        common=set(fixed)&set(alternative)
        if common:
            u=max(common)
            matched_phases.append(dict(seed=seed,comparison=other,updates=u,
                fixed_accuracy=fixed[u]["validation_accuracy"],
                other_accuracy=alternative[u]["validation_accuracy"],
                fixed_parameters=fixed[u]["parameters"],other_parameters=alternative[u]["parameters"],
                fixed_loss=fixed[u]["validation_loss"],other_loss=alternative[u]["validation_loss"]))
write("phase-budget-comparison.csv",matched_phases)
targets=[]
grouped=defaultdict(list)
for q in streams["r1_epoch"]:
    grouped[tuple(q[k] for k in KEYS)].append(q)
for key,points in grouped.items():
    for goal in GOALS:
        valid=[q for q in points if float(q["validation_accuracy"])*100+1e-6>=goal
               and (key[0]=="reduced" or q["structural_features"]=="15")]
        first=min(valid,key=lambda q:int(q["checkpoint"])) if valid else {}
        targets.append(dict(zip(KEYS,key),threshold=goal,reached=bool(first),
                           **{k:first.get(k,"") for k in ("checkpoint","epoch","samples",
                                                         "updates","wall_seconds","validation_accuracy")}))
write("first-targets.csv",targets)
assert all(sha(Path(path))==digest for path,digest in before.items())
write("baseline-integrity.csv",[dict(path=p,sha256=v,unchanged=True) for p,v in before.items()])
print(f"{len(runs)} training runs, selected {winner}",flush=True)
