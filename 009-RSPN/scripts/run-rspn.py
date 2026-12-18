#!/usr/bin/env python3
"""Run the paired RSPN sweep. Selection is fixed before held-out evaluation."""
import runpy
import sys
import os
import csv
import subprocess as sp
from pathlib import Path
import statistics as st
import hashlib
import platform

h=runpy.run_path(str(Path(__file__).with_name("run-r2.py")))
globals().update({k:v for k,v in h.items() if not k.startswith("__")})
FIELDS["rspn_graph"]="physical_nodes executed_fma steps delayed_edges".split()
FIELDS["rspn_work"]="checkpoint forward_fma backward_nodes".split()
groups={}
interventions=[]
statistics=[]
matched=[]
selection=[]
archive_root=ROOT.parent/"008-SPN"
archives=sorted(archive_root.glob("*vysledky.zip"))
before={str(p):sha(p) for p in archives}

def series(name,mode,limit,split=51,cap=None,binary=BINARY):
    out=[]
    for seed in SEEDS:
        path=directory(name,seed,split,"validation")
        if cap: os.environ["RSPN_WORK_CAP"]=str(cap[seed])
        try:
            r,rows=launch(name,seed,split,"validation",[binary,"--r2",mode,seed,split,DATA,path,limit],
                "r2",mode=mode,limit=limit,graph_directory=str(path.relative_to(OUT)))
        finally:
            os.environ.pop("RSPN_WORK_CAP",None)
        if rows["rspn_graph"]: r.update(rows["rspn_graph"][-1])
        else: r.update(physical_nodes=r.get("nodes"),executed_fma=r.get("nodes"),steps=1,delayed_edges=0)
        if binary==BINARY and (path/"final-00.graph").exists():
            result=sp.check_output([str(BINARY),"--recurrence",str(path/"final-00.graph"),str(split),str(DATA)],text=True)
            active=[]
            for tag,*v in csv.reader(result.splitlines()):
                if tag=="cycle":
                    r.update(scc=int(v[0]),self_loops=int(v[1]),cyclic_delay_edges=int(v[2]))
                if tag=="intervention":
                    interventions.append(dict(key(name,seed,split,"validation"),**dict(zip(
                        "variant split original_ce intervention_ce contrast_gap correct changed active".split(),v))))
                    if v[0]=="0": active.append(v[-1]=="1")
            r["active_cycle"]=int(r.get("scc",0)>0 and all(active))
        out.append((r,rows))
    groups[name,split]=out
    print(name,split,[(r.get("validation_accuracy"),r.get("active_cycle")) for r,_ in out],flush=True)
    return out

def pair(name,control,split):
    for (a,ar),(b,br) in zip(groups[name,split],groups[control,split]):
        for metric in ("updates","wall_seconds","work"):
            def value(q,work):
                return work.get(q["checkpoint"],0) if metric=="work" else float(q[metric])
            wa={q["checkpoint"]:int(q["forward_fma"])+int(q["backward_nodes"]) for q in ar["rspn_work"]}
            wb={q["checkpoint"]:int(q["forward_fma"])+int(q["backward_nodes"]) for q in br["rspn_work"]}
            aa=ar["r1_epoch"];bb=br["r1_epoch"]
            if not aa or not bb or (metric=="work" and (not wa or not wb)): continue
            ceiling=min(value(aa[-1],wa),value(bb[-1],wb))
            for r,rows,w in [(a,aa,wa),(b,bb,wb)]:
                q=next((q for q in reversed(rows) if value(q,w)<=ceiling),None)
                matched.append(dict(key(r["name"],r["seed"],split,"validation"),pair=name,metric=metric,
                    ceiling=ceiling,actual=value(q,w) if q else "",accuracy=q["validation_accuracy"] if q else ""))

for seed in SEEDS:
    for name in ("ff-2-0","learned-single-3-15"): reference(name,seed)
series("R2-clean","AS",32,binary=CLEAN)
series("DAG","AS",32)
for t in (1,2,4,8): series(f"T{t}",f"T{t}",32)
for cap in (8,10,12,16,24):
    series(f"DAG-{cap}","AS",cap)
    series(f"T4-{cap}","T4",cap)
workcaps={int(r["seed"]):int(r["training_forward_fma"])+int(r["training_backward_nodes_estimate"]) for r,_ in groups["R2-clean",51]}
series("T4-work","T4",32,cap=workcaps)
names=[f"T4-{c}" for c in (8,10,12,16,24)]
winner=min(names,key=lambda n:rank([r for r,_ in groups[n,51]],n))
selection.append(dict(variant=winner,robust=robust([r for r,_ in groups[winner,51]])))
for split in (52,53):
    series("DAG","AS",32,split)
    series("T4","T4",32,split)
    cap=int(winner.split("-")[-1])
    series(f"DAG-{cap}","AS",cap,split)
    series(winner,"T4",cap,split)
    for seed in SEEDS:
        for name in ("ff-2-0","learned-single-3-15"): reference(name,seed,split)
for (name,split) in list(groups):
    if name.startswith("T"):
        control="DAG-"+name.split("-")[-1] if name.startswith("T4-") and name!="T4-work" else "DAG"
        if (control,split) in groups: pair(name,control,split)
# Locked controls keep stable initialization metadata.
old=archive_root/".cache/linux_x86_64/r2/results-r2/graphs"
for name in ("known-baseline","known-r1-five","selected-r2"):
    source=old/(name+"-42-51-posthoc")/"simplified.graph"
    if source.exists():
        for seed in SEEDS: locked(name,source,source,seed)
active=[r for r in runs if r.get("active_cycle") and eligible(r) and r["split_seed"]==51]
if active:
    r=min(active,key=lambda q:(int(q["parameters"]),int(q["executed_fma"]),int(q["inference_bytes"]),float(q["validation_loss"]),q["name"],q["seed"]))
    path=OUT/r["graph_directory"]/"final-00.graph"
    selection.append(dict(variant="locked-cycle",graph=str(path),seed=r["seed"]))
    for seed in SEEDS: locked("locked-cycle",path,path,seed)
write("selection.csv",selection)
# All held-out evaluations follow selection.
held=[]
for r in list(runs):
    if r["status"]!="ok": continue
    if r["kind"]=="reference":
        rr,_=reference(r["name"],r["seed"],r["split_seed"],"test")
        r["test_accuracy"]=rr.get("test_accuracy","")
        r["test_loss"]=rr.get("test_loss","")
        held.append(rr)
    elif r.get("graph_directory"):
        path=OUT/r["graph_directory"]/"final-00.graph"
        if path.exists():
            result=hold(r,path,"final",r.get("epoch",1000))
            held.extend(result)
            for q in result:
                if q["split"]=="test":
                    r["test_accuracy"]=q["accuracy"]
                    r["test_loss"]=q["loss"]
write("runs.csv",runs)
write("summary.csv",summaries(runs))
write("minimum-configurations.csv",minima(runs))
write("experiment-plan.csv",plan)
write("selected-test.csv",held)
write("recurrence-ablations.csv",interventions)
write("graph-statistics.csv",[r for r in runs if "physical_nodes" in r])
write("cost-matched.csv",matched)
write("search-cost.csv",runs)
write("locked-graph-retraining.csv",[r for r in runs if r["phase"]=="locked"])
write("additional-splits.csv",[r for r in runs if int(r["split_seed"])>51])
for tag,name in [("r1_epoch","training-trace"),("r1_candidate","structure-trace"),("r1_candidate","compression-results"),("rspn_work","work-trace"),("timing","inference-latency")]: write(name+".csv",streams[tag])
write("baseline-integrity.csv",[dict(path=p,before=v,after=sha(Path(p)),unchanged=v==sha(Path(p))) for p,v in before.items()])
write("environment.csv",[dict(cpu=Path("/proc/cpuinfo").read_text().split("model name")[1].splitlines()[0].split(":")[1].strip(),os=platform.platform(),compiler=sp.check_output(["gcc","--version"],text=True).splitlines()[0],flags="-O2 -march=native -DSPN_R2")])
print("Complete",len(runs),flush=True)
