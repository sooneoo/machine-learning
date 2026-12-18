#!/usr/bin/env python3
"""Measure R2, preserving the original baseline and R1 artifacts."""
import csv
from collections import defaultdict, Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics as st
import subprocess as sp
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BINARY,CLEAN,DATA,MANIFEST,OUT=map(Path,sys.argv[1:6])
OUT.mkdir(parents=True,exist_ok=True)
RAW=OUT/"raw"
RAW.mkdir(exist_ok=True)
KEYS=("name","seed","split_seed","phase")
SEEDS=range(42,47)
GOALS=(85,90,93)
REFS=("ff-2-0","ff-control-15-2-2","learned-single-3-15","affine-2-15")
FIELDS={k:v.split() for k,v in {
"r1_candidate":"checkpoint attempt structural_phase operation source target replacement neutral valid completed eligible accepted reason parameters nodes inference_bytes structural_features depth correct validation_loss structural_cost samples updates training_seconds candidate_seconds activation_max gradient_max gradient_norm failure_epoch failure_batch failure_reason",
"r1_epoch":"checkpoint epoch structural_phase samples updates training_seconds wall_seconds training_loss training_accuracy validation_loss validation_accuracy parameters nodes edges structural_features inference_bytes depth structural_cost activation_max gradient_max gradient_norm sensitivity_0 sensitivity_1 sensitivity_2 sensitivity_3",
"r1_transition":"checkpoint from_phase to_phase reason interval_seconds",
"r1_rollback":"checkpoint restored_epoch reason",
"r1_anchor":"checkpoint epoch parameters nodes inference_bytes correct validation_loss",
"r1_selected":"checkpoint attempt",
"r1_result":"epoch samples updates training_seconds wall_seconds accepted proposals invalid rejected candidate_failures numeric_valid compressed anchored stop training_peak_mib activation_max gradient_max gradient_norm reserved_network_bytes reserved_optimizer_bytes reserved_search_bytes",
"r1_final":"parameters nodes edges structural_features inference_bytes depth correct validation_loss sensitivity_0 sensitivity_1 sensitivity_2 sensitivity_3",
"r1_work":"checkpoint structural_phase samples updates training_seconds completed failure_reason activation_max gradient_max gradient_norm",
"r1_interval":"checkpoint structural_phase epoch samples updates interval_seconds status",
"r2_sensitivity":"checkpoint attempt point version split feature maximum rms relative threshold mask nonzero finite perturbed perturbation absolute_gap relative_gap zero_differences",
"r2_threshold":"checkpoint attempt point version split absolute_threshold relative_threshold mask",
"r2_equivalence":"checkpoint attempt point apply accepted rewrites reason logit_gap contrast_gap ce_gap gradient_gap probes samples forward backward forward_fma backward_nodes seconds parameters_before parameters_after nodes_before nodes_after memory_before memory_after slots_before slots_after",
"r2_rewrite":"checkpoint attempt point index rule removed_id replacement_id nodes_removed parameters_removed accepted applied",
"r2_removed":"checkpoint attempt point kind removed_id applied",
"r2_mask":"checkpoint attempt point raw_mask clean_mask raw_train raw_val clean_train clean_val train_mask val_mask finite changed",
"r2_work":"category samples forward backward forward_fma backward_nodes seconds",
"r2_totals":"probes rewrite_groups accepted_groups rejected_groups hypothetical_removed_nodes hypothetical_removed_parameters diagnostic_reserved_bytes training_forward_fma training_backward_nodes_estimate",
"r2_posthoc":"validation_loss_before correct_before validation_loss_after correct_after",
"candidate":"checkpoint attempt operation source target replacement neutral valid completed parameters nodes structural_features samples updates validation_loss validation_accuracy objective training_seconds candidate_seconds failure_epoch failure_batch failure_reason",
"selected":"checkpoint attempt",
"spn_epoch":"epoch samples updates training_seconds wall_seconds training_loss training_accuracy validation_loss validation_accuracy parameters nodes edges depth live_slots structural_features inference_bytes accepted objective activation_max gradient_max gradient_norm",
"epoch":"epoch samples training_loss_online validation_loss validation_accuracy training_seconds training_loss training_accuracy",
"clock":"epoch wall_seconds",
"search":"samples updates training_seconds wall_seconds accepted proposals invalid rejected candidate_failures activation_max gradient_max gradient_norm",
"spn_layout":"parameters nodes edges depth live_slots parameter_uses constant_uses structural_features inference_bytes reserved_network_bytes reserved_optimizer_bytes reserved_search_bytes",
"quality":"checkpoint split epoch loss accuracy",
"timing":"backend output mean_us median_us samples_per_second",
"latency":"backend source_row median_us",
"failure":"failure_epoch failure_batch failure_reason",
"sensitivity":"sensitivity_0 sensitivity_1 sensitivity_2 sensitivity_3",
"memory":"parameters parameter_bytes gradient_bytes adam_moments_bytes adam_control_bytes training_trace_bytes backward_workspace_bytes inference_workspace_bytes dataset_bytes training_algorithm_bytes",
"result":"training_seconds training_peak_mib best_loss_epoch best_accuracy_epoch best_validation_accuracy activation_max gradient_max gradient_norm",
"graph":"nodes edges depth live_slots constants parameter_uses constant_uses topology_data_bytes schedule_bytes constant_bytes structural_features",
"reference_layout":"layout_bytes",
"stability":"epoch activation_max gradient_max gradient_norm activation_nan activation_inf gradient_nan gradient_inf state_nan state_inf",
"threshold":"threshold epoch seconds",
}.items()}
CONFIGS={"r1-instrumented":("instrumented",32),"r2-A":("A",32),
         "r2-S":("S",32),"r2-AS":("AS",32),"r2-reduced":("reduced",32)}
CONFIGS.update({f"r2-AS-cap-{n}":("AS",n) for n in (4,8,10,12,16,24)})
runs=[]
plan=[]
streams=defaultdict(list)
posthoc_runs=[]
reference_plan={r["name"]:r for r in csv.DictReader(
    sp.check_output([CLEAN,"--list"],text=True).splitlines())}


def write(name,rows,fields=None):
    rows=list(rows)
    columns=fields or list(dict.fromkeys(k for r in rows for k in r)) or KEYS
    with (OUT/name).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse(text,kind):
    rows=defaultdict(list)
    for tag,*values in csv.reader(text.splitlines()):
        if tag=="epoch" and kind=="spn":
            tag="spn_epoch"
        if tag in FIELDS:
            if len(values)!=len(FIELDS[tag]):
                raise ValueError(f"{tag}: {values}")
            rows[tag].append(dict(zip(FIELDS[tag],values)))
    return rows


def key(name,seed,split,phase):
    return dict(name=name,seed=seed,split_seed=split,phase=phase)


LARGE = {
    "r2_sensitivity":"input-sensitivity.csv",
    "r2_threshold":"sensitivity-thresholds.csv",
    "r2_equivalence":"equivalence-checks.csv",
    "r2_rewrite":"algebraic-rewrites.csv",
    "r2_removed":"algebraic-rewrites.csv",
}
large_fields={}
for tag,name in LARGE.items():
    large_fields[name]=list(dict.fromkeys(large_fields.get(name,list(KEYS))+FIELDS[tag]))
for name,fields in large_fields.items():
    write(name,[],fields)


def append_large(tag,identity,values):
    name=LARGE[tag]
    with (OUT/name).open("a",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=large_fields[name],extrasaction="ignore")
        writer.writerows(dict(identity,**q) for q in values)


def launch(name,seed,split,phase,command,kind,epochs=1000,**extra):
    identity=key(name,seed,split,phase)
    plan.append(dict(identity,**extra,kind=kind,epochs=epochs,command=" ".join(map(str,command))))
    start=time.monotonic()
    proc=sp.run(list(map(str,command)),capture_output=True,text=True,
                env=dict(os.environ,SPN_REFERENCE_EPOCHS=str(epochs),LC_ALL="C"))
    wall=time.monotonic()-start
    label=f"{name}-{seed}-{split}-{phase}"
    (RAW/(label+".log")).write_text(proc.stdout)
    (RAW/(label+".stderr")).write_text(proc.stderr)
    rows=parse(proc.stdout,kind)
    r=dict(identity,**extra,kind=kind,epochs=epochs,process_seconds=wall,
           status="ok" if proc.returncode==0 else "failed",exit_code=proc.returncode)
    for tag in ("memory","result","search","graph","spn_layout","sensitivity",
                "reference_layout","failure","r1_result","r1_final","r2_totals","r2_posthoc"):
        if rows[tag]:
            r.update(rows[tag][-1])
    if proc.returncode:
        r["failure_reason"]=r.get("failure_reason") or proc.stderr.strip()
    if kind=="reference" and rows["memory"]:
        r.update(samples=epochs*90,updates=epochs*6)
        clock={q["epoch"]:q["wall_seconds"] for q in rows["clock"]}
        for q in rows["epoch"]:
            q["wall_seconds"]=clock[q["epoch"]]
            q["updates"]=int(q["epoch"])*6
        if clock:
            r["wall_seconds"]=rows["clock"][-1]["wall_seconds"]
        if rows["graph"]:
            r["inference_bytes"]=12+sum(int(r[f]) for f in (
                "parameter_bytes","inference_workspace_bytes","topology_data_bytes",
                "schedule_bytes","constant_bytes"))
        else:
            r["inference_bytes"]=12+sum(int(r.get(f,0)) for f in (
                "parameter_bytes","inference_workspace_bytes","layout_bytes"))
            r["structural_features"]=15
    for q in rows["quality"]:
        if q["split"]=="test" and phase!="test":
            raise ValueError("Held-out evaluation before selection")
        if q["checkpoint"]=="initial":
            continue
        prefix=("best_" if q["checkpoint"]=="best" else "")+q["split"]
        r[prefix+"_loss"]=q["loss"]
        r[prefix+"_accuracy"]=q["accuracy"]
    for q in rows["timing"]:
        backend="interpreter" if kind in ("r1","r2","locked","spn") else q["backend"]
        r[backend+"_"+q["output"]+"_us"]=q["median_us"]
        r[backend+"_"+q["output"]+"_throughput"]=q["samples_per_second"]
    if kind in ("r1","r2","locked") and r["status"]=="ok":
        assert int(r["samples"])<=180000 and int(r["updates"])<=12000
        assert int(r["epoch"])<=1000
        entries=rows["r1_work"]+rows["r1_candidate"]
        assert sum(int(q["samples"]) for q in entries)==int(r["samples"]),identity
        assert sum(int(q["updates"]) for q in entries)==int(r["updates"]),identity
        assert sum(int(q["samples"]) for q in rows["r1_interval"])==int(r["samples"]),identity
        for anchor in rows["r1_anchor"]:
            r.update({f"anchor_{k}":v for k,v in anchor.items()})
    if rows["r2_mask"]:
        final=next((q for q in reversed(rows["r2_mask"]) if q["point"] in ("final","posthoc")),None)
        if final:
            r.update({k:v for k,v in final.items() if k not in ("checkpoint","attempt","point")})
        masks={q["checkpoint"]:q for q in rows["r2_mask"] if q["point"]=="checkpoint"}
        for q in rows["r1_epoch"]:
            if q["checkpoint"] in masks:
                q.update({k:v for k,v in masks[q["checkpoint"]].items()
                          if k not in ("checkpoint","attempt","point")})
        if rows["r2_work"]:
            r["diagnostic_seconds"]=sum(float(q["seconds"]) for q in rows["r2_work"])
            r["diagnostic_forward"]=sum(int(q["forward"]) for q in rows["r2_work"])
            r["diagnostic_backward"]=sum(int(q["backward"]) for q in rows["r2_work"])
            r["diagnostic_fma"]=sum(int(q["forward_fma"]) for q in rows["r2_work"])
            r["diagnostic_backward_nodes"]=sum(int(q["backward_nodes"]) for q in rows["r2_work"])
            if "wall_seconds" in r:
                r["other_search_seconds"]=float(r["wall_seconds"])-float(r["training_seconds"])-r["diagnostic_seconds"]
    for tag in list(rows):
        if tag in LARGE:
            append_large(tag,identity,rows.pop(tag))
        else:
            streams[tag].extend(dict(identity,**q) for q in rows[tag])
    if kind=="posthoc":
        posthoc_runs.append(r)
    else:
        runs.append(r)
    return r,rows


def directory(name,seed,split,phase):
    path=OUT/"graphs"/f"{name}-{seed}-{split}-{phase}"
    path.mkdir(parents=True,exist_ok=True)
    return path


def r2(name,seed,split=51):
    mode,limit=CONFIGS[name]
    path=directory(name,seed,split,"validation")
    return launch(name,seed,split,"validation",[BINARY,"--r2",mode,seed,split,
        DATA,path,limit],"r2",mode=mode,limit=limit,
        graph_directory=str(path.relative_to(OUT)))


def clean_r1(name,seed,split=51,mode="no-stabilize"):
    path=directory(name,seed,split,"validation")
    return launch(name,seed,split,"validation",[CLEAN,"--r1",mode,seed,split,
        DATA,path,32,.02,1,0],"r1",mode=mode,limit=32,
        graph_directory=str(path.relative_to(OUT)))


def baseline(seed,split=51):
    path=directory("baseline-full",seed,split,"validation")
    return launch("baseline-full",seed,split,"validation",[CLEAN,"--spn","full",
        seed,split,DATA,path,32,10,1,"bias"],"spn",
        graph_directory=str(path.relative_to(OUT)))


def reference(name,seed,split=51,phase="validation",epochs=1000):
    item=reference_plan[name]
    return launch(name,seed,split,phase,[CLEAN,"--run",item["kind"],item["index"],
        seed,split,DATA]+(["--test"] if phase=="test" else []),"reference",epochs=epochs)


def posthoc(name,source,seed,split=51):
    path=directory(name,seed,split,"posthoc")
    r,rows=launch(name,seed,split,"posthoc",[BINARY,"--r2-inspect",source,split,
        DATA,path],"posthoc",epochs=0,source=str(source),
        graph_directory=str(path.relative_to(OUT)))
    assert r["status"]=="ok",r
    return path/"original.graph",path/"simplified.graph",rows


def locked(name,original,target,seed,split=51):
    path=directory(name,seed,split,"locked")
    return launch(name,seed,split,"locked",[BINARY,"--r2-locked",original,target,
        seed,split,DATA,path],"locked",original=str(original),target=str(target),
        graph_directory=str(path.relative_to(OUT)))


def numerical(text):
    exclusions={"r1_candidate":{23,24},"r1_epoch":{5,6},
      "r1_result":{3,4,14,18,19,20},"r1_interval":{5},"r1_work":{4},
      "r1_transition":{4},"r1_final":set(),"r1_anchor":set(),
      "r1_rollback":set(),"r1_selected":set(),"quality":set()}
    return [(tag,*(v for i,v in enumerate(values) if i not in exclusions[tag]))
        for tag,*values in csv.reader(text.splitlines()) if tag in exclusions]


def replay_pair(clean,instrumented):
    a=RAW/f"r1-clean-{clean['seed']}-{clean['split_seed']}-validation.log"
    b=RAW/f"r1-instrumented-{clean['seed']}-{clean['split_seed']}-validation.log"
    assert numerical(a.read_text())==numerical(b.read_text()),str(a)
    pa=OUT/clean["graph_directory"]
    pb=OUT/instrumented["graph_directory"]
    for f in pa.glob("*.graph"):
        assert f.read_bytes()==(pb/f.name).read_bytes(),str(f)
    # Exact same state, sensitivity measured in the instrumented run only.
    for field in ("raw_mask","clean_mask","train_mask","val_mask","finite"):
        clean[field]=instrumented[field]


def is_full(row):
    return (int(row.get("structural_features",0))==15
              and int(row.get("clean_mask",0))==15
              and int(row.get("train_mask",0))==15
              and int(row.get("val_mask",0))==15 and str(row.get("finite","0"))=="1")


def usable(row):
    return row["status"]=="ok" and row.get("numeric_valid","1")=="1"


def eligible(row,goal=90,functional=True):
    return usable(row) and (is_full(row) if functional else int(row.get("structural_features",0))==15
        ) and float(row.get("validation_accuracy",0))*100+1e-6>=goal


def robust(group,goal=90,functional=True):
    return len(group)==5 and all(usable(r) and (is_full(r) if functional
        else int(r.get("structural_features",0))==15) for r in group
        ) and sum(eligible(r,goal,functional) for r in group)>=4 and (
        st.mean(float(r.get("validation_accuracy",0)) for r in group)*100+1e-6>=goal)


def cost(row):
    return .02*int(row["parameters"])/11+.01*int(row["nodes"])/8+.005*int(row["inference_bytes"])/208


def rank(group,name):
    valid=[r for r in group if usable(r)]
    if not valid:
        return (2,0,math.inf,math.inf,math.inf,name)
    success=robust(group)
    return (0 if success else 1, 0 if success else -sum(eligible(r) for r in group),
        st.median(int(r["parameters"]) for r in valid) if success else -st.mean(
            float(r.get("validation_accuracy",0)) for r in group),
        st.median(cost(r) for r in valid),st.mean(float(r["validation_loss"]) for r in valid),name)


def graph_path(r,q):
    return OUT/r["graph_directory"]/f"{q['structural_phase']}-{int(q['checkpoint']):02}.graph"


def checkpoints(r,rows):
    return [q for q in rows["r1_epoch"] if float(q["validation_accuracy"])*100+1e-6>=90
        and is_full(q) and usable(r)]


def choose_min(r,rows):
    options=checkpoints(r,rows)
    return min(options,key=lambda q:(int(q["parameters"]),int(q["nodes"]),
        int(q["inference_bytes"]),float(q["validation_loss"]),int(q["checkpoint"]))) if options else None


def hold(r,path,label,epoch):
    command=[BINARY,"--evaluate",path,r["split_seed"],DATA]
    plan.append(dict(key(r["name"],r["seed"],r["split_seed"],"held-"+label),
        kind="evaluate",epochs=0,command=" ".join(map(str,command))))
    text=sp.check_output(list(map(str,command)),text=True)
    (RAW/f"{r['name']}-{r['seed']}-{r['split_seed']}-{label}-held.log").write_text(text)
    return [dict(name=r["name"],seed=r["seed"],split_seed=r["split_seed"],
        selection=label,graph=str(path),epoch=epoch,
        **{k:q[k] for k in ("split","loss","accuracy")}) for q in parse(text,"reference")["quality"]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(v):
    try:
        return math.isfinite(float(v))
    except (ValueError,TypeError):
        return False


def summaries(records):
    groups=defaultdict(list)
    for r in records:
        groups[r["name"],r["split_seed"],r["phase"],r["epochs"]].append(r)
    rows=[]
    for (name,split,phase,epochs),group in sorted(groups.items()):
        valid=[r for r in group if r["status"]=="ok"]
        common=dict(name=name,split_seed=split,phase=phase,epochs=epochs,
                    n=len(group),valid=len(valid),failed=len(group)-len(valid))
        rows.append(dict(common,metric="status"))
        metrics=set(k for r in valid for k,v in r.items() if number(v))-set(KEYS)
        for metric in sorted(metrics):
            vals=[float(r[metric]) for r in valid if number(r.get(metric))]
            rows.append(dict(common,metric=metric,mean=st.mean(vals),median=st.median(vals),
                minimum=min(vals),maximum=max(vals),stdev=st.stdev(vals) if len(vals)>1 else "",
                measured=len(vals)))
    return rows


def minima(records):
    groups=defaultdict(list)
    for r in records:
        if r["phase"] in ("validation","locked"):
            groups[r["name"],r["split_seed"],r["phase"]].append(r)
    rows=[]
    for (name,split,phase),group in sorted(groups.items()):
        valid=[r for r in group if usable(r)]
        params=[int(r["parameters"]) for r in valid]
        for goal in GOALS:
            hits=[r for r in valid if eligible(r,goal)]
            old=[r for r in valid if eligible(r,goal,False)]
            rows.append(dict(name=name,split_seed=split,phase=phase,threshold=goal,
                completed=len(valid),mean_accuracy=st.mean(float(r.get("validation_accuracy",0)) for r in group),
                structural_full=sum(int(r.get("structural_features",0))==15 for r in valid),
                cleaned_full=sum(int(r.get("clean_mask",0))==15 for r in valid),
                functional_full=sum(is_full(r) for r in valid),
                structural_seeds_at_target=len(old),functional_seeds_at_target=len(hits),
                robust_r1=robust(group,goal,False),robust_r2=robust(group,goal),
                minimum_successful_parameters=min((int(r["parameters"]) for r in hits),default=""),
                median_parameters=st.median(params) if params else "",
                maximum_parameters=max(params) if params else "",
                parameter_stdev=st.stdev(params) if len(params)>1 else ""))
    return rows


def archive_source(z,member,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(z.read(member))
    return destination


def main():
    archives=[ROOT/"008-SPN-vysledky.zip",ROOT/"008-SPN-R1-vysledky.zip"]
    previous=[*archives,ROOT/".cache/linux_x86_64/results/runs.csv",
              ROOT/".cache/linux_x86_64/r1/results-r1/runs.csv"]
    before={str(p):sha(p) for p in previous if p.is_file()}
    env=dict(platform=platform.platform(),cpu=next(l.split(":",1)[1].strip()
        for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),
        compiler=sp.check_output(["gcc","--version"],text=True).splitlines()[0],
        compiler_flags=os.environ.get("FMA_CFLAGS","-O2 -march=native"),
        iris_sha256=sha(DATA),manifest_sha256=sha(MANIFEST),runner_sha256=sha(BINARY),
        clean_runner_sha256=sha(CLEAN),baseline_commit="e25be42",r1_commit="186836c",
        warmups=1,series=7,passes=24,inputs=128)
    asm=sp.check_output(["objdump","-d",BINARY],text=True)
    env["native_fma_sites"]=len(re.findall(r"\bvfn?m(?:add|sub)",asm))
    env["libm_fmaf_call_sites"]=len(re.findall(r"call.*fmaf@",asm))
    write("environment.csv",[env])
    primary={}
    primary["r1-clean"]=[clean_r1("r1-clean",s) for s in SEEDS]
    for name in CONFIGS:
        primary[name]=[r2(name,s) for s in SEEDS]
        print(name,flush=True)
    for (a,_),(b,_) in zip(primary["r1-clean"],primary["r1-instrumented"]):
        replay_pair(a,b)
    groups={name:[r for r,_ in values] for name,values in primary.items()
            if name.startswith("r2-") and name!="r2-reduced"}
    winner=min(groups,key=lambda name:rank(groups[name],name))
    choices=[]
    for name,values in primary.items():
        if name not in groups:
            continue
        for r,rows in values:
            q=choose_min(r,rows)
            if q is not None:
                choices.append((r,q))
    if choices:
        source,chosen=min(choices,key=lambda rc:(int(rc[1]["parameters"]),int(rc[1]["nodes"]),
            int(rc[1]["inference_bytes"]),float(rc[1]["validation_loss"]),rc[0]["name"],rc[0]["seed"]))
        selected=graph_path(source,chosen)
        write("selection.csv",[dict(variant=winner,robust=robust(groups[winner]),
            graph_name=source["name"],graph_seed=source["seed"],graph=str(selected),
            graph_epoch=chosen["epoch"],graph_parameters=chosen["parameters"],
            graph_validation_accuracy=chosen["validation_accuracy"],exploratory=False)])
    else:
        selected=None
        write("selection.csv",[dict(variant=winner,robust=False,exploratory=True)])

    # Extract the exact archived snapshots and verify the cited R1 identity.
    archive_dir=OUT/"graphs"/"archived-sources"
    archive_dir.mkdir(exist_ok=True)
    sources={}
    with zipfile.ZipFile(archives[1]) as z:
        prefix="results-r1/graphs/cap-12-42-51-validation/"
        member=prefix+"final-00.graph"
        assert z.read(member)==z.read(prefix+"compress-25.graph")
        sources["known-r1-five"]=archive_source(z,member,archive_dir/"known-r1-five.graph")
        assert sources["known-r1-five"].read_text().splitlines()[0].split()[1:3]==["5","12"]
        sources["known-r1-reduced"]=archive_source(z,
            "results-r1/graphs/cap-8-42-51-validation/final-00.graph",
            archive_dir/"known-r1-reduced.graph")
        old=list(csv.DictReader(io.StringIO(z.read("results-r1/runs.csv").decode())))
        reference_row=next(r for r in old if r["name"]=="cap-12" and r["seed"]=="42"
                        and r["split_seed"]=="51" and r["phase"]=="validation")
        assert reference_row["parameters"]=="5" and reference_row["nodes"]=="12"
        for r in old:
            if r["kind"]!="r1" or r["phase"]!="validation":
                continue
            tag=f"{r['name']}-{r['seed']}-{r['split_seed']}"
            member="results-r1/"+r["graph_directory"]+"/final-00.graph"
            path=archive_source(z,member,archive_dir/(tag+".graph"))
            posthoc("archive-"+r["name"],path,int(r["seed"]),int(r["split_seed"]))
    with zipfile.ZipFile(archives[0]) as z:
        sources["known-baseline"]=archive_source(z,
            "results/graphs/cap-4-44-51-validation/checkpoint-25.graph",
            archive_dir/"known-baseline.graph")
    if selected:
        sources["selected-r2"]=selected

    locked_pairs=[]
    for name,path in sources.items():
        original,simplified,rows=posthoc(name,path,42,51)
        if name=="known-r1-five":
            score=rows["r2_posthoc"][0]
            assert score["correct_before"]=="29"
        locked_pairs.append((name,original,simplified))
    print("Selected",winner,"and",len(locked_pairs),"locked topology pairs",flush=True)

    additional=[]
    for split in (52,53):
        for seed in SEEDS:
            a=clean_r1("r1-clean",seed,split)
            b=r2("r1-instrumented",seed,split)
            replay_pair(a[0],b[0])
            additional.extend((a,b,r2("r2-A",seed,split),
                               r2("r2-S",seed,split),r2("r2-AS",seed,split)))
            if winner!="r2-AS":
                additional.append(r2(winner,seed,split))
    extras=[]
    for split in (51,52,53):
        for seed in SEEDS:
            for name in REFS:
                reference(name,seed,split)
            if split==51:
                extras.extend((baseline(seed),clean_r1("r1-adaptive",seed,mode="adaptive")))
    fixed=[]
    for name,original,simplified in locked_pairs:
        for seed in SEEDS:
            fixed.append(locked(name+"-original",original,original,seed))
            fixed.append(locked(name+"-simplified",original,simplified,seed))
    for r,_ in primary[winner]:
        if r["status"]=="ok":
            epochs=math.ceil(int(r["samples"])/90)
            for name in REFS:
                reference(name,r["seed"],phase="matched-budget",epochs=epochs)

    # All topology and policy choices have been frozen before held-out access.
    held=[]
    saved=[pair for values in primary.values() for pair in values]+additional+extras+fixed
    for r,rows in saved:
        if r["status"]!="ok":
            continue
        path=OUT/r["graph_directory"]/("final-25.graph" if r["kind"]=="spn" else "final-00.graph")
        held.extend(hold(r,path,"final",r.get("epoch",1000)))
        q=choose_min(r,rows) if r["kind"] in ("r2","locked") else None
        if q:
            held.extend(hold(r,graph_path(r,q),"minimum",q["epoch"]))
    for split in (51,52,53):
        for seed in SEEDS:
            for name in REFS:
                _,rows=reference(name,seed,split,phase="test")
                held.extend(dict(name=name,seed=seed,split_seed=split,
                    selection=q["checkpoint"],**q) for q in rows["quality"] if q["checkpoint"]!="initial")
    # Keep every R2 training row and source provenance machine-readable.
    summary=summaries(runs)
    write("experiment-plan.csv",plan)
    write("runs.csv",runs)
    write("summary.csv",summary)
    write("training-trace.csv",streams["r1_epoch"]+streams["spn_epoch"]+streams["epoch"])
    write("structure-trace.csv",streams["r1_epoch"]+streams["spn_epoch"])
    write("phase-trace.csv",streams["r1_transition"]+streams["r1_rollback"]+
          streams["r1_anchor"]+streams["r1_interval"])
    write("mutation-candidates.csv",streams["r1_candidate"]+streams["candidate"])
    write("base-training-work.csv",streams["r1_work"])
    write("search-cost.csv",[r for r in runs if r["kind"] in ("r1","r2","spn","locked")])
    write("diagnostic-work.csv",streams["r2_work"])
    write("input-mask-summary.csv",streams["r2_mask"])
    write("posthoc-summary.csv",posthoc_runs)
    write("minimum-configurations.csv",minima(runs))
    write("inference-latency.csv",streams["timing"]+streams["latency"])
    write("numerical-stability.csv",streams["stability"]+streams["failure"]+
        [{k:q[k] for k in KEYS+("checkpoint","epoch","activation_max","gradient_max","gradient_norm","depth")} for q in streams["r1_epoch"]]+
        [{k:q[k] for k in KEYS+("checkpoint","attempt","activation_max","gradient_max","gradient_norm","depth","failure_reason")} for q in streams["r1_candidate"]])
    write("compression-results.csv",[dict({k:r[k] for k in KEYS},**{k:v for k,v in r.items()
        if k.startswith("anchor_") or k in ("parameters","nodes","edges","depth","inference_bytes",
        "validation_accuracy","validation_loss","correct","anchored","compressed","stop",
        "raw_mask","clean_mask","train_mask","val_mask")}) for r in runs if r["kind"]=="r2"])
    write("ablation-results.csv",[r for r in summary if r["phase"]=="validation" and r["split_seed"]==51])
    write("selected-test.csv",held)
    test_lookup={(q["name"],q["seed"],q["split_seed"]):q for q in held
                 if q["selection"]=="final" and q["split"]=="test"}
    write("locked-graph-retraining.csv",[dict(r,test_accuracy=test_lookup[(r["name"],r["seed"],r["split_seed"])]["accuracy"],
          test_loss=test_lookup[(r["name"],r["seed"],r["split_seed"])]["loss"]) for r,_ in fixed if r["status"]=="ok"])
    write("additional-splits.csv",[r for r in runs if r["split_seed"]!=51])
    matched=[]
    for r,rows in primary[winner]:
        for reference_name in ("r1-clean","r1-instrumented",*REFS):
            is_r1=reference_name.startswith("r1-")
            candidates=[q for q in streams["r1_epoch" if is_r1 else "epoch"]
                if q["name"]==reference_name and q["seed"]==r["seed"] and q["split_seed"]==51
                and q["phase"]==("validation" if is_r1 else "matched-budget")]
            for criterion,limit in (("updates",int(r["updates"])),
                                    ("wall_seconds",float(r["wall_seconds"]))):
                available=[q for q in candidates if float(q[criterion])<=limit]
                if available:
                    q=max(available,key=lambda q:float(q[criterion]))
                    matched.append(dict(name=reference_name,seed=r["seed"],criterion=criterion,
                        r2_value=limit,r2_accuracy=r["validation_accuracy"],
                        matched_value=q[criterion],matched_accuracy=q["validation_accuracy"]))
    write("cost-matched.csv",matched)
    assert all(sha(Path(path))==digest for path,digest in before.items())
    write("baseline-integrity.csv",[dict(path=p,sha256=v,unchanged=True) for p,v in before.items()])
    print(f"{len(runs)} training runs, {len(posthoc_runs)} post-hoc evaluations, selected {winner}",flush=True)


if __name__=="__main__":
    main()
