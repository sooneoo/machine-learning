#!/usr/bin/env python3
"""Supplement measured runs with replay, interventions and result archive."""
import csv
import hashlib
import pathlib
import statistics
import subprocess
import sys
import zipfile
from collections import defaultdict

out,binary,data=map(pathlib.Path,sys.argv[1:4])
root=pathlib.Path(__file__).resolve().parents[1]
def read(name):
    return list(csv.DictReader((out/name).open()))
def write(name,rows):
    rows=list(rows)
    with (out/name).open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ["status"])
        w.writeheader()
        w.writerows(rows)
def run(*args):
    return subprocess.check_output([str(binary),*map(str,args)],text=True)
runs=read("runs.csv")
state=[]
for r in runs:
    if r["phase"]!="validation" or not r.get("graph_directory") or not r["name"].startswith("T"):continue
    graph=out/r["graph_directory"]/"final-00.graph"
    if not graph.exists():continue
    for tag,*v in csv.reader(run("--recurrence",graph,r["split_seed"],data).splitlines()):
        if tag=="state":
            state.append(dict(name=r["name"],seed=r["seed"],split_seed=r["split_seed"],**dict(zip(
                "dataset_split step cross_entropy correct max_abs_activation rms_state_change".split(),v))))
write("state-trace.csv",state)
# Replay compares complete checkpoint files and non-timing decisions.
source=out/"graphs/T4-42-51-validation"
replay=out/"graphs/replay-T4-42"
replay.mkdir(exist_ok=True)
log=run("--r2","T4",42,51,data,replay,32)
(out/"raw/replay-T4-42.log").write_text(log)
comparisons=[]
for p in sorted(source.glob("*.graph")):
    q=replay/p.name
    comparisons.append(dict(graph=p.name,identical=q.exists() and p.read_bytes()==q.read_bytes()))
for seed in range(42,47):
    a=out/"graphs"/f"R2-clean-{seed}-51-validation"
    b=out/"graphs"/f"DAG-{seed}-51-validation"
    for p in sorted(a.glob("*.graph")):
        q=b/p.name
        comparisons.append(dict(graph=f"DAG-{seed}/{p.name}",identical=q.exists() and p.read_bytes()==q.read_bytes()))
write("reproducibility.csv",comparisons)
assert all(r["identical"] for r in comparisons if not r["graph"].startswith("DAG-"))
# Make an intervention topology by removing delayed references inside SCCs.
selected=next((r for r in read("selection.csv") if r["variant"]=="locked-cycle"),None)
if selected:
    original=pathlib.Path(selected["graph"])
    lines=original.read_text().splitlines()
    header=lines[0].split()
    nodes={int(v[1]):list(map(int,v[2:])) for line in lines[1:] if (v:=line.split())[0]=="n"}
    reach={i:{j&~0x20000000 for j in refs if (j&0xc0000000)==0x80000000} for i,refs in nodes.items()}
    for k in nodes:
        for i in nodes:
            if k in reach[i]:reach[i].update(reach[k])
    for i,refs in nodes.items():
        for k,r in enumerate(refs):
            if r&0x20000000 and i in reach[r&~0x20000000]:refs[k]=0xc0000000
    outputs=list(map(int,lines[-1].split()[1:]))
    live=set()
    todo=outputs[:]
    while todo:
        r=todo.pop()&~0x20000000
        if r in live:continue
        live.add(r)
        todo.extend(nodes.get(r,[]))
    params=[line for line in lines if line.startswith("p ") and int(line.split()[1]) in live]
    header[1]=str(len(params))
    header[2]=str(sum(i in live for i in nodes))
    muted=out/"graphs/locked-cycle-muted.graph"
    muted.write_text(" ".join(header)+"\n"+"\n".join(
        [line for line in lines if line.startswith("c ")]+params+
        ["n "+" ".join(map(str,[i,*refs])) for i,refs in nodes.items() if i in live]+[lines[-1]])+"\n")
    # Explicit time-unrolled graph with the same stable parameter IDs.
    original_nodes={int(v[1]):list(map(int,v[2:])) for line in lines[1:] if (v:=line.split())[0]=="n"}
    steps=int(lines[0].split()[-1])
    next_id=int(lines[0].split()[3])
    mapping={}
    expanded={}
    for t in range(steps):
        for i in original_nodes:
            mapping[t,i]=0x80000000|next_id
            next_id+=1
        for i,refs in original_nodes.items():
            dest=[]
            for r in refs:
                if r&0x20000000:
                    dest.append(mapping[t-1,r&~0x20000000] if t else 0xc0000000)
                elif r in original_nodes:dest.append(mapping[t,r])
                else:dest.append(r)
            expanded[mapping[t,i]]=dest
    new_outputs=[mapping.get((steps-1,r),r) for r in outputs]
    live=set()
    todo=new_outputs[:]
    while todo:
        r=todo.pop()
        if r in live:continue
        live.add(r)
        todo.extend(expanded.get(r,[]))
    expanded={i:r for i,r in expanded.items() if i in live}
    unrolled=out/"graphs/locked-cycle-unrolled.graph"
    old_header=lines[0].split()
    params_u=[line for line in lines if line.startswith("p ") and int(line.split()[1]) in live]
    old_header[1:4]=[str(len(params_u)),str(len(expanded)),str(next_id)]
    old_header[-1]="1"
    unrolled.write_text(" ".join(old_header)+"\n"+"\n".join(
        [line for line in lines if line.startswith("c ")]+params_u+
        ["n "+" ".join(map(str,[i,*refs])) for i,refs in expanded.items()]+
        ["o "+" ".join(map(str,new_outputs))])+"\n")
    locked=[r for r in read("locked-graph-retraining.csv") if r["name"] not in ("locked-muted","locked-unrolled")]
    for mode,target,pcount,ncount in [("muted",muted,len(params),header[2]),
            ("unrolled",unrolled,len(params_u),len(expanded))]:
        for seed in range(42,47):
            directory=out/"graphs"/f"locked-{mode}-{seed}"
            directory.mkdir(exist_ok=True)
            result=dict(name="locked-"+mode,seed=seed,split_seed=51,phase="locked",status="ok",parameters=pcount,nodes=ncount)
            try:
                text=run("--r2-locked",original,target,seed,51,data,directory)
            except subprocess.CalledProcessError:
                result["status"]="failed"
                locked.append(result)
                continue
            (out/"raw"/f"locked-{mode}-{seed}.log").write_text(text)
            for tag,*v in csv.reader(text.splitlines()):
                if tag=="quality" and v[0]=="final":
                    result[v[1]+"_accuracy"]=v[4]
                    result[v[1]+"_loss"]=v[3]
            for tag,*v in csv.reader(run("--evaluate",directory/"final-00.graph",51,data).splitlines()):
                if tag=="quality" and v[1]=="test":
                    result["test_accuracy"]=v[4]
                    result["test_loss"]=v[3]
            locked.append(result)
    write("locked-graph-retraining.csv",locked)
    # Diagram uses actual selected graph, with stable IDs.
    diagram=["```mermaid","flowchart LR"]
    for line in original.read_text().splitlines()[1:]:
        v=line.split()
        if v[0]=="n":
            i=int(v[1]); diagram.append(f'    n{i}["FMA {i&0x1fffffff}"]')
            for k,raw in enumerate(map(int,v[2:])):
                identifier=raw&~0x20000000
                kind=identifier&0xc0000000
                label={0:"x",0x40000000:"p",0x80000000:"FMA",0xc0000000:"c"}[kind]
                diagram.append(f'    n{identifier}["{label} {identifier&0x1fffffff}"]')
                diagram.append(f'    n{identifier} {"-.->" if raw&0x20000000 else "-->"}|{"delay" if raw&0x20000000 else "abc"[k]}| n{i}')
        if v[0]=="o":
            for k,i in enumerate(v[1:]):diagram.append(f'    n{i} --> l{k}["Logit {k+1}"]')
    diagram.append("```")
    (out/"selected-graph.md").write_text("\n".join(diagram)+"\n")
# Simple vector plots with measured checkpoint medians.
traces=read("training-trace.csv")
for row in traces:
    path=out/"graphs"/f"{row['name']}-{row['seed']}-{row['split_seed']}-{row['phase']}"/f"{row['structural_phase']}-{int(row['checkpoint']):02}.graph"
    if not path.exists():continue
    head,*records=path.read_text().splitlines()
    items=head.split()
    row["physical_nodes"]=int(items[2])
    refs=[int(v) for line in records if line.startswith("n ") for v in line.split()[2:]]
    delayed=[v&~0x20000000 for v in refs if v&0x20000000]
    row["delayed_edges"]=len(delayed)
    row["delay_sources"]=len(set(delayed))
    row["executed_fma"]=row["nodes"]
write("training-trace.csv",traces)

names=["DAG","T2","T4","T8","T4-16"]
colors=["#111827","#0284c7","#dc2626","#059669","#9333ea"]
metrics=[("validation_accuracy","Validační přesnost",1),("parameters","Parametry",32),("nodes","FMA na vzorek",512),("physical_nodes","Fyzické uzly",64),("delayed_edges","Zpožděné hrany",4)]
for metric,title,ymax in metrics:
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="470" viewBox="0 0 840 470">','<rect width="840" height="470" fill="white"/>',f'<text x="60" y="30" font-size="21">{title} – Iris, split 51, FP32</text>']
    svg+=['<path d="M65 50 V390 H805" stroke="#333" fill="none"/>']
    for tick in range(6):
        y=390-tick*68
        svg.append(f'<text x="5" y="{y+4}" font-size="12">{ymax*tick/5:.2g}</text><path d="M65 {y} H805" stroke="#ddd"/>')
    for tick in range(6):
        x=65+740*tick/5
        svg.append(f'<text x="{x-10}" y="410" font-size="12">{200*tick}</text>')
    for i,name in enumerate(names):
        groups=defaultdict(list)
        for r in traces:
            if r["name"]==name and r["split_seed"]=="51" and r.get(metric) not in (None,""):groups[int(r["epoch"])].append(float(r[metric]))
        points=" ".join(f"{65+740*epoch/1000:.1f},{390-340*statistics.median(v)/ymax:.1f}" for epoch,v in sorted(groups.items()))
        svg.append(f'<polyline points="{points}" stroke="{colors[i]}" stroke-width="2.5" fill="none"/>')
        svg.append(f'<text x="{65+140*i}" y="450" fill="{colors[i]}" font-size="15">{name}</text>')
    svg.append('<text x="400" y="430">Epocha</text></svg>')
    (root/"spec"/f"graf-rspn-{metric}.svg").write_text("\n".join(svg))
# Topology counts and empirical Pareto comparison for actual final graphs.
graphs=read("graph-statistics.csv")
for q in graphs:
    path=out/q["graph_directory"]/"final-00.graph"
    if not path.exists():continue
    nodes=[line.split() for line in path.read_text().splitlines() if line.startswith("n ")]
    refs=[int(v) for line in nodes for v in line[2:]]
    q["operand_edges"]=len(refs)
    q["delay_sources"]=len({v&~0x20000000 for v in refs if v&0x20000000})
    q["parameter_uses"]=sum((v&0xc0000000)==0x40000000 for v in refs)
write("graph-statistics.csv",graphs)
metrics=["validation_accuracy","parameters","physical_nodes","executed_fma","inference_bytes","interpreter_class_us","wall_seconds"]
pool=[r for r in graphs if r["split_seed"]=="51" and all(r.get(k) not in (None,"") for k in metrics)]
def vector(r):return (-float(r[metrics[0]]),*(float(r[k]) for k in metrics[1:]))
front=[]
for r in pool:
    values=vector(r)
    if not any(all(a<=b for a,b in zip(vector(q),values)) and any(a<b for a,b in zip(vector(q),values)) for q in pool):
        front.append(r)
write("pareto.csv",front)
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="450" viewBox="0 0 840 450">','<rect width="840" height="450" fill="white"/>','<text x="60" y="30" font-size="21">Pareto – Iris, split 51: přesnost a skutečné FMA</text>','<path d="M65 50 V390 H805" stroke="#333" fill="none"/>']
maximum=max(float(q["executed_fma"]) for q in pool)
for tick in range(6):
    y=390-tick*68
    svg.append(f'<text x="8" y="{y+4}" font-size="12">{tick/5:.1f}</text><path d="M65 {y} H805" stroke="#ddd"/>')
    x=65+740*tick/5
    svg.append(f'<text x="{x-8}" y="410" font-size="12">{maximum*tick/5:.0f}</text>')
for r in pool:
    x=65+740*float(r["executed_fma"])/maximum
    y=390-340*float(r["validation_accuracy"])
    color="#dc2626" if r["name"].startswith("T") else "#0284c7"
    radius=5 if r in front else 2
    svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}" opacity="0.75"/>')
svg.append('<text x="350" y="430">FMA na vzorek (červená RSPN, modrá DAG)</text></svg>')
(root/"spec/graf-rspn-pareto.svg").write_text("\n".join(svg))
print("Replay and supplemental diagnostics complete",flush=True)
