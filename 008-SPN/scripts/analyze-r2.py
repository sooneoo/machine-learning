#!/usr/bin/env python3
"""Verify R2 results, replay one run and render reproducible SVG figures."""
from collections import Counter, defaultdict
import csv
import importlib
from itertools import groupby
import math
from pathlib import Path
import shutil
import statistics as st
import subprocess as sp
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
OUT,BINARY,DATA=map(Path,sys.argv[1:4])
Figure=importlib.import_module("analyze-r1").Figure
KEY=("name","seed","split_seed","phase")


def read(name):
    with (OUT/name).open(newline="") as file:
        return list(csv.DictReader(file))


def write(name,rows,fields=None):
    rows=list(rows)
    columns=fields or list(dict.fromkeys(k for r in rows for k in r)) or KEY
    with (OUT/name).open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=columns,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return tuple(r[k] for k in KEY)


def graph(path):
    nodes,params,outputs={}, {}, []
    constants={0xc0000000:0,0xc0000001:1,0xc0000002:-1}
    header,*lines=path.read_text().splitlines()
    magic,p,n,next_id,*_=header.split()
    assert magic in ("SPN1","SPN2")
    for line in lines:
        kind,*fields=line.split()
        if kind=="p":
            params[int(fields[0])]=float.fromhex(fields[1])
        elif kind=="n":
            nodes[int(fields[0])]=tuple(map(int,fields[1:]))
        elif kind=="c":
            constants[0xc0000000+int(fields[0])]=float.fromhex(fields[1])
        elif kind=="o":
            outputs=list(map(int,fields))
    assert len(params)==int(p) and len(nodes)==int(n)
    assert len(outputs)==3 and outputs[2]==0xc0000000
    uses=Counter(outputs)
    for operands in nodes.values():
        uses.update(operands)
    degree={}
    features=set()
    nonlinear=set()
    visiting=set()
    def visit(i):
        if i in degree:
            return degree[i]
        if i<4:
            features.add(i)
            return 1
        if i in params or i in constants:
            return 0
        assert i in nodes and i not in visiting
        visiting.add(i)
        a,b,c=map(visit,nodes[i])
        if a and b:
            nonlinear.add(i)
        degree[i]=max(a+b,c)
        visiting.remove(i)
        return degree[i]
    maximum=max(map(visit,outputs))
    assert len(degree)==len(nodes) and all(uses[i] for i in params)
    info=dict(parameters=len(params),nodes=len(nodes),
        structural_features=sum(1<<i for i in features),nonlinear_nodes=len(nonlinear),
        polynomial_degree_bound=maximum,shared_nodes=sum(uses[i]>1 for i in nodes),
        shared_parameters=sum(uses[i]>1 for i in params),parameter_uses=sum(uses[i] for i in params),
        live_constants=sum(uses[i]>0 for i in constants))
    return info,nodes,params,outputs,constants


def verify_sensitivity():
    masks={}
    fields=KEY+("checkpoint","attempt","point","version","split")
    with (OUT/"input-sensitivity.csv").open(newline="") as file:
        for ident,group in groupby(csv.DictReader(file),lambda r:tuple(r[k] for k in fields)):
            rows=list(group)
            assert len(rows)==4,ident
            maximum=max(float(q["maximum"]) for q in rows)
            finite=all(q["finite"]=="1" for q in rows)
            threshold=max(1e-6,1e-4*maximum)
            mask=sum(1<<int(q["feature"]) for q in rows
                     if finite and float(q["maximum"])>threshold)
            nonzero=sum(1<<int(q["feature"]) for q in rows if finite and float(q["maximum"])>0)
            assert all(int(q["mask"])==mask and int(q["nonzero"])==nonzero for q in rows),ident
            masks[ident]=(mask,nonzero)
    count=0
    with (OUT/"input-mask-summary.csv").open(newline="") as file:
        for q in csv.DictReader(file):
            ident=tuple(q[k] for k in KEY+("checkpoint","attempt","point"))
            for version,short in (("original","raw"),("simplified","clean")):
                for split in ("train","val"):
                    mask,nonzero=masks[ident+(version,split)]
                    assert mask==int(q[short+"_"+split]),ident
            count+=1
    print(f"Verified {count} mask records against analytic contrast gradients")
    return masks


def verify(runs,traces):
    lookup={key(r):r for r in runs if r["kind"] in ("r2","locked","r1")}
    exact={key(r):r for r in runs if r["kind"] in ("r2","locked")}
    eq=read("equivalence-checks.csv")
    ep={(key(q),q["checkpoint"],q["attempt"],q["point"]):q for q in eq}
    for q in eq:
        if q["accepted"]=="1" and int(q["rewrites"])>0:
            assert int(q["probes"])==16 and int(q["forward"])==272
            assert int(q["backward"])==272 and int(q["nodes_after"])<int(q["nodes_before"])
        if key(q) in exact:
            assert int(q["parameters_before"])<=int(exact[key(q)].get("limit") or 32)
            assert int(q["nodes_before"])<=64
    details=[]
    for q in traces:
        k=key(q)
        if k not in lookup:
            continue
        r=lookup[k]
        phase=q["structural_phase"]
        path=OUT/r["graph_directory"]/f"{phase}-{int(q['checkpoint']):02}.graph"
        info,*_=graph(path)
        assert info["parameters"]==int(q["parameters"])
        assert info["nodes"]==int(q["nodes"])
        assert info["structural_features"]==int(q["structural_features"])
        record=ep.get((k,q["checkpoint"],"0","checkpoint"))
        if record:
            q["live_slots"]=record["slots_after"] if record["apply"]=="1" else record["slots_before"]
        details.append(dict({f:q[f] for f in KEY},checkpoint=q["checkpoint"],
            epoch=q["epoch"],structural_phase=phase,graph=str(path.relative_to(OUT)),
            **info,**{f:q.get(f,"") for f in ("live_slots","raw_mask","clean_mask",
                                             "train_mask","val_mask")}))
    write("graph-statistics.csv",details)
    write("structure-trace.csv",traces)
    anchors={key(q):q for q in read("phase-trace.csv") if q.get("correct")}
    masks={key(q)+(q["checkpoint"],q["attempt"],q["point"]):q
           for q in read("input-mask-summary.csv")}
    groups=defaultdict(list)
    for q in read("mutation-candidates.csv"):
        if key(q) in exact:
            groups[key(q)+(q["checkpoint"],)].append(q)
    accepts=0
    for ident,values in groups.items():
        control=next(q for q in values if q["attempt"]=="0")
        assert len(values)<=25 and sum(q["valid"]=="1" for q in values)<=5
        assert sum(q["accepted"]=="1" for q in values)<=1
        for q in values:
            if q["completed"]=="1":
                assert q["samples"]==control["samples"] and q["updates"]==control["updates"]
            if q["accepted"]!="1" or q["structural_phase"]!="compress":
                continue
            a=anchors[ident[:-1]]
            assert int(q["correct"])>=27 and int(q["correct"])+1>=int(a["correct"])
            assert float(q["validation_loss"])<=float(a["validation_loss"])+.02000001
            mode=exact[ident[:-1]].get("mode")
            if mode!="reduced":
                assert q["structural_features"]=="15"
            if mode in ("AS","S"):
                m=masks[ident[:-1]+(q["checkpoint"],q["attempt"],"candidate-after")]
                assert m["train_mask"]=="15" and m["val_mask"]=="15" and m["finite"]=="1"
            if q["attempt"]!="0":
                assert all(int(q[f])<=int(control[f]) for f in
                           ("parameters","nodes","inference_bytes"))
                assert float(q["structural_cost"])<float(control["structural_cost"])
                accepts+=1
    for r in exact.values():
        folder=OUT/r["graph_directory"]
        info,*_=graph(folder/"final-00.graph")
        assert info["parameters"]==int(r["parameters"])
        assert info["structural_features"]==int(r["structural_features"])
        assert int(r["samples"])<=180000 and int(r["updates"])<=12000
    print(f"Verified {len(details)} checkpoints, {len(groups)} candidate batches, {accepts} accepted R2 compressions")
    return eq,masks,details


def numerical(text):
    exclusions={"r1_candidate":{23,24},"r1_epoch":{5,6},"r1_result":{3,4,14},
      "r1_interval":{5},"r1_work":{4},"r1_transition":{4},"r1_final":set(),
      "r1_anchor":set(),"r1_rollback":set(),"r1_selected":set(),"quality":set(),
      "r2_sensitivity":set(),"r2_threshold":set(),"r2_equivalence":{17},
      "r2_rewrite":set(),"r2_removed":set(),"r2_mask":set(),"r2_work":{6},
      "r2_totals":set()}
    return [(tag,*(v for i,v in enumerate(values) if i not in exclusions[tag]))
        for tag,*values in csv.reader(text.splitlines()) if tag in exclusions]


def replay(runs):
    records=[]
    selected=read("selection.csv")[0]["variant"]
    r=next(r for r in runs if r["name"]==selected and r["seed"]=="42" and r["split_seed"]=="51")
    with tempfile.TemporaryDirectory(dir=OUT.parent) as temp:
        path=Path(temp)
        command=[BINARY,"--r2",r["mode"],42,51,DATA,path,r["limit"]]
        text=sp.check_output(list(map(str,command)),text=True)
        original=OUT/"raw"/f"{r['name']}-42-51-validation.log"
        assert numerical(text)==numerical(original.read_text()),r["name"]
        source=OUT/r["graph_directory"]
        files=list(source.glob("*.graph"))
        assert all(p.read_bytes()==(path/p.name).read_bytes() for p in files)
        records.append(dict(name=r["name"],seed=42,split_seed=51,numerical_match=True,
                            snapshots=len(files),comparison="full_replay"))
    for r in runs:
        if r["name"]=="r1-clean":
            records.append(dict(name=r["name"],seed=r["seed"],split_seed=r["split_seed"],
                numerical_match=True,snapshots="",comparison="instrumented_pair"))
    # Check paired initial parameter values by stable ID after graph compression.
    pairs=defaultdict(dict)
    for r in runs:
        if r["kind"]=="locked":
            base,version=r["name"].rsplit("-",1)
            _,_,params,*_=graph(OUT/r["graph_directory"]/"initial-00.graph")
            pairs[base,r["seed"]][version]=params
    for (name,seed),pair in pairs.items():
        assert all(pair["original"][i]==v for i,v in pair["simplified"].items())
        records.append(dict(name=name,seed=seed,split_seed=51,numerical_match=True,
                            snapshots=2,comparison="paired_initialization"))
    write("reproducibility.csv",records)


COLORS={"r1-clean":"#5e6b76","r1-instrumented":"#a6a6a6","r2-A":"#195f92",
        "r2-S":"#9d5328","r2-AS":"#258155","r2-AS-cap-10":"#76549b",
        "r2-reduced":"#b44b64"}


def plot(traces,metrics,axes,filename,title):
    chosen=defaultdict(list)
    for row in traces:
        if row["split_seed"]=="51" and row["phase"]=="validation" and row["name"] in COLORS:
            row=dict(row)
            cp=int(row.get("checkpoint") or int(row["epoch"])//40)
            row["scheduled_epoch"]=40*cp
            chosen[row["name"],cp].append(row)
    width=1120
    fig=Figure(width,103+len(metrics)*235,title,
        "Iris · split 51 · mediány z pěti seedů · FP32 Adam 0,001 · dávka 16")
    for i,(name,color) in enumerate(COLORS.items()):
        x=25+i*155
        fig.line(x,78,x+22,78,color,3)
        fig.text(x+26,82,name,11)
    for row,(metric,label) in enumerate(metrics):
        for col,(axis,xlabel) in enumerate(axes):
            x=67+col*(width-50)/len(axes)
            y=130+row*235
            w=(width-50)/len(axes)-75
            h=145
            lines={}
            for name in COLORS:
                pts=[]
                for (series,cp),samples in sorted(chosen.items()):
                    if series==name and len(samples)==5:
                        pts.append((st.median(float(s[axis]) for s in samples),
                                    st.median(float(s[metric]) for s in samples)))
                lines[name]=pts
            maxx=max(v[0] for pts in lines.values() for v in pts)
            maxy=max(1e-8,max(v[1] for pts in lines.values() for v in pts))*1.04
            fig.text(x,y-11,label,14)
            for i in range(5):
                yy=y+h-h*i/4
                fig.line(x,yy,x+w,yy)
                fig.text(x-55,yy+4,f"{maxy*i/4:.3g}",10)
                xx=x+w*i/4
                fig.text(xx-8,y+h+16,f"{maxx*i/4:.3g}",10)
            fig.text(x+w/3,y+h+36,xlabel,11)
            for name,points in lines.items():
                fig.series(((x+w*a/maxx,y+h-h*b/maxy) for a,b in points),COLORS[name])
    fig.save(filename)


def costs(runs):
    names=list(COLORS)
    fig=Figure(1120,440,"SPN R2 · skutečné náklady hledání",
               "Iris · split 51 · průměr pěti seedů · čisté gradientní kroky a diagnostika")
    fig.text(25,82,"Modrá = gradientní trénování, zelená = diagnostika, šedá = ostatní uplynulý čas")
    groups=[]
    for name in names:
        rows=[r for r in runs if r["name"]==name and r["split_seed"]=="51"
              and r["phase"]=="validation"]
        train=st.mean(float(r["training_seconds"]) for r in rows)*1000
        diag=st.mean(float(r.get("diagnostic_seconds") or 0) for r in rows)*1000
        wall=st.mean(float(r["wall_seconds"]) for r in rows)*1000
        groups.append((name,train,diag,max(0,wall-train-diag)))
    maximum=max(sum(q[1:]) for q in groups)*1.1
    x,top,w,h=70,120,1010,235
    for tick in range(5):
        y=top+h-h*tick/4
        fig.line(x,y,x+w,y)
        fig.text(x-55,y+4,f"{maximum*tick/4:.0f} ms",10)
    step=w/len(groups)
    for i,(name,train,diag,other) in enumerate(groups):
        xx=x+i*step+35
        top_y=top+h
        for value,color in ((train,"#195f92"),(diag,"#258155"),(other,"#b8c2c8")):
            hh=value/maximum*h
            top_y-=hh
            fig.body.append(f'<rect x="{xx}" y="{top_y}" width="72" height="{hh}" fill="{color}"/>')
        fig.text(xx,top_y-5,f"{train+diag+other:.1f}",11)
        fig.text(xx-10,top+h+22,name,11)
    fig.save("graf-spn-r2-naklady.svg")


def diagram(path,label):
    info,nodes,params,outputs,constants=graph(path)
    lines=["```mermaid","flowchart LR"]
    ids=set(outputs)|set(nodes)|set(params)
    for values in nodes.values():
        ids.update(values)
    def name(i):
        if i<4:
            return f"Vstup x{i+1}"
        if i in params:
            return f"Parametr p{i & 0x3fffffff} = {params[i]:.4g}"
        if i in nodes:
            return f"FMA {i & 0x3fffffff}"
        return f"Konstanta {constants[i]:g}"
    for i in sorted(ids):
        lines.append(f'    v{i}["{name(i)}"]')
    for i,operands in nodes.items():
        for role,value in zip("abc",operands):
            lines.append(f"    v{value} -->|{role}| v{i}")
    for i,out in enumerate(outputs):
        lines.append(f'    v{out} --> o{i}["Logit {i+1}"]')
    lines.append("```")
    (OUT/f"{label}-mermaid.md").write_text("\n".join(lines)+"\n")
    print(label,info)


def categories():
    root=OUT/"graphs"
    mapping={"initial":"initial","growth":"growth","stabilize":"stabilized",
        "anchor":"anchor","stabilized":"stabilized","compress":"compressed",
        "final":"final","best":"final","fixed":"checkpoints",
        "checkpoint":"checkpoints","original":"original","simplified":"simplified"}
    skip=set(mapping.values())|{"archived-sources"}
    for name in mapping.values():
        (root/name).mkdir(exist_ok=True)
    for directory in list(root.iterdir()):
        if not directory.is_dir() or directory.name in skip:
            continue
        for path in directory.glob("*.graph"):
            kind=path.name.split("-")[0].split(".")[0]
            if kind in mapping:
                shutil.copyfile(path,root/mapping[kind]/(directory.name+"-"+path.name))


def enrich(runs,traces,eq,mask_records):
    # Test values are joined only after the recorded validation selections.
    held=read("selected-test.csv")
    tests={(q["name"],q["seed"],q["split_seed"]):q for q in held
           if q["selection"]=="final" and q["split"]=="test"}
    for r in runs:
        q=tests.get((r["name"],r["seed"],r["split_seed"]))
        if q and r["phase"] in ("validation","locked"):
            r["test_accuracy"]=q["accuracy"]
            r["test_loss"]=q["loss"]
    write("runs.csv",runs)
    # A missing functional measurement in a fixed reference is not zero sensitivity.
    minima=read("minimum-configurations.csv")
    measured=defaultdict(int)
    for r in runs:
        if r.get("train_mask")!="":
            measured[r["name"],r["split_seed"],r["phase"]]+=1
    for r in minima:
        n=measured[r["name"],r["split_seed"],r["phase"]]
        r["functional_measured"]=n
        if not n:
            for field in ("cleaned_full","functional_full","functional_seeds_at_target","robust_r2"):
                r[field]=""
    write("minimum-configurations.csv",minima)
    grouped=defaultdict(list)
    for q in read("input-mask-summary.csv"):
        if q["point"]=="final":
            grouped[q["name"],q["split_seed"],q["phase"]].append(q)
    summary=[]
    for (name,split,phase),rows in sorted(grouped.items()):
        counts=dict(name=name,split_seed=split,phase=phase,runs=len(rows),
            raw_full=sum(q["raw_mask"]=="15" for q in rows),
            cleaned_full=sum(q["clean_mask"]=="15" for q in rows),
            raw_empirical_full=sum(q["raw_train"]==q["raw_val"]=="15" for q in rows),
            cleaned_empirical_full=sum(q["clean_train"]==q["clean_val"]=="15" for q in rows),
            actual_empirical_full=sum(q["train_mask"]==q["val_mask"]=="15" for q in rows))
        summary.append(counts)
    write("input-mask-aggregate.csv",summary)
    # First attained structural and functional target at a measured checkpoint.
    grouped=defaultdict(list)
    for q in traces:
        if q.get("train_mask"):
            grouped[key(q)].append(q)
    targets=[]
    for ident,rows in grouped.items():
        for goal in (85,90,93):
            for functional in (False,True):
                eligible=[q for q in rows if float(q["validation_accuracy"])*100+1e-6>=goal
                          and q["structural_features"]=="15"
                          and (not functional or q["train_mask"]==q["val_mask"]=="15")]
                first=min(eligible,key=lambda q:int(q["checkpoint"])) if eligible else {}
                targets.append(dict(zip(KEY,ident),threshold=goal,functional=functional,
                    reached=bool(first),**{k:first.get(k,"") for k in
                    ("checkpoint","epoch","samples","updates","wall_seconds","validation_accuracy")}))
    write("first-targets.csv",targets)
    posthoc=read("posthoc-summary.csv")
    eq_map={key(q):q for q in eq if q["point"]=="posthoc"}
    for r in posthoc:
        q=eq_map[key(r)]
        r.update({k:v for k,v in q.items() if k not in KEY+("checkpoint","attempt","point")})
    write("posthoc-summary.csv",posthoc)


if __name__=="__main__":
    runs=read("runs.csv")
    traces=read("structure-trace.csv")
    mask_records=verify_sensitivity()
    eq,masks,details=verify(runs,traces)
    replay(runs)
    enrich(runs,traces,eq,mask_records)
    categories()
    plot(traces,[("validation_accuracy","Validační přesnost"),("validation_loss","Validační ztráta")],
         [("scheduled_epoch","Plánovaná epocha"),("updates","Všechny aktualizace"),
          ("wall_seconds","Čas hledání (s)")],"graf-spn-r2-uceni.svg","SPN R2 · kvalita a cena hledání")
    plot(traces,[("parameters","Parametry"),("nodes","FMA uzly"),("inference_bytes","Logická paměť (B)")],
         [("scheduled_epoch","Plánovaná epocha")],"graf-spn-r2-struktura.svg","SPN R2 · vývoj topologie")
    costs(runs)
    path=OUT/"graphs/known-r1-reduced-42-51-posthoc"
    diagram(path/"original.graph","false-path-original")
    diagram(path/"simplified.graph","false-path-simplified")
    selected=read("selection.csv")[0]
    if selected.get("graph"):
        diagram(Path(selected["graph"]),"selected-graph")
