#!/usr/bin/env python3
"""Verify R1 accounting, frozen phases and compression; render measured SVGs."""
from collections import Counter, defaultdict
import csv
from html import escape
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1])
BINARY=Path(sys.argv[2])
DATA=Path(sys.argv[3])
KEY=("name","seed","split_seed","phase")


def read(name):
    with (OUT/name).open(newline="") as file:
        return list(csv.DictReader(file))


def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def key(row):
    return tuple(row[k] for k in KEY)


def graph(path):
    nodes,params,outputs={}, {}, []
    lines=path.read_text().splitlines()
    magic,p,n,next_id=lines[0].split()
    assert magic=="SPN1"
    for line in lines[1:]:
        kind,*fields=line.split()
        if kind=="p":
            params[int(fields[0])]=float.fromhex(fields[1])
        elif kind=="n":
            nodes[int(fields[0])]=tuple(map(int,fields[1:]))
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
        if i in params or 0xc0000000<=i<=0xc0000002:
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
    details=dict(parameters=len(params),nodes=len(nodes),
                 structural_features=sum(1<<i for i in features),
                 nonlinear_nodes=len(nonlinear),polynomial_degree_bound=maximum,
                 shared_nodes=sum(uses[i]>1 for i in nodes),
                 shared_parameters=sum(uses[i]>1 for i in params),
                 parameter_uses=sum(uses[i] for i in params))
    topology=tuple(params),tuple(nodes.items()),tuple(outputs)
    return details,topology,nodes,params,outputs


def verify():
    runs=read("runs.csv")
    lookup={key(r):r for r in runs if r["kind"]=="r1"}
    traces=read("structure-trace.csv")
    details=[]
    last={}
    for q in traces:
        k=key(q)
        if k not in lookup:
            continue
        r=lookup[k]
        phase=q["structural_phase"]
        path=OUT/r["graph_directory"]/f"{phase}-{int(q['checkpoint']):02}.graph"
        info,topology,*_=graph(path)
        assert info["parameters"]==int(q["parameters"])
        assert info["nodes"]==int(q["nodes"])
        assert info["structural_features"]==int(q["structural_features"])
        if phase in ("stabilize","fixed") and k in last:
            assert topology==last[k], (k,phase,q["checkpoint"])
        last[k]=topology
        details.append(dict({f:q[f] for f in KEY},checkpoint=q["checkpoint"],
                            epoch=q["epoch"],structural_phase=phase,
                            graph=str(path.relative_to(OUT)),**info))
    write("graph-statistics.csv",details)
    phases=read("phase-trace.csv")
    anchors={key(q):q for q in phases if q.get("correct")}
    groups=defaultdict(list)
    for q in read("mutation-candidates.csv"):
        if q.get("structural_phase"):
            groups[key(q)+(q["checkpoint"],)].append(q)
    checked=0
    for k,values in groups.items():
        control=next(q for q in values if q["attempt"]=="0")
        assert len(values)<=25 and sum(q["valid"]=="1" for q in values)<=5
        assert sum(q["accepted"]=="1" for q in values)<=1
        for q in values:
            if q["completed"]=="1":
                assert q["samples"]==control["samples"] and q["updates"]==control["updates"]
            if q["accepted"]!="1" or q["attempt"]=="0":
                continue
            assert q["eligible"]=="1" and q["valid"]=="1" and q["completed"]=="1"
            phase=q["structural_phase"]
            if phase=="growth":
                assert q["operation"] in ("input","node")
            elif phase=="compress":
                a=anchors[k[:-1]]
                r=lookup[k[:-1]]
                assert q["operation"] in ("rewire","remove_node","remove_parameter",
                                            "share_node","share_parameter","clean")
                assert int(q["correct"])>=27 and int(q["correct"])+1>=int(a["correct"])
                assert float(q["validation_loss"])<=float(a["validation_loss"])+float(r["tolerance"])+1e-8
                assert r["require_full"]=="0" or q["structural_features"]=="15"
                assert all(int(q[f])<=int(control[f]) for f in ("parameters","nodes","inference_bytes"))
                assert float(q["structural_cost"])<float(control["structural_cost"])
                checked+=1
    for r in lookup.values():
        folder=OUT/r["graph_directory"]
        info,*_=graph(folder/"final-00.graph")
        assert info["parameters"]==int(r["parameters"])
        assert info["structural_features"]==int(r["structural_features"])
        final=(folder/"final-00.graph").read_bytes()
        assert any(p.read_bytes()==final for p in folder.glob("*.graph")
                   if not p.name.startswith(("final","best"))),r["name"]
        assert int(r["samples"])<=180000 and int(r["updates"])<=12000
    print(f"Verified {len(details)} checkpoints, {len(groups)} candidate batches, {checked} accepted compressions")
    return runs,traces,details


def numerical(text):
    exclusions={"r1_candidate":{23,24},"r1_epoch":{5,6},"r1_result":{3,4,14},
                "r1_interval":{5},"r1_work":{4},"r1_transition":{4},
                "r1_final":set(),"r1_anchor":set(),"r1_rollback":set(),
                "r1_selected":set(),"quality":set(),
                "candidate":{17,18},"epoch":{3,4},"selected":set(),
                "sensitivity":set(),"spn_layout":set()}
    return [(tag,*(v for i,v in enumerate(values) if i not in exclusions[tag]))
            for tag,*values in csv.reader(text.splitlines()) if tag in exclusions]


def replay(runs):
    records=[]
    lookup={(r["name"],r["seed"]):r for r in runs if r["split_seed"]=="51"
            and r["phase"]=="validation"}
    fixed=lookup["fixed","42"]
    rollback=next(r for r in runs if r["kind"]=="r1" and r["split_seed"]=="51"
                  and r["stop"]=="no_admissible_candidate")
    for r in (fixed,rollback):
        with tempfile.TemporaryDirectory(dir=OUT.parent) as temp:
            path=Path(temp)
            command=[BINARY,"--r1",r["mode"],r["seed"],51,DATA,path,r["limit"],
                     r["tolerance"],r["require_full"],r["gradual"]]
            text=subprocess.check_output(list(map(str,command)),text=True)
            original=OUT/"raw"/f"{r['name']}-{r['seed']}-51-validation.log"
            assert numerical(text)==numerical(original.read_text()),r["name"]
            source=OUT/r["graph_directory"]
            files=list(source.glob("*.graph"))
            assert all(p.read_bytes()==(path/p.name).read_bytes() for p in files)
            records.append(dict(name=r["name"],seed=r["seed"],numerical_match=True,
                                snapshots=len(files),stop=r["stop"]))
    # The fresh baseline must reproduce archived numerical trajectories.
    base=ROOT/".cache/linux_x86_64/results/raw"
    for name,old in (("baseline-full","full"),("baseline-growth","growth")):
        for seed in range(42,47):
            previous=base/f"{old}-{seed}-51-validation.log"
            current=OUT/"raw"/f"{name}-{seed}-51-validation.log"
            if previous.exists():
                assert numerical(previous.read_text())==numerical(current.read_text())
                records.append(dict(name=name,seed=seed,numerical_match=True,
                                    snapshots="",stop="baseline_match"))
    write("reproducibility.csv",records)


class Figure:
    def __init__(self,width,height,title,subtitle):
        self.body=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                   '<rect width="100%" height="100%" fill="white"/>',
                   '<g font-family="DejaVu Sans,sans-serif">']
        self.text(24,30,title,22)
        self.text(24,54,subtitle,12)

    def text(self,x,y,value,size=12,color="#263945"):
        self.body.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}">{escape(str(value))}</text>')

    def line(self,x,y,xx,yy,color="#dce6ec",width=1):
        self.series([(x,y),(xx,yy)],color,width)

    def series(self,points,color,width=2):
        pts=" ".join(f"{x:.2f},{y:.2f}" for x,y in points)
        if pts:
            self.body.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="{width}"/>')

    def save(self,name):
        (ROOT/"spec"/name).write_text("\n".join(self.body+["</g>","</svg>"])+"\n")


COLORS={"fixed":"#195f92","no-stabilize":"#258155","adaptive":"#9d5328",
        "growth-free":"#76549b","baseline-full":"#b44b64","baseline-growth":"#5e6b76"}


def plot(traces,metrics,axes,filename,title):
    chosen=defaultdict(list)
    for row in traces:
        if row["split_seed"]=="51" and row["phase"]=="validation" and row["name"] in COLORS:
            row=dict(row)
            cp=int(row.get("checkpoint") or int(row["epoch"])//40)
            row["scheduled_epoch"]=cp*40
            chosen[row["name"],cp].append(row)
    width=1120
    fig=Figure(width,103+len(metrics)*235,title,
              "Iris · split 51 · mediány dostupných pěti seedů · Adam 0,001 · dávka 16")
    for i,(name,color) in enumerate(COLORS.items()):
        x=25+i*175
        fig.line(x,78,x+25,78,color,3)
        fig.text(x+30,82,name)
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
                        pts.append((statistics.median(float(s[axis]) for s in samples),
                                    statistics.median(float(s[metric]) for s in samples)))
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



def compression_plot():
    rows=read("compression-results.csv")
    names=("fixed","no-stabilize","adaptive","gradual")
    metrics=(("parameters","Parametry"),("nodes","FMA uzly"),
             ("inference_bytes","Logická paměť (B)"))
    fig=Figure(1100,490,"SPN R1 · změna proti kompresní kotvě",
               "Pouze seedy s kotvou · split 51 · průměr před a po kompresi")
    fig.text(25,82,"Modrá = kotva, zelená = konečný graf")
    for j,(metric,label) in enumerate(metrics):
        x=68+j*350
        top=135
        height=240
        fig.text(x,top-12,label,15)
        groups=[]
        for name in names:
            g=[r for r in rows if r["name"]==name and r["split_seed"]=="51"
               and r.get("anchor_"+metric)]
            groups.append((name,len(g),statistics.mean(float(r["anchor_"+metric]) for r in g),
                           statistics.mean(float(r[metric]) for r in g)))
        maximum=max(max(g[2],g[3]) for g in groups)*1.1
        for tick in range(5):
            y=top+height-height*tick/4
            fig.line(x,y,x+275,y)
            fig.text(x-42,y+4,f"{maximum*tick/4:.3g}",10)
        for index,(name,n,before,after) in enumerate(groups):
            xx=x+index*70
            for offset,value,color in ((0,before,"#195f92"),(22,after,"#258155")):
                h=value/maximum*height
                fig.body.append(f'<rect x="{xx+offset}" y="{top+height-h}" width="20" height="{h}" fill="{color}"/>')
                fig.text(xx+offset,top+height-h-4,f"{value:.0f}",10)
            short={"no-stabilize":"bez stab.","adaptive":"adapt.","gradual":"pozvolna"}.get(name,name)
            fig.text(xx,top+height+17,short,10)
            fig.text(xx,top+height+32,f"n={n}",10)
    fig.save("graf-spn-r1-komprese.svg")

def diagram(path,label):
    info,_,nodes,params,outputs=graph(path)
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
        return f"Konstanta { {0xc0000000:0,0xc0000001:1,0xc0000002:-1}[i] }"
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
             "anchor":"stabilized","stabilized":"stabilized",
             "compress":"compressed","final":"final","best":"final",
             "fixed":"checkpoints","checkpoint":"checkpoints"}
    names=set(mapping.values())
    for name in names:
        (root/name).mkdir(exist_ok=True)
    for directory in list(root.iterdir()):
        if not directory.is_dir() or directory.name in names:
            continue
        for path in directory.glob("*.graph"):
            kind=path.name.split("-")[0]
            shutil.copyfile(path,root/mapping[kind]/(directory.name+"-"+path.name))


if __name__=="__main__":
    runs,traces,details=verify()
    replay(runs)
    categories()
    plot(traces,[("validation_accuracy","Validační přesnost"),("validation_loss","Validační ztráta")],
         [("scheduled_epoch","Plánovaná epocha"),("updates","Všechny aktualizace"),
          ("wall_seconds","Čas hledání (s)")],"graf-spn-r1-uceni.svg","SPN R1 · kvalita a cena hledání")
    plot(traces,[("parameters","Parametry"),("nodes","FMA uzly"),("inference_bytes","Logická paměť (B)")],
         [("scheduled_epoch","Plánovaná epocha")],"graf-spn-r1-struktura.svg","SPN R1 · vývoj topologie")
    compression_plot()
    selected=read("selection.csv")[0]
    diagram(Path(selected["graph"]),"selected-graph")
    diagram(OUT/"graphs/fixed-42-51-validation/final-00.graph","fixed-graph")
    diagram(OUT/"graphs/cap-12-42-51-validation/final-00.graph","sensitive-graph")
