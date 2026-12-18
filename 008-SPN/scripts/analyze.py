#!/usr/bin/env python3
"""Verify saved topology and accounting, then generate reproducible SVGs."""
from collections import Counter, defaultdict
import csv
from html import escape
import math
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/".cache/linux_x86_64/results"
SPEC = ROOT/"spec"
KEYS = ("name","seed","split_seed","phase")


def read(name):
    with (OUT/name).open(newline="") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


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
    degrees={}
    visiting=set()
    nonlinear=set()
    features=set()
    def degree(i):
        if i in degrees:
            return degrees[i]
        if i<4:
            features.add(i)
            return 1
        if i in params or 0xc0000000<=i<=0xc0000002:
            return 0
        assert i in nodes and i not in visiting
        visiting.add(i)
        a,b,c=map(degree,nodes[i])
        if a and b:
            nonlinear.add(i)
        value=max(a+b,c)
        visiting.remove(i)
        degrees[i]=value
        return value
    max_degree=max(map(degree,outputs))
    assert len(degrees)==len(nodes)
    assert all(uses[i] for i in params)
    return dict(graph=str(path.relative_to(OUT)), parameters=len(params),nodes=len(nodes),
                nonlinear_nodes=len(nonlinear),polynomial_degree_bound=max_degree,
                shared_nodes=sum(uses[i]>1 for i in nodes),
                shared_parameters=sum(uses[i]>1 for i in params),
                parameter_uses=sum(uses[i] for i in params),
                structural_features=sum(1<<i for i in features)),nodes,params,outputs


def verify():
    runs=read("runs.csv")
    lookup={tuple(r[k] for k in KEYS):r for r in runs}
    traces=read("structure-trace.csv")
    details=[]
    for row in traces:
        run=lookup[tuple(row[k] for k in KEYS)]
        path=OUT/run["graph_directory"]/f"checkpoint-{int(row['epoch'])//40:02}.graph"
        info,*_=graph(path)
        assert info["parameters"]==int(row["parameters"])
        assert info["nodes"]==int(row["nodes"])
        assert info["structural_features"]==int(row["structural_features"])
        details.append(dict({k:row[k] for k in KEYS},epoch=row["epoch"],**info))
    write("graph-details.csv",details)
    candidates=read("mutation-candidates.csv")
    groups=defaultdict(list)
    for r in candidates:
        groups[tuple(r[k] for k in KEYS)+(r["checkpoint"],)].append(r)
    for key,rows in groups.items():
        assert sum(int(r["accepted"]) for r in rows)==1,key
        assert len(rows)<=25 and sum(r["valid"]=="1" for r in rows)<=5,key
        winner=next(r for r in rows if r["accepted"]=="1")
        assert winner["completed"]=="1",key
        if key[0]!="random" and winner["attempt"]!="0":
            assert float(winner["delta_j"]) < -0.0000099,key
        for r in rows:
            if r["completed"]=="1":
                assert r["samples"]==rows[0]["samples"]
                assert r["updates"]==rows[0]["updates"]
    minima=[]
    grouped=defaultdict(list)
    for r in traces:
        if r["phase"]=="validation" and r["split_seed"]=="51":
            grouped[r["name"],r["seed"]].append(r)
    for (name,seed),rows in sorted(grouped.items()):
        for threshold in (85,90,93):
            good=[r for r in rows if r["structural_features"]=="15"
                  and float(r["validation_accuracy"])*100+1e-6>=threshold]
            winner=min(good,key=lambda r:(int(r["parameters"]),int(r["nodes"]),
                       int(r["inference_bytes"]),float(r["validation_loss"]),int(r["epoch"]))) if good else {}
            minima.append(dict(name=name,seed=seed,threshold=threshold,reached=bool(winner),
                **{k:winner.get(k,"") for k in ("epoch","parameters","nodes","inference_bytes","validation_accuracy")}))
    write("checkpoint-minima.csv",minima)
    return traces,details,runs,candidates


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
        self.body.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="{width}"/>')

    def save(self,name):
        (SPEC/name).write_text("\n".join(self.body+["</g>","</svg>"])+"\n")


COLORS={"full":"#195f92","growth":"#258155","prune":"#9d5328","random":"#76549b",
        "affine-32":"#b44b64","long":"#5e6b76"}


def panels(traces,metrics,axes,filename,title):
    chosen=defaultdict(list)
    for row in traces:
        if row["split_seed"]=="51" and row["phase"]=="validation" and row["name"] in COLORS:
            chosen[row["name"],int(row["epoch"])].append(row)
    width=1120
    figure=Figure(width,103+len(metrics)*235,title,
                 "Iris · split 51 · mediány pěti seedů · Adam 0,001 · dávka 16 · Linux x86-64")
    for i,(name,color) in enumerate(COLORS.items()):
        x=25+i*175
        figure.line(x,78,x+25,78,color,3)
        figure.text(x+30,82,name)
    for row,(metric,label) in enumerate(metrics):
        for col,(axis,xlabel) in enumerate(axes):
            x=67+col*(width-50)/len(axes)
            y=130+row*235
            w=(width-50)/len(axes)-75
            h=145
            lines={}
            for name in COLORS:
                points=[]
                for (series,epoch),samples in sorted(chosen.items()):
                    if series==name and len(samples)==5:
                        points.append((statistics.median(float(s[axis]) for s in samples),
                                       statistics.median(float(s[metric]) for s in samples)))
                lines[name]=points
            maxx=max(v[0] for pts in lines.values() for v in pts)
            maxy=max(v[1] for pts in lines.values() for v in pts)
            maxy=max(1e-8,maxy)*1.04
            figure.text(x,y-11,label,14)
            for i in range(5):
                yy=y+h-h*i/4
                figure.line(x,yy,x+w,yy)
                figure.text(x-55,yy+4,f"{maxy*i/4:.3g}",10)
                xx=x+w*i/4
                figure.text(xx-8,y+h+16,f"{maxx*i/4:.3g}",10)
            figure.text(x+w/3,y+h+36,xlabel,11)
            for name,points in lines.items():
                figure.series(((x+w*a/maxx,y+h-h*b/maxy) for a,b in points),COLORS[name])
    figure.save(filename)


def diagram():
    selected=read("selection.csv")[0]
    path=Path(selected["graph"])
    if not path.exists():
        path=OUT/Path(selected["graph"]).relative_to(Path(".cache/linux_x86_64/results"))
    info,nodes,params,outputs=graph(path)
    lines=["```mermaid","flowchart LR"]
    ids=set(outputs)|set(nodes)|set(params)
    for values in nodes.values(): ids.update(values)
    def label(i):
        if i<4: return f"Vstup x{i+1}"
        if i in params: return f"Parametr p{i & 0x3fffffff} = {params[i]:.4g}"
        if i in nodes: return f"FMA {i & 0x3fffffff}"
        return f"Konstanta { {0xc0000000:0,0xc0000001:1,0xc0000002:-1}[i] }"
    for i in sorted(ids):
        lines.append(f'    v{i}["{label(i)}"]')
    for i,operands in nodes.items():
        for role,value in zip("abc",operands):
            lines.append(f"    v{value} -->|{role}| v{i}")
    for i,out in enumerate(outputs):
        lines.append(f'    v{out} --> o{i}["Logit {i+1}"]')
    lines.append("```")
    (OUT/"selected-graph-mermaid.md").write_text("\n".join(lines)+"\n")
    return info


if __name__=="__main__":
    traces,details,runs,candidates=verify()
    panels(traces,[("validation_accuracy","Validační přesnost"),("validation_loss","Validační ztráta"),("objective","Cílová funkce J")],
           [("epoch","Epocha linie"),("updates","Všechny aktualizace"),("wall_seconds","Čas hledání (s)")],
           "graf-spn-uceni.svg","SPN · kvalita a cena hledání")
    panels(traces,[("parameters","Parametry"),("nodes","FMA uzly"),("edges","Hrany včetně výstupů")],
           [("epoch","Epocha linie")],"graf-spn-struktura.svg","SPN · vývoj topologie")
    print(diagram())
    print(f"Verified {len(details)} saved checkpoints and {len(candidates)} candidate records")
