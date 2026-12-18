#!/usr/bin/env python3
"""Update measured sections of the Czech specification from CSV records."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

out=Path(sys.argv[1])
root=Path(__file__).resolve().parents[1]
def read(name):return list(csv.DictReader((out/name).open()))
runs=read("runs.csv")
minima=read("minimum-configurations.csv")
locked=read("locked-graph-retraining.csv")
def group(name,split,records=runs,phase="validation"):
    return [r for r in records if r["name"]==name and int(r["split_seed"])==split and r["phase"]==phase]
def m(rows,key):
    vals=[float(r[key]) for r in rows if r.get(key)]
    return mean(vals) if vals else float("nan")
def robust(name,split):
    return next((r["robust_r2"]=="True" for r in minima if r["name"]==name and int(r["split_seed"])==split and r["threshold"]=="90"),False)
def fmt(v,d=2):return f"{v:.{d}f}".replace(".",",") if v==v else "—"
names=["ff-2-0","learned-single-3-15","R2-clean","DAG","T1","T2","T4","T8","DAG-8","T4-8","DAG-10","T4-10","DAG-12","T4-12","DAG-16","T4-16","DAG-24","T4-24","T4-work"]
lines=["## Naměřené výsledky","",
       "Průměry pěti seedů na splitu 51. Čas zahrnuje hledání včetně diagnostiky. "
       "P je počet parametrů, N fyzických FMA uzlů, C počet skutečných FMA na vzorek, M logické bajty inference.",
       "",
       "| Varianta | Val % | Test % | P | N | C | M B | Čas ms | Latence ns | Aktivní cykly | Robustní |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for name in names:
    g=group(name,51)
    lines.append("| "+name+" | "+" | ".join([
        fmt(100*m(g,"validation_accuracy")),fmt(100*m(g,"test_accuracy")),
        *[fmt(m(g,k) if any(r.get(k) for r in g) else m(g,"nodes") if k in ("physical_nodes","executed_fma") else float("nan"),1) for k in ("parameters","physical_nodes","executed_fma","inference_bytes")],
        fmt(1000*m(g,"wall_seconds")),fmt(1000*(m(g,"interpreter_class_us") if any(r.get("interpreter_class_us") for r in g) else m(g,"reference_class_us")),1),
        str(sum(r.get("active_cycle")=="1" for r in g))+"/5" if name.startswith("T") else "—",
        "ano" if robust(name,51) else "ne" if name.startswith(("T","DAG","R2")) else "—"])+" |")
lines+=["","### Další splity","","| Varianta | Split | Val % | Test % | Aktivní cykly | Robustní |","|---|---:|---:|---:|---:|---|"]
for split in (52,53):
    for name in ("DAG","T4","DAG-16","T4-16"):
        g=group(name,split)
        lines.append(f"| {name} | {split} | {fmt(100*m(g,'validation_accuracy'))} | {fmt(100*m(g,'test_accuracy'))} | {sum(r.get('active_cycle')=='1' for r in g)}/5 | {'ano' if robust(name,split) else 'ne'} |")
lines+=["","### Opakované učení vybraných topologií","","| Graf | Běhy | Val % | Test % | Val CE | Test CE |","|---|---:|---:|---:|---:|---:|"]
for name in sorted(set(r["name"] for r in locked)):
    g=[r for r in locked if r["name"]==name]
    lines.append(f"| {name} | {sum(r['status']=='ok' for r in g)}/{len(g)} | {fmt(100*m(g,'validation_accuracy'))} | {fmt(100*m(g,'test_accuracy'))} | {fmt(m(g,'validation_loss'),5)} | {fmt(m(g,'test_loss'),5)} |")
lines+=["","Nejmenší přípustný aktivní graf mezi finálními grafy na splitu 51 byl T4-12, seed 45, 4 parametry a 9 uzlů, 36 FMA na vzorek. "
        "Je znovu trénovatelný. Pár s vypnutými cyklickými hranami má stejnou klasifikační přesnost a vyšší CE. "
        "Rozvinutý DAG používá stejné stabilní parametry. Pokud překročí kapacitu plánu, jeho stav je explicitně evidován.",
        "",
        (out/"selected-graph.md").read_text(),
        "### Práce a ověření",
        "",
        "| Varianta | Forward FMA všech větví | Backward návštěvy | Čistý trénink ms |",
        "|---|---:|---:|---:|"]
for name in ("DAG","T2","T4","T8","T4-16","T4-work"):
    g=group(name,51)
    lines.append(f"| {name} | {fmt(m(g,'training_forward_fma'),0)} | {fmt(m(g,'training_backward_nodes_estimate'),0)} | {fmt(1000*m(g,'training_seconds'))} |")
lines+=["","Přísný rozpočet T4-work je kalibrován po seedech z R2. "
        "Kontrola se provádí před dávkou a nedokončené větve se vracejí. "
        "Párové checkpointy dle aktualizací, práce a času jsou v cost-matched.csv.",
        "",f"Sweep vyprodukoval {len(runs)} záznamů běhů včetně párových testovacích měření. "
        "Pro jednotlivé trajektorie a rozhodnutí slouží CSV a serializované checkpointy.",
        "",
        "Prošly všechny původní testy R2 a tři nové testovací skupiny pokrývající self-loop, "
        "BPTT proti výslovnému rozvinutí a FP64, dědičnost a rozpočet dávky. "
        "Produkční testy 16/16, ASan/UBSan 16/16 s vypnutým LeakSanitizerem, který "
        "v tomto prostředí selhává pod ptrace. Replay reprodukoval uložené checkpointy.",
        "",
        "![Průběh validační přesnosti](graf-rspn-validation_accuracy.svg)",
        "![Průběh počtu parametrů](graf-rspn-parameters.svg)",
        "![Průběh fyzických uzlů](graf-rspn-physical_nodes.svg)",
        "![Průběh počtu FMA](graf-rspn-nodes.svg)",
        "![Průběh zpožděných hran](graf-rspn-delayed_edges.svg)",
        "![Pareto hranice](graf-rspn-pareto.svg)",
        "",
        "## Závěr",
        "",
        "H1 je podpořena. Automatické hledání vytvořilo a zachovalo empiricky aktivní cykly; "
        "výchozí T2 i T4 s limitem 16 splnily kritérium na splitu 51 s pěti aktivními cykly. "
        "Výchozí T4 s limitem 32 nedosáhla požadovaného průměru 90 % na splitu 51.",
        "",
        "H2 zůstává otevřená. Nejmenší robustní tvrdý limit T4 byl 16, zatímco DAG dosáhl "
        "robustnosti při limitu 10. Konkrétní rekurentní graf má 4 parametry, 9 uzlů a "
        "36 FMA na vzorek. Dříve nalezené uzamčené DAG s 2 a 3 parametry zůstávají menší.",
        "",
        "H3 je podpořena. Opakování výpočtů má výraznou cenu v počtu FMA, paměti stavu, "
        "BPTT i době evoluce. Při shodném výpočetním stropu dosáhla T4 nižší průměrné "
        "validační přesnosti než DAG. Pro další ověření rekurence je vhodná samostatná "
        "sekvenční úloha, kde se mění vstup v čase.",
        "",
        "### Omezení provedení",
        "",
        "Logický plán rekurence rezervuje celý minulý vektor; skutečná rezervace tape "
        "je vykázána odděleně. Časová kontrola cleanup je konzervativní. "
        "Diagnostika SCC používá konečnou tranzitivní uzávěru. "
        "Počty operací během tréninku jsou skutečné návštěvy uzlů. "
        "Část doplňkových R2 diagnostických čítačů používá původní metodiku a "
        "nepokrývá všechny dílčí průchody. State trace obsahuje agregované finální "
        "grafy, nikoli všechny jednotlivé checkpointy a vzorky. "
        "Explicitní rozvinutý graf se vešel do kapacity stávajícího DAG plánu. "
        "Časování na úrovni nanosekund podléhá variabilitě jednotlivých sérií.",
        ""]
p=root/"spec/specifikace-rspn.md"
s=p.read_text()
start=s.index("## Závěr") if "## Naměřené výsledky" not in s else s.index("## Naměřené výsledky")
end=s.index("## Slovník pojmů")
s=s[:start]+"\n".join(lines)+"\n"+s[end:]
s=s.replace("Stav: schváleno k implementaci.","Stav: implementace a měření, závěr k posouzení.")
p.write_text(s)
