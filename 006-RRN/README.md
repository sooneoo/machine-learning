# 006-RRN · Recursive Routing Network

Experiment porovnal dynamicky řízenou rekurenci afinní sítě s pevnou
rekurencí a referenční dopřednou sítí z 005-BNN na klasifikaci Iris.
Je uzavřen jako funkční řešení bez průkazné algoritmické nebo
paměťové výhody oproti konvenční dopředné síti.

[Česká specifikace, výsledky a grafy](spec/specifikace-rrn.md)

[Minimální parametrický rozpočet, výsledky a grafy](spec/specifikace-rrn-rozpocet.md)

## Sestavení, test a měření

Z adresáře `006-RRN` na `linux_x86_64` spusťte:

```sh
make PLATFORM=linux_x86_64 build test
mkdir -p .cache/data
curl -fsSL https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data -o .cache/data/iris.data
make PLATFORM=linux_x86_64 exec
```

Místo stažení lze zadat již dostupný původní soubor Iris pomocí
`make exec DATA=/cesta/k/iris.data`. `make exec` spustí 150 běhů
v samostatných procesech a uloží CSV do `.cache/linux_x86_64/results/`.
Pro jednotlivý běh příkaz `.cache/linux_x86_64/release/rrn --list`
vypíše indexy konfigurací a `rrn --run INDEX SEED [iris.data]` vypíše
měření vybrané konfigurace.

Grafy a kontrolu shody původního FFN lze obnovit z naměřených CSV:

```sh
python3 scripts/plot-results.py .cache/linux_x86_64/results spec
python3 scripts/verify-reference.py .cache/linux_x86_64/results .cache/data/iris.data
```

Navazující měření rozpočtu používá stejný sestavený runner. Po
validačním průzkumu přehraje vybrané konfigurace pro oddělený test.

```sh
python3 -B scripts/run-budget.py .cache/linux_x86_64/release/rrn .cache/data/iris.data .cache/linux_x86_64/budget-results
python3 -B scripts/plot-budget.py .cache/linux_x86_64/budget-results spec
```
