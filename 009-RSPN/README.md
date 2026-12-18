# 009-RSPN

Rekurentní strukturální plasticita FMA grafu pro Iris.

[Česká specifikace a výsledky](spec/specifikace-rspn.md)

Příkazy z adresáře projektu.

```sh
mkdir -p .cache/data
cp ../008-SPN/.cache/data/iris.data .cache/data/
make PLATFORM=linux_x86_64 build test
make PLATFORM=linux_x86_64 exec
python3 -B scripts/document-rspn.py .cache/linux_x86_64/results
python3 -B scripts/archive-rspn.py .cache/linux_x86_64/results
```

Pro párové měření je potřeba sestavený původní 008-SPN R2 a jeho archivy.
Runner používá režim AS pro DAG a T1, T2, T4, T8 pro rekurentní
varianty. Výsledky vznikají pod `.cache/linux_x86_64/results/`.
ZIP je v kořeni experimentu.
