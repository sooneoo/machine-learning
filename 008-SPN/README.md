# 008-SPN · Structural Plasticity Network

Automatický růst a optimalizace FMA grafu při klasifikaci Iris.
[Česká specifikace](spec/specifikace-spn.md).

## Sestavení, test a měření

Příkazy spouštějte z adresáře `008-SPN`.

```sh
mkdir -p .cache/data
cp ../004-recursive-nn/.cache/data/iris.data .cache/data/iris.data
make PLATFORM=linux_x86_64 build test
make PLATFORM=linux_x86_64 exec
python3 -B scripts/analyze.py .cache/linux_x86_64/results
```

Jeden runner vyhodnocuje statické reference i SPN. Výsledky vznikají
v `.cache/linux_x86_64/results/`. Archiv `008-SPN-vysledky.zip` obsahuje
CSV, úplné uložené topologie, surové logy a grafy měření.
