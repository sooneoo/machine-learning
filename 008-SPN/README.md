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

[Specifikace revize R1](spec/specifikace-spn-r1.md).

## Revize R1

R1 má samostatnou sestavovací cache a export. Běžné `make exec`
nadále reprodukuje baseline. R1 spustíte z adresáře projektu.

```sh
make PLATFORM=linux_x86_64 CACHE=.cache/linux_x86_64/r1 build test
FMA_CFLAGS="-O2 -march=native" python3 -B scripts/run-r1.py .cache/linux_x86_64/r1/release/spn .cache/data/iris.data .cache/linux_x86_64/r1/manifest.json .cache/linux_x86_64/r1/results-r1
python3 -B scripts/analyze-r1.py .cache/linux_x86_64/r1/results-r1 .cache/linux_x86_64/r1/release/spn .cache/data/iris.data
python3 -B scripts/archive-r1.py .cache/linux_x86_64/r1/results-r1
```

Archiv R1 vznikne v `008-SPN-R1-vysledky.zip`. Původní archiv
a výsledky baseline zůstávají dostupné.

[Specifikace revize R2](spec/specifikace-spn-r2.md).

## Revize R2

R2 používá samostatnou sestavovací cache. Čistá sestava slouží
k reprodukci R1 bez diagnostické režie R2.

```sh
make PLATFORM=linux_x86_64 CACHE=.cache/linux_x86_64/r2-clean build test
make PLATFORM=linux_x86_64 R2=1 CACHE=.cache/linux_x86_64/r2 build test
FMA_CFLAGS="-O2 -march=native -DSPN_R2" python3 -B scripts/run-r2.py .cache/linux_x86_64/r2/release/spn .cache/linux_x86_64/r2-clean/release/spn .cache/data/iris.data .cache/linux_x86_64/r2/manifest.json .cache/linux_x86_64/r2/results-r2
python3 -B scripts/analyze-r2.py .cache/linux_x86_64/r2/results-r2 .cache/linux_x86_64/r2/release/spn .cache/data/iris.data
python3 -B scripts/archive-r2.py .cache/linux_x86_64/r2/results-r2
```

Běhy mají vlastní CSV, snapshoty a logy v `.cache/linux_x86_64/r2/results-r2/`.
Výsledný archiv `008-SPN-R2-vysledky.zip` vznikne v kořeni projektu.
Pro post-hoc kontrolu jsou potřeba původní archivy baseline a R1.
