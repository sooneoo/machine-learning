# 007-FMA · Statické grafy FMA

Klasifikace Iris a porovnání parametrických rozpočtů statických
grafů FMA, afinních kontrol a původní FFN z 006-RRN.
Experiment je uzavřen, afinní reprezentace neuronu pomocí FMA
a grafová reprezentace sítě byly ověřeny jako funkční.

[Česká specifikace](spec/specifikace-fma.md)

## Sestavení, test a měření

Příkazy spouštějte z adresáře `007-FMA`. Pro měření se používá
původní `iris.data` ze stejného zdroje jako v 006-RRN.

```sh
mkdir -p .cache/data
cp ../006-RRN/.cache/data/iris.data .cache/data/iris.data
# Pokud soubor není dostupný v předchozí cache
# curl -fsSL https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data -o .cache/data/iris.data
make PLATFORM=linux_x86_64 build test
make PLATFORM=linux_x86_64 exec
python3 -B scripts/verify-results.py .cache/linux_x86_64/results
python3 -B scripts/plot.py .cache/linux_x86_64/results spec
```

Jediný runner vypíše plán pomocí `.cache/linux_x86_64/release/fma --list`.
Každý běh proběhne v samostatném procesu. Výstupy včetně všech
topologií a nastavení jsou v `.cache/linux_x86_64/results/`. Výchozí
sestavení používá `-march=native` společně pro FMA a FFN. Pro
přenositelné sestavení použijte samostatnou cache a prázdné
`NATIVE_FLAGS`.

```sh
make PLATFORM=linux_x86_64 CACHE=.cache/linux_x86_64/portable NATIVE_FLAGS= build test
```
