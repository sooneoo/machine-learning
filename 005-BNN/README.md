# 005-BNN · Bézier Neural Network

Experiment E02 porovnává konvenční dopřednou síť a dopřednou síť
s trénovatelnými kubickými Bézierovými aktivacemi na klasifikaci Iris.
[Česká specifikace s výsledky a grafy](spec/specifikace-bnn.md).
[Návrh rozšíření E02.1 o čistý Bézierův neuron](spec/specifikace-pbn.md).

## Sestavení a spuštění

Ověřená platforma je `linux_x86_64`. Příkazy spusťte z adresáře
`005-BNN`. Pokud chybí lokální soubor Iris, lze převzít stejný soubor
z E01 nebo jej jednorázově stáhnout z UCI.

```sh
mkdir -p .cache/data
cp ../004-recursive-nn/.cache/data/iris.data .cache/data/iris.data
# Pokud kopie z E01 není dostupná
# curl -fL https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data -o .cache/data/iris.data

make PLATFORM=linux_x86_64 build test
make exec ARGS="--epochs 1000 --seed 42"
.cache/linux_x86_64/release/bezier_nn --bezier --batch 16 --lr 0.001
```

`make exec` spustí FF a BNN v oddělených procesech kvůli měření špičky
paměti. Spustitelný soubor přijímá `--forward` nebo `--bezier`.
Volby `--coefficients`, `--activations` a `--diagnostic-interval`
řídí diagnostiku BNN. Volba `--test-selected` vyhodnotí také testovací
množinu a je určena pro konfigurace vybrané podle validace.
Šířka a hloubka se nastavují při kompilaci s oddělenou cestou sestavení.

```sh
make CACHE=.cache/linux_x86_64/k0-d2 EXTRA_CPPFLAGS="-DNN_DEPTH=0 -DNN_WIDTH=2" build test
```

## Opakování experimentu

```sh
python3 scripts/run-e02.py
python3 scripts/plot-e02.py
```

První příkaz provede jednotkové testy, kompletní sadu běhů, oddělenou
diagnostiku a test vybraných konfigurací. CSV ukládá do
`005-BNN/.cache/linux_x86_64/e02/` vzhledem ke kořeni repozitáře.
Souhrny obsahují `runs.csv` a `summary.csv`, průběhy
`training-trace.csv`, rozpočty `parameter-efficiency.csv`, minima
`minimum-configurations.csv` a vybrané výsledky `selected-test.csv`.
Druhý příkaz obnoví grafy ze změřených CSV.
