# 004-recursive-nn · E01

Ablace sdílení parametrů čtyřkrokového jádra na úloze *pointer chasing*.
[Specifikace](spec/specifikace-recursive-nn.md) popisuje matematiku,
implementaci, ověření a výsledky.

Z adresáře projektu na Linuxu x86-64 spusťte:

```sh
make PLATFORM=linux_x86_64 build test
make PLATFORM=linux_x86_64 CACHE=.cache/linux_x86_64/k1 EXTRA_CPPFLAGS=-DNN_DEPTH=1 test
```

Krátký běh D07 pro ověření obou variant:

```sh
make exec ARGS='--epochs 6 --lr 0.001 --min-hops 0 --max-hops 16'
```

Příkazy pro plný experiment s 1 000 epochami:

```sh
make forward ARGS='--lr 0.0001'
make recursive ARGS='--lr 0.0001'
```

Rychlost učení lze přepnout na `--lr 0.001`. Rozsah přechodů přijímají
`--min-hops` a `--max-hops`. Stejné meze vyberou pevný počet přechodů.
Standardní výstup obsahuje průběžné a souhrnné řádky CSV. Cíle Make
ukládají vybrané mezistavy do `.cache/linux_x86_64/forward-trace.csv`
a `.cache/linux_x86_64/recursive-trace.csv`.
