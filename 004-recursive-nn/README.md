# 004-recursive-nn · E01 Iris

Srovnání dopředné sítě s nezávislými vrstvami a sítě se sdílenou vrstvou.
[Specifikace](spec/specifikace-recursive-nn.md) popisuje matematiku i výsledky.

Lokální vstup je původní soubor `iris.data` z
[UCI Iris](https://archive.ics.uci.edu/dataset/53/iris). Pokud v pracovní
kopii chybí, připravte ho jednorázově z adresáře projektu.

```sh
mkdir -p .cache/data
curl -fL https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data -o .cache/data/iris.data
printf '%s\n' '6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0  .cache/data/iris.data' | sha256sum --check
```

Sestavení, testy a běh na Linuxu x86-64 pak probíhají offline.

```sh
make PLATFORM=linux_x86_64 build test
make PLATFORM=linux_x86_64 CACHE=.cache/linux_x86_64/k1 EXTRA_CPPFLAGS=-DNN_DEPTH=1 test
make forward
make recursive
```

Výchozí trénování má 1 000 epoch, dávku 16 a rychlost učení 0,001.
Rozpočet lze upravit například pomocí
`make forward ARGS='--epochs 100 --batch 16 --lr 0.001'`.
Volba `--data PATH` určuje vstupní soubor. Testy používají výchozí cestu.
Pro změnu šířky a hloubky použijte `EXTRA_CPPFLAGS='-DNN_WIDTH=16 -DNN_DEPTH=4'`
se samostatným `CACHE` uvnitř `.cache/linux_x86_64/`.

Standardní výstup obsahuje konfiguraci, průběžné ztráty, měření a
výsledky v CSV. Cíle Make ukládají mezistavy do `.cache/linux_x86_64/`.

Úplný průzkum šířek 16 až 1 při hloubce 4, po pěti inicializacích
obou sítí, spustíte příkazem `bash scripts/sweep-iris-widths.sh`.
Souhrn `runs.csv` i jednotlivé průběhy jsou v
`.cache/linux_x86_64/iris-widths/`. Samostatný běh umožňuje nastavit
`--seed N` a vynechat hodnocení na testu pomocí `--validation-only`.

Průzkum hloubky rekurzivní sítě se šířkou 2 a 29 parametry spustíte
příkazem `bash scripts/sweep-iris-depths.sh`. Zkouší hloubky 1 až 64
po mocninách dvou. Souhrn `runs.csv` i jednotlivé průběhy
`k<hloubka>-recursive-s<seed>.csv` se ukládají do
`.cache/linux_x86_64/iris-depths/`.

Společnou změnu hloubky 1 až 64 a šířky 7 až 1 spustíte příkazem
`bash scripts/sweep-iris-depths.sh shrinking`. Souhrn `runs.csv`
a soubory `k<hloubka>-w<šířka>-recursive-s<seed>.csv` se ukládají do
`.cache/linux_x86_64/iris-depth-width/`.
