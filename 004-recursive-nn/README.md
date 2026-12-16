# 004-recursive-nn

Srovnání dopředné neuronové sítě a sítě se sdílenou rekurzivní vrstvou
na úloze *pointer chasing*. [Specifikace](spec/specifikace-recursive-nn.md)
popisuje matematiku, architekturu, podmínky a výsledky.

Z adresáře projektu na Linuxu x86-64 spusťte následující příkazy.

```sh
make PLATFORM=linux_x86_64 build test
make PLATFORM=linux_x86_64 forward
make PLATFORM=linux_x86_64 recursive
```

`make exec` spustí obě varianty postupně. Cíle vypisují výsledky na
standardní výstup a zapisují mezistavy vybraných validačních záznamů do
`.cache/linux_x86_64/forward-trace.csv` a
`.cache/linux_x86_64/recursive-trace.csv`.

Průměrná trénovací ztráta se vypíše hned po každé epoše, i při
přesměrování výstupu do souboru. Konečné vyhodnocení následuje po
trénování. Počet epoch určuje `EPOCHS` v `src/main.c`.
