# 003-dense

Síť se dvěma vstupy, dvěma skrytými neurony a jedním výstupem trénuje
nad pravdivostní tabulkou XOR. [Specifikace](spec/specifikace-dense.md)
popisuje matematiku, architekturu a naměřené výsledky. `make exec`
spustí jediný běh vybraný hodnotou `experiment` v `main()`.
Pro párové srovnání použijte `LEAKY_RELU_ADAM_STUDY` (výchozí volba)
nebo `RELU_ADAM_STUDY`. Každá volba spustí 16 trénování ze shodných
inicializací se seedem 42, výstupní sigmoidou, BCE, Adamem,
`lr = 0.1f` a 1000 epochami. Původní běhy s `rand()` jsou dostupné
jako `RELU_ADAM` a `SIGMOID_ADAM`.

## Linux x86_64

Příkazy spouštějte z adresáře projektu.

~~~sh
make test
make exec
~~~

## Windows x86_64 s MinGW-w64

~~~powershell
mingw32-make PLATFORM=win32_x86_64 test
mingw32-make PLATFORM=win32_x86_64 exec
~~~
