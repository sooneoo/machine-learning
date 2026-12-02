# 003-dense

Síť se dvěma vstupy, dvěma skrytými neurony a jedním výstupem trénuje
nad pravdivostní tabulkou XOR. [Specifikace](spec/specifikace-dense.md)
popisuje matematiku, architekturu a naměřené výsledky. `make exec`
spustí jediný běh vybraný hodnotou `experiment` v `main()`.
Pro srovnání Adamu zvolte `RELU_ADAM` (výchozí volba) nebo
`SIGMOID_ADAM`. Obě varianty používají výstupní sigmoidu, BCE,
seed 42, `lr = 0.1f` a 1000 epoch.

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
