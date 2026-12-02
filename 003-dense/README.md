# 003-dense

Síť se dvěma vstupy, dvěma skrytými neurony a jedním výstupem trénuje
nad pravdivostní tabulkou XOR. [Specifikace](spec/specifikace-dense.md)
popisuje matematiku, architekturu a naměřené výsledky. `make exec`
spustí všechny čtyři běhy volané z `main()`. Po původním běhu s ReLU
následují dvě sigmoidální varianty s dávkovým gradientním sestupem
a sigmoidální varianta s Adamem.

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
