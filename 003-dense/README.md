# 003-dense

Síť se dvěma vstupy, dvěma skrytými neurony a jedním výstupem trénuje
nad pravdivostní tabulkou XOR. [Specifikace](spec/specifikace-dense.md)
popisuje matematiku, architekturu a naměřené výsledky. Cíl
`compare-depth` srovnává modely s jednou a dvěma skrytými vrstvami
při použití sigmoidy a BCE. Cíl `compare-adam` srovnává aktualizaci
Adamem a dávkovým gradientním sestupem pro jednu skrytou vrstvu.

## Linux x86_64

Příkazy spouštějte z adresáře projektu.

~~~sh
make test
make exec
make compare-depth
make compare-adam
~~~

## Windows x86_64 s MinGW-w64

~~~powershell
mingw32-make PLATFORM=win32_x86_64 test
mingw32-make PLATFORM=win32_x86_64 exec
mingw32-make PLATFORM=win32_x86_64 compare-depth
mingw32-make PLATFORM=win32_x86_64 compare-adam
~~~
