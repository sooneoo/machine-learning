# 005-BNN

BNN (*Bézier Neural Network*) porovná dva dopředné modely na klasifikaci
Iris. Referenční model přebíráme z `004-recursive-nn`. Druhý model
bude používat Bézierovy neurony.

[Česká specifikace](spec/specifikace-bnn.md) popisuje matematiku
neuronu, scénáře E02-A až E02-D a přejímací testy. Jde o návrh
k posouzení před zahájením implementace. Lokální soubor Iris je v
`.cache/data/iris.data`. Pokud chybí, postup pro získání původních dat
obsahuje [README experimentu 004](../004-recursive-nn/README.md).
