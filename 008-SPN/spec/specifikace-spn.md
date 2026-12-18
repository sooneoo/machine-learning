# 008-SPN · Structural Plasticity Network

| Údaj | Hodnota |
|---|---|
| Revize | 2 |
| Stav | Implementace a měření ověřeny, závěr k posouzení |
| Datum | 2026-12-18 |
| Reference | 007-FMA, main 67afc31 |
| Platforma | Linux x86-64, FP32 |

## Účel a rozsah

Ověřit automatický růst a zjednodušování jednoho průběžně trénovaného
FMA grafu pro Iris, jeho kvalitu a celkové náklady hledání. Graf je DAG,
trénování i výběr kandidátů používají výhradně interpret. Případná přímá
inference je samostatný krok po uzamčení grafu. Rekurence, routování, experti
a runtime kompilace patří mimo tento experiment.

## Teorie

FMA uzel počítá $y=ab+c$ a akumuluje pro příchozí gradient $g$ příspěvky

$$
\frac{\partial L}{\partial a}=gb,\qquad
\frac{\partial L}{\partial b}=ga,\qquad
\frac{\partial L}{\partial c}=g.
$$

Datový součin umožňuje nelinearitu. Sdílené operandy dostávají součet všech
příspěvků, v obráceném topologickém pořadí. Klasifikační rozhraní je
stabilní softmax a křížová entropie mimo graf. Hlavní start má dva posuny
a třetí logit 0. Doplňkový start je afinní klasifikátor se dvěma hlavami,
čtyřmi vstupy a deseti parametry. Třetí logit SPN zůstává nulový.

Nový signál $h$ lze připojit pomocí $y'=\alpha h+y$ s $\alpha=0$.
Po mutaci zůstává funkce pro konečné hodnoty numericky ekvivalentní.
Gradient $\frac{\partial L}{\partial\alpha}=gh$ aktivuje větev. Nový
signál se inicializuje nenulově, další nové parametry mohou mít na začátku
nulový gradient. Připojit lze také $h=FMA(u,v,c)$ včetně $u=v$.

$$
J=L_{\mathrm{val}}+\lambda_P P/P_0+\lambda_C C/C_0+
\lambda_M M/M_0.
$$

Parametry $P$, živé FMA uzly $C$ a logická paměť interpretu $M$ jsou
strukturální veličiny. Adam optimalizuje trénovací cross-entropy.
Z 007-FMA vychází $P_0=11$, $C_0=8$, $M_0=208$ B. Tento poslední údaj
zahrnuje výstupní prostor, parametry, konstantu, Fma_Graph, Fma_Plan,
uzly, plán a tři živé sloty. Při sestavení se účet reprodukuje z velikostí
skutečných struktur. Výchozí penalizace jsou 0,02 / 0,01 / 0,005.

## Architektura a provedení

```mermaid
flowchart LR
    B["Benchmark / runner"] --> D["Dataset"]
    B --> F["FF a statické FMA reference"]
    B --> S["SPN_Structure · mutace a výběr"]
    S --> O["SPN_Optimizer · Adam"]
    O --> N["SPN_Network · vlastněný DAG"]
    N --> I["FMA interpret · plán a gradient"]
    D --> O
    B --> H["HAL · čas a RSS"]
    S --> B
```

Skutečné 007-FMA má moduly `fma_network`, `fma_optimizer` a
`fma_prepare`, které přijímají husté 8bitové ID operandů a plán s
živými sloty. Převzaté algoritmy, Dataset, FF, FMA, HAL a generátor
statických referencí zachovají matematické chování. V SPN bude vlastněný
stav s trvalými ID uzlů a parametrů oddělený od husté reprezentace
připravené pouze po mutaci. Při vytvoření pohledu se překládají trvalé
identifikátory do kompaktních indexů Fma_Graph. Ukazatele pohledu se
odvozují z aktuálního vlastníka, aby po kopii neodkazovaly na původní stav.

| Varianta reprezentace | Náklady a rizika |
|---|---|
| Trvalá ID a předalokovaná hustá výpočetní kopie | Doporučený návrh. Překlad a kontrola po mutaci, v horké smyčce přímé indexy stávajícího interpretu. Vyšší rezervovaná paměť, snadná hodnotová kopie. |
| Stabilní indexy a neobsazené sloty přímo v interpretu | Menší překládací režie, mezery a kontrola živosti během vyhodnocení. Obtížnější měření skutečně živých výpočtů. |
| Dynamicky alokované uzly s ukazateli | Flexibilní růst, režie alokace a komplikovaný snapshot. Pro maximálně 64 uzlů není předem doložená výhoda. |

Navržený první přístup drží nejvýše 32 parametrů, 64 uzlů, 192 operandových
hran plus tři výstupní odkazy a hloubku 16. Uzly a parametry mají
monotónní stabilní identifikátory v rámci linie. Kandidáty lze identifikovat
checkpointem a pořadím návrhu i po zamítnutí. Terminály zahrnují vstupy
a konstanty 0, 1, −1. Validace odhalí neplatné odkazy, cykly a překročení
limitů, odstraní nedosažitelné uzly a nepoužité parametry. Kompaktní
plán zachová topologické pořadí i v případě změn pořadí fyzického pole.
Výpočetní API předpokládá validovaný plán a živé buffery.

Paměť $M$ používá účet 007-FMA pro hustý výpočetní pohled s živými
konstantami a sloty. Samostatně se eviduje rezervovaný vlastněný graf,
trvalé identifikátory, plány, gradienty, momenty, data a počet souběžných
kopií. Inference i trénování používají generický interpret. Pokud bude
proveden export, půjde o oddělený statický benchmark stejnou infrastrukturou
jako 007-FMA. Budoucí knihovna s generováním kódu pro C/CUDA, sdílenými
knihovnami a cache specializací může oddělit parametry od kódu a obnovovat
kód při změně topologie nebo backendu.

## Strukturální optimalizace

Lokální návrhy vybírají dostupné signály, operandová místa a výstupy
deterministickým RNG odděleným od míchání dat. Operace zahrnují přidání
vstupu nebo existujícího signálu, vložení FMA větve, přepojení, odstranění
uzlu nebo parametru, společné použití mezivýsledků, spojení parametrů,
jejich rozdělení a odstranění redundantních identit. Pro prořezávání a
spojení preferují slabé parametry nebo podobné hodnoty, část návrhů je
uniformní. Neplatný návrh nemění výchozí stav. Pro funkčně neutrální
mutace se kontrolují výstupy před dotrénováním. Ostatní mutace se porovnají
po dotrénování. Přesná algebraická redukce vyžaduje konečné mezivýsledky.

Adam používá pro každý parametr vlastní první a druhý moment a mocniny
beta pro bias korekci. Přeživší ID si zachová celý stav. Nový parametr
má nulu v momentech a obě mocniny 1. Při sloučení parametru se hodnota
inicializuje průměrem a momenty se resetují. Při rozdělení se kopíruje
hodnota a nová identita začíná s nulovými momenty. Kandidát se vždy
vytváří z téže hodnotové kopie stavu, včetně pořadí trénovacích vzorků.
Odmítnutý kandidát do přijaté linie nezapisuje.

```mermaid
flowchart TD
    A["Trénování přijaté linie"] --> B["Snapshot grafu, Adam a RNG dat"]
    B --> C["Kontrola a až 4 platné mutace"]
    C --> D["Stejné vzorky a aktualizace"]
    D --> E["Validace a výpočet J"]
    E --> F["Vyber vítěze nebo kontrolu"]
    F --> G{"Konec rozpočtu?"}
    G -->|Ne| A
    G -->|Ano| H["Uzamčení výběru a oddělený test"]
```

## Metodika a rozpočet

Iris 90/30/30, seed dělení 51, další splity 52 a 53. Seedy modelů
42–46, míchání 0xa6c172e34b592d08, dávka 16 s poslední 10, FP32 Adam
0,001, 1000 epoch přijaté linie. Benchmark zahřívá 128 vstupů, 24
průchodů na sérii, sedm měřených sérií jako 007-FMA. Kompilace
`-O2 -march=native`, instrukce a reálný hardware se zaznamenají.
Lokální cache 007-FMA ani archiv ZIP aktuálně nejsou dostupné, proto
se reference přeměří. Nejlepší statické architektury z 007-FMA se
identifikují podle generátoru, historická data budou použita jen v
rozsahu ověřitelných dostupných měření.

Přijatá linie má 25 intervalů po 40 epochách. Výchozí interval je
30 epoch běžného trénování a 10 epoch pro kontrolu i každý mutant.
Pro delší dotrénování je 0 + 40 epoch. Každý checkpoint má nejvýše
24 pokusů o návrh, nejvýše čtyři platné mutanty. Při plném využití
je cena hlavní série 2000 ekvivalentních epoch všech větví, delší
série 5000. Částečně dokončené neplatné trénování se účtuje podle
skutečně spotřebovaných vzorků a aktualizací. Přijetí vyžaduje
$J$ lepší o více než $10^{-5}$ vůči stejně dotrénované kontrole.
Náhodná kontrola vybírá uniformně mezi dokončenými přípustnými
kandidáty včetně kontroly, bez porovnání $J$ pro přijetí.
Její nejlepší checkpoint se vybere až z průběžné validace.

| Série | Start | Rozpočet parametrů | Penalizace |
|---|---|---:|---|
| Pouze růst, růst/prořezávání/přepojení, plná se sdílením | bias | 32 | výchozí |
| Plná bez penalizace, slabá, silná | bias | 32 | 0 / 0,25× / 4× |
| Náhodná kontrola | bias | 32 | výchozí |
| Plná, delší dotrénování | bias | 32 | výchozí |
| Plná, minima rozpočtů | bias | 4/8/12/16/24 | výchozí |
| Plná, afinní začátek | affine | 12/16/24/32 | výchozí |
| Redukce příznaků | bias | 32 | výchozí |

Hlavní výsledek hodnotí plný algoritmus při daném rozpočtu: průměrná
konečná validační přesnost alespoň 90 %, nejméně 4 z 5 seedů na prahu,
všechny přijaté cesty numericky platné a všechny čtyři vstupy mají cestu
do logitového kontrastu. Vedlejší prahy 85 % a 93 %. Redukované
grafy mají samostatné hodnocení, strukturální masku doplňuje empirická
citlivost kontrastů na validačních datech. Minima na checkpointech
se vyberou podle parametrů, následně FMA, paměti, validační ztráty a
deterministického pořadí. Konfigurace se vyberou pouze z validace.
Vybrané konkrétní grafy se znovu trénují pěti seedy se zamčenou
topologií v interpretu. Doplňkové splity opakují uzamčený postup
a stejné referenční architektury bez nového ladění. Test se otevře
po uzamčení výběru.

Reference zahrnují původní FFN 19, dvoulogitovou FFN 16, statický
FMA 11 (`learned-single-3-15`) a afinní FMA 10
(`affine-2-15`). Srovnání zahrne 1000 epoch, skutečný počet
aktualizací všech kandidátů a čas. Při každém časovém rozpočtu
se porovnávají dosažené validační checkpointy; rozdílná cena kroku
je součástí výsledku.

## Měření a přejímka

Výsledky patří do `.cache/linux_x86_64/results/`. Export obsahuje
environment, plán, runs, summary, training-trace, structure-trace,
mutation-candidates, search-cost, parameter-efficiency,
minimum-configurations, inference-latency, numerical-stability,
graph-statistics, ablation-results, selected-test, additional-splits
a znovu načitatelné grafy v graphs/initial, checkpoints a final.
Snapshot zahrne identifikátory, FP32 hodnoty a původ změny.
Každý pokus dostane identifikátor; evidence odliší platnost, přijetí,
druh mutace a náklady včetně času návrhu, kopírování a validace.
Měří se parametry, jejich použití, operace, hloubka, hrany, živé sloty,
citlivosti, logická a rezervovaná paměť, RSS, ztráty, přesnost a
latence včetně softmax. Samostatně se uvádějí NaN/Inf v kandidátech i
v přijaté linii.

Testy ověří FMA a FP64 centrální diference, topologii a cykly,
všechny strukturální operace, neutrální vložení a gradient,
úklid, identitu a stav Adam, deterministické opakování, načtení
snapshotu a úplnost účtů kandidátů. Podmíněný export statické inference
vyžaduje shodu logitů, pravděpodobností a tříd.

## Výsledky ověření

Sedm skupin jednotkových testů prošlo na Linuxu x86-64.
Převzaté kontroly FMA pokrývají předpřipravené grafy a numerickou
diferenci v FP64 včetně opakovaných operandů. Testy SPN ověřují
neutrální růst a gradient brány, bezpečné odmítnutí, stabilní
identitu a Adam, uložení a načtení, generování všech devíti
rodin lokálních mutací a počet vzorků i kroků neúplné dávky.
Přehrání plné série se seedem 42 reprodukovalo numerické výsledky
a 28 souborů grafů bajtově. Skript ověřil 2 625 uložených
checkpointů a 16 750 záznamů kandidátů, včetně kontrol.

Zdrojové soubory původních FF a FMA výpočtů jsou bajtově
shodné s 007-FMA. Rozšíření benchmarku umožňuje změnit délku
referenčního běhu a měří uplynulý čas ke každé epoše.
V SPN se čas do cílové přesnosti určuje s rozlišením
strukturálních checkpointů (40 epoch). V detailu kandidátů
se uvádí i cena lokálního dotrénování.

## Naměřené výsledky

Provedeno 270 trénovacích běhů napříč sériemi a splity, všechny
doběhly. V této sadě nedošlo k numerickému selhání kandidáta.
Z celkem 16 750 evidovaných pokusů včetně kontrol bylo 4 250
neplatných návrhů, 2 500 vybraných pokračování a 10 000
dokončených nevybraných kopií. Statistiky rozlišují kontrolní
pokračování a skutečnou mutaci.

![Kvalita a cílová funkce vzhledem k epoše, aktualizacím a času](graf-spn-uceni.svg)

![Vývoj počtu parametrů, uzlů a hran](graf-spn-struktura.svg)

### Výsledky strukturálního hledání

Průměry pěti seedů na splitu 51 po 1 000 epochách přijaté linie.

| Série | Validační přesnost | Parametry | FMA | Plná maska (z 5) |
|---|---:|---:|---:|---:|
| Pouze růst | 89,33 % | 12,0 | 15,0 | 5 |
| Růst a prořezávání | 88,00 % | 7,6 | 11,0 | 3 |
| Plná se sdílením | 78,67 % | 3,4 | 6,6 | 4 |
| Bez penalizace | 86,67 % | 9,6 | 17,6 | 3 |
| Slabá penalizace | 84,00 % | 6,0 | 12,8 | 4 |
| Silná penalizace | 71,33 % | 2,0 | 3,8 | 0 |
| Náhodné přijímání | 38,67 % | 1,8 | 3,4 | 0 |
| Delší dotrénování | 84,00 % | 4,0 | 9,4 | 3 |
| Povolená redukce vstupů | 87,33 % | 4,2 | 6,8 | 3 |
| Afinní start, limit 32 | 90,67 % | 4,8 | 9,0 | 3 |

Žádná série SPN z primárního rastru nesplnila všechna kritéria
robustního 90% výsledku. Pouze růst splnil robustní práh 85 %.
Plná konfigurace dosáhla při stejném celkovém počtu vzorků
výrazně vyšší validační přesnosti než náhodné přijímání.
Vyšší penalizace a kombinace prořezávání se sdílením vedly
k malým grafům, zároveň se projevila ztráta kvality. Dlouhé
dotrénování spotřebovalo 450 000 vzorků a 30 000 aktualizací
na seed, oproti 180 000 a 12 000 v základní sérii.
Změna délky sama problém robustnosti nevyřešila.

### Nejmenší konkrétní nalezený graf

Seed 44 při limitu čtyř parametrů vytvořil z minimálního
výchozího grafu následující dvouparametrový klasifikátor.
Výběr proběhl podle validace, s prioritou počtu parametrů,
FMA a ztráty. Počáteční graf obsahoval pouze dva nezávislé
parametry a nulový referenční logit.

```mermaid
flowchart LR
    B1["Bias 1"] --> L1["Logit 1"]
    B2["Bias 2"] --> L2["Logit 2"]
    Z["Konstanta 0"] --> L3["Logit 3"]
```

```mermaid
flowchart LR
    v0["Vstup x1"]
    v1["Vstup x2"]
    v2["Vstup x3"]
    v3["Vstup x4"]
    v1073741827["Parametr p3 = 1.638"]
    v1073741830["Parametr p6 = -1.683"]
    v2147483652["FMA 4"]
    v2147483655["FMA 7"]
    v2147483658["FMA 10"]
    v2147483660["FMA 12"]
    v2147483661["FMA 13"]
    v2147483663["FMA 15"]
    v3221225472["Konstanta 0"]
    v1073741827 -->|a| v2147483652
    v1 -->|b| v2147483652
    v3221225472 -->|c| v2147483652
    v1073741830 -->|a| v2147483655
    v0 -->|b| v2147483655
    v2147483652 -->|c| v2147483655
    v1073741830 -->|a| v2147483658
    v2 -->|b| v2147483658
    v2147483655 -->|c| v2147483658
    v1073741830 -->|a| v2147483660
    v3 -->|b| v2147483660
    v2147483658 -->|c| v2147483660
    v2147483660 -->|a| v2147483661
    v3 -->|b| v2147483661
    v1073741827 -->|c| v2147483661
    v1073741827 -->|a| v2147483663
    v2147483661 -->|b| v2147483663
    v3221225472 -->|c| v2147483663
    v2147483660 --> o0["Logit 1"]
    v2147483663 --> o1["Logit 2"]
    v3221225472 --> o2["Logit 3"]
```


Graf má šest FMA uzlů, dva sdílené parametry, jeden sdílený
mezivýsledek, jeden datový součin a nejvyšší možný stupeň
logitového polynomu 2. V příslušném souboru grafu odpovídají
dvěma parametrům ID p3 a p6. Označíme-li je $p$ a $q$, lze
v přesné aritmetice odvodit

$$
u=p x_2+q(x_1+x_3+x_4),\qquad
(l_1,l_2,l_3)=(u,p(ux_4+p),0).
$$

Toto je odvození skutečně vzniklého grafu. Implementace
vyhodnocuje jeho původních šest FMA v naplánovaném pořadí.
Nalezená struktura byla následně uzamčena a znovu trénována
od uložených inicializačních rozdělení s pěti seedy.
Validační přesnost byla 93,33 % u každého seedu a průměrná
testovací přesnost 93,33 %. U všech čtyř příznaků je cesta
do logitu. Jedná se o robustní trénovatelnost konkrétního
grafu vybraného z validace. Pravděpodobnost znovunalezení
stejné kvality algoritmem z bias-only startu z toho neplyne.

### Výpočetní a paměťové srovnání

Měřeno na Intel Core i7-3537U, GCC 16.2.1 s
`-O2 -march=native`. Aktuální procesor nepřekládá `fmaf`
na nativní FMA instrukci. Analýza strojového kódu nalezla
volání libm a žádnou nativní FMA. Naměřené časy jsou proto
nové reference na tomto stroji. Latence se uvádí jako
průměr mediánů pěti seedů pro klasifikační třídu.

| Model | Parametry | Validace | Test | Paměť inference | Latence |
|---|---:|---:|---:|---:|---:|
| FFN 3 logity | 19 | 90,00 % | 96,67 % | 96 B | 0,050 µs |
| FFN 2 logity | 16 | 90,00 % | 96,00 % | 180 B | 0,078 µs |
| FMA 11, interpret | 11 | 94,00 % | 96,67 % | 208 B | 0,099 µs |
| FMA 11, statický C | 11 | 94,00 % | 96,67 % | 124 B | 0,044 µs |
| Uzamčený SPN, interpret | 2 | 93,33 % | 93,33 % | 158 B | 0,084 µs |

Paměť je logický účet včetně popisu interpretu. Předalokovaný
SPN Network má 1 976 B a Optimizer 2 488 B včetně rezervy.
Celkové hledání drží několik úplných kandidátů a snapshotů
Datasetu. Velikost hlavních rezervovaných objektů je samostatně
vykázána v CSV spolu se špičkou RSS. U SPN byl měřen pouze
interpret. Volitelný statický export nalezené topologie
nebyl v této etapě proveden.

Hlavní SPN spotřeboval na seed 180 000 vzorků a 12 000
gradientních aktualizací, zatímco běžná reference s 1 000
epochami 90 000 vzorků a 6 000 aktualizací. Srovnání v CSV
zahrnuje nové běhy referencí při 12 000 aktualizacích,
a také poslední referenční checkpoint do skončení času
strukturního hledání. Dodatečná statická kontrola náhodně
vybrala čtyři přípustné existující FMA topologie na seed,
každou trénovala 500 epoch a až potom vybrala podle validace.
Tato kontrola má stejný celkový počet vzorků jako základní
SPN. Úplná historická data hledání 007-FMA nebyla k dispozici.

### Doplňková rozdělení

Uzamčený postup plné série na splitu 52 dosáhl průměrné
validace 94,00 % a na splitu 53 přesnosti 90,67 %. Plnou
strukturální masku splnily na každém z těchto splitů pouze
tři seedy z pěti. Výsledný algoritmus proto ani zde nesplnil
celé primární kritérium. Výkon všech čtyř vstupů a citlivost
logitů jsou dostupné v jednotlivých bězích.

## Závěr

*Stav závěru je návrh k odsouhlasení.*

Experiment ukázal, že lokální strukturální mutace mohou
vytvořit funkční nelineární klasifikátor z bias-only grafu
a přitom zachovávat parametry a stav Adam mezi přijatými
změnami. Konkrétní nalezená struktura s pouhými dvěma
parametry se ukázala trénovatelná v pěti nezávislých
inicializacích. Robustní nalezení plně vstupního grafu
s požadovanou kvalitou však při zvoleném algoritmu a
rozpočtu potvrzeno nebylo. Parametrická výhoda konkrétního
grafu se při interpretované inferenci nepromítla do
jednoznačné výhody rychlosti a celkové paměti vůči FFN
a přímému statickému FMA.

Další otázkou je vyhodnocování přínosu růstu při společném
přijímání strukturálních úprav. Krátká kandidátská optimalizace,
lokální rozhodování a tlak penalizace mohou zvýhodnit
odstranění zatím nedotrénované větve. Opakované hodnocení na
stejné malé validaci omezuje zobecnění. Případná změna pravidel
přijímání a specializace výpočetního backendu patří do
navazujících samostatných experimentů.

## Slovník pojmů

| Pojem | Význam |
|---|---|
| DAG | Orientovaný acyklický výpočetní graf. |
| FMA | Fúzovaný součin a součet se třemi operandy. |
| Trvalé ID | Identita hodnoty nezávislá na aktuální pozici hustého pole. |
| Živý slot | Dočasné místo pro hodnotu, jejíž výsledek bude ještě čten. |
| Snapshot | Úplný stav grafu, parametrů, optimizeru a datového pořadí. |
| Mutace | Lokální změna struktury, která se vyhodnotí proti kontrole. |
| Bias korekce | Oprava počátečního zkreslení momentů Adam podle stáří parametru. |
| RSS | Rezidentní paměť procesu včetně režie mimo samotný model. |
