# E02.1 · Čistá Bézierova neuronová síť

| Údaj | Hodnota |
|---|---|
| Projekt | `005-BNN` |
| Revize | 3 |
| Datum | 2026-12-17 |
| Stav | Experiment uzavřen, závěr schválen |
| Referenční implementace E02 | `cdf9550` |

## Cíl a rozsah

E02.1 ověřuje, zda vážené součty a trénovatelné kubické polynomy
tvoří funkční a efektivní skryté neurony. Porovnává tři dopředné
architektury na Iris. Společný klasifikační výstup používá lineární
dekodér, stabilní softmax a křížovou entropii. Čistý neuron pracuje
na celém reálném oboru, bez saturace, ořezu a normalizace
preaktivace. Síť má pevnou topologii a používá Adam. Rekurence,
strukturální plasticita, adaptivní stupeň a dodatečná stabilizace
nepatří do této etapy.

| Hypotéza | Ověření a hranice závěru |
|---|---|
| H01 · Reprezentační schopnost pro Iris | Validační přesnost, ztráta a stabilita při různých šířkách a hloubkách. |
| H02 · Přínos odstranění tanh | Počet operací, vedle něj nový časový benchmark se stejnou topologií. |
| H03 · Kvalita vzhledem k rozpočtu | Minimum parametrů při společných cílech přesnosti, spotřeba paměti a latence. |
| H04 · Přínos kompozice polynomů | Teoretická horní mez stupně a vliv hloubky na přesnost, ztrátu a gradienty. |
| H05 · Stavební prvek dynamických grafů | Stabilita a měřené náklady poskytnou podklad. Dynamický graf se v E02.1 neověřuje. |

## Matematika

Neuron počítá preaktivaci $z_i=b_i+\sum_{j=1}^D w_{ji}x_j$. Tři varianty
se liší výstupem $h_i=f(z_i)$:

| Varianta | Výstup neuronu | Parametry neuronu pro $D$ vstupů |
|---|---|---:|
| FF | $\tanh(z)$ | $D+1$ |
| BN | $B_3((\tanh(z)+1)/2)$ | $D+5$ |
| PBN | $B_3(z)$ | $D+5$ |

Pro argument $s$ jsou bázové funkce
$\boldsymbol\beta(s)=((1-s)^3,3(1-s)^2s,3(1-s)s^2,s^3)$
a $B_3(s)=\sum_{j=0}^3 c_j\beta_j(s)$.
Každý aktivovaný neuron má vlastní čtyři koeficienty. Pro
$s\notin[0,1]$ báze umožňuje extrapolaci. Členy mohou rychle
růst a vzájemně se odečítat, zvlášť ve FP32. Kompozice $L$
kubických vrstev má stupeň nejvýše $3^L$. Zde $K$ počítá
vnitřní kroky a kodér je další aktivovaná vrstva, takže logity
PBN mají stupeň nejvýše $3^{K+1}$. Přímé vstupy z kodéru a
lineární dekodér tuto horní mez nezvyšují.

Ve skutečné topologii E02 je šířka $d$, počet vstupů 4
a počet tříd 3. Pro aktivaci $f$ platí po složkách

$$
h_0=f(W_ex+b_e),\qquad
h_{k+1}=f(W_kh_k+U_kh_0+b_k),\qquad
\ell=W_oh_K+b_o.
$$

Při $K=0$ přijímá dekodér přímo $h_0$. Husté části obsahují
$P_{\rm FF}=K(2d^2+d)+8d+3$ parametrů. BN a PBN mají
shodně dalších $4(K+1)d$ parametrů. Pro $K=4,d=16$ to
znamená 2 243 parametrů FF a 2 563 u každé Bézierovy sítě.

PBN začíná s $\mathbf c=(0,1/3,2/3,1)$, což v přesné
aritmetice dává $B_3(z)=z$ a $B'_3(z)=1$. Pro samostatný
test citlivosti se poslední člen sníží o $\varepsilon=0{,}01$,
takže vyjde $B_3(z)=z-\varepsilon z^3$. Obě inicializace
použijí stejné váhy a posuny jako FF a BN při daném seedu.
Počáteční logity PBN jsou při identitě afinní funkcí vstupu.
Přímé spoje neporuší afinitu. Velikost gradientu dále
ovlivňují váhy a součet příspěvků z různých cest.

Pro příchozí gradient $g_i=\frac{\partial L}{\partial h_i}$ platí
pro čistý neuron

$$
\frac{\partial L}{\partial c_{i,j}}=g_i\beta_j(z_i),\qquad
\delta_i=\frac{\partial L}{\partial z_i}=g_i B'_3(z_i),
$$

$$
B'_3(z)=3\big[(c_1-c_0)(1-z)^2+2(c_2-c_1)(1-z)z+
(c_3-c_2)z^2\big].
$$

V hybridní síti se $B'_3$ vyhodnotí pro $s=(\tanh(z)+1)/2$
a součin pro $\delta_i$ obsahuje ještě $(1-\tanh^2(z))/2$.
Gradienty vah a biasů PBN jsou
$\frac{\partial L}{\partial w_{ji}}=\delta_i x_j$ a
$\frac{\partial L}{\partial b_i}=\delta_i$. Vstup neuronu
dostane příspěvek $w_{ji}\delta_i$. Pro kodér se před aplikací
$B'_3(z_e)$ sečte příspěvek z $W_0$ a ze všech $U_k$:

$$
\frac{\partial L}{\partial h_0}=
W_0^\top\delta_1+\sum_{k=0}^{K-1}U_k^\top\delta_{k+1}.
$$

Při $K=0$ přichází gradient přímo z dekodéru. Stabilní ztráta
vychází z posunu logitů o jejich maximum. Její gradient podle
logitů je $\hat y-y$. Adam použije každý gradientový součet
dělený skutečnou velikostí dávky, včetně posledních 10 vzorků.

## Provedení a volba výpočetní reprezentace

Ve skutečném E02 jsou `FF_Network` a `B_Network` samostatné
moduly. Hybridní síť používá inicializátor vah FF, společné
husté operace a lineární dekodér. Ukládá aktivace a hodnoty
tanh potřebné pro trénování. `PBN_Network` a
`PBN_Optimizer` zachovávají tyto hranice. PBN ve stopě ukládá
preaktivace $z$. Optimalizátor vlastní gradienty a oba
momenty. Inference používá dočasné stavy bez trénovací stopy.
Volání `pbn_network_logits` poskytuje tři logity, volání
`pbn_network_trace` doplní všechny stavy a preaktivace.
`pbn_optimizer_backward` spotřebuje neprázdnou část epochy,
`pbn_optimizer_update` použije konečný dávkový gradient.
`pbn_optimizer_observe` zapisuje do paměti volajícího gradienty
a rozsahy při pevných parametrech. Model, aktivace a pracovní
prostory vlastní volající. Trénování ani inference nedělají
dynamickou alokaci.

```mermaid
flowchart LR
    Run["Spouštěč E02.1"] --> Data["Dataset · dělení a pořadí Iris"]
    Run --> HAL["HAL · čas a špička RSS"]
    Data --> FF["FF_Network · FF_Optimizer"]
    Data --> BN["B_Network · B_Optimizer"]
    Data --> PBN["PBN_Network · PBN_Optimizer"]
    FF --> Run
    BN --> Run
    PBN -->|Logity, aktivace a stav běhu| Run
    Run --> Csv["CSV a diagnostika E02.1"]
```

| Varianta výpočtu | Přesnost a riziko | Výkon a paměť |
|---|---|---|
| Přímá Bernsteinova báze · hlavní běhy | Při extrapolaci při velkém $\lvert z\rvert$ hrozí odečítání velkých členů. Testy ověří chybu v přiměřeném rozsahu. | Stejná polynomiální báze jako v historickém BN umožní měřit samostatně vliv odstranění tanh. Bez odvozených koeficientů v paměti modelu. |
| Mocninný tvar a Hornerovo schéma | Při převodu se mohou ztratit malé koeficienty. Při daleké extrapolaci může být chyba jiná než u přímé báze. | Tři násobení a tři sčítání po převodu. Převod za běhu stojí další operace. Předpočet by vyžadoval čtyři hodnoty FP32 na neuron a obnovu po každé aktualizaci. |

Hlavní výpočet používá přímou bázi v FP32. Horner se ověřuje
v jednotkovém testu. Mocninné koeficienty se dopočítávají
pro export a trvale zabírají 0 B. Na neuron vychází v C
dopředná aktivace PBN na 12 násobení a 4 sčítání či odčítání,
oproti 13 a 5 plus jednomu volání `tanhf` u BN. Zpětný
výpočet aktivace a příspěvků jejích koeficientů používá
21 násobení a 11 sčítání či odčítání v PBN, oproti 26 a 14
v BN. Husté MAC, softmax, křížová entropie a Adam se účtují
odděleně.

## Metodika měření

Existující rozdělení Iris je 90/30/30, se seedem 51
a se standardizací výlučně z trénovací množiny. E02 má
přesně 20 topologií ($K=4$, $d\in\{1,2,3,4,6,8,12,16\}$ a
$K\in\{0,1,2\}$, $d\in\{1,2,3,4\}$). Pro každou navrženou
variantu se zachová deterministické pořadí, seedy vah 42–46,
1 000 epoch, Adam s rychlostí 0,001, dávka 16 a FP32.
Běhy citlivosti používají $(K,d)=(0,2),(2,2),(4,2)$.
Pro identitu se použije výsledek ze základní sady. Mírně
nelineární inicializace přidá 15 běhů vedených odděleně.

| Scénář | Vyhodnocení |
|---|---|
| A · Shodná topologie | 100 hlavních běhů PBN, párovaných se 100 FF a 100 BN. Reference se znovu změří kvůli časům a jejich numerická kvalita se zkontroluje vůči E02. |
| B · Stejný rozpočet | Přímé párování PBN a BN. K oběma se připojí nejbližší FF podle počtu parametrů metodou E02. Uvádí se skutečný rozdíl parametrů. |
| C · Funkční minima | Prahy 80, 85, 90, 92 a 93 %. Pro každou architekturu poslední epocha a checkpoint s nejnižší validační ztrátou. Kandidát minima musí dokončit všech pět seedů. |
| D · Hloubka | Srovnání aktivací, gradientů, ztrát a četnosti selhání z běhů A. |
| E · Inicializace | Identita versus $z-0{,}01z^3$ při stejných vahách, vzorcích a optimalizaci. Výsledky tvoří vlastní skupinu. |

U každého modelu a checkpointu se předem určí výběr pro
oddělený test nejpřesnější validační konfigurace a minima
pro průměrných 90 % v obou režimech. Při shodě rozhodne
nižší počet parametrů. Vyhodnocení se
provede nad vybranými konfiguracemi a všemi jejich seedy.

Kvalita a výkon se vykazují odděleně. Zůstávají epochové
ztráty, přesnosti a mezery mezi trénováním a validací, čas
a počet vzorků do prvního prahu. Analytické počty operací
v neuronech rozliší MAC, skalární násobení, sčítání,
odčítání, dělení a volání tanh a polynomu. Softmax, ztráta a
Adam se vykazují zvlášť. Čistý čas trénování vynechá validaci
a podrobnou diagnostiku. Pro opakovanou inferenci zůstane
zahřátí a měřené série E02. Paměť se vykáže odděleně pro
parametry, gradienty, momenty, trénovací stopy, pracovní a
odvozená data a špičku RSS procesu.

PBN ohlásí první neplatný numerický stav s epochou, dávkou
a fází, ve které ho zaznamenala. Dávka 0 označuje validaci
po epoše. Kontroly stavu, gradientu, parametrů a momentů PBN
patří do čistého trénovacího času. Četnost selhání se uvádí
vedle statistik dokončených běhů. Diagnostické přehrání
zaznamená inicializaci a potom stav každých 100 epoch.
Pro všechny tři sítě sleduje
na trénovacích a validačních datech maxima aktivací a
preaktivací a normu a maximum absolutní hodnoty průměrného
gradientu parametrů po vrstvách. Export PBN doplňuje
koeficienty $c_j$, $a_j$ a pozorované rozsahy neuronů. Vzorkovaná
funkce a derivace použijí společnou mřížku E02 od −5 do 5
s krokem 0,25. Pro čistou síť je hranice extrapolace v této
mřížce přímo $z=0$ a $z=1$. Hybridní argument zůstává mezi
0 a 1 pro každou konečnou preaktivaci.

Výstupní adresář je `.cache/linux_x86_64/e02.1/`.
Souhrny `runs.csv`, `summary.csv`, `minimum-configurations.csv`,
`parameter-efficiency.csv` a `training-trace.csv` doplní
`pbn-coefficients.csv`, `pbn-activations.csv`,
`pbn-trace.csv` a `numerical-stability.csv`. Samostatné
přehledy `initialization-sensitivity.csv` a `selected-test.csv`
obsahují citlivost na inicializaci a oddělený test.
Každý běh nese identifikátor varianty, konfigurace, inicializace
a seedu. Agregace zahrnuje průměr, medián, minimum, maximum,
výběrovou směrodatnou odchylku a počty dokončených a selhaných
běhů. Dosavadní výstupy E02 zůstanou v jejich adresáři.

## Přijímací ověření

| Test | Podmínka |
|---|---|
| T01–T02 | Identita, konstanta, kvadratická a kubická funkce a jejich derivace uvnitř i mimo interval. |
| T03 a T06 | Centrální diference s nezávislou referencí FP64 pro parametry a vstupy, včetně vícevrstvé sítě a všech přímých cest do kodéru. |
| T04 | Přímá báze a Hornerův tvar v reprezentativním rozsahu. Zaznamenat absolutní i relativní toleranci a naměřenou odchylku. |
| T05 | Aktualizace vah, biasů a čtyř koeficientů Adamem včetně neúplné dávky. |
| T07 | Shodné počty parametrů PBN a BN při stejné topologii. |
| T08 | Záměrný neplatný numerický stav a správně zaznamenaný důvod i okamžik selhání. |
| T09 | Opakovatelné numerické výstupy při shodném seedu. |
| T10 | Zdrojová shoda původních modulů a kontrola nových referenčních běhů proti E02. |

## Ověření implementace

Na Linuxu x86-64 prošly jednotkové testy pro všech 20 topologií
včetně $K=0$. Přímý a Hornerův výpočet včetně derivace
souhlasily v testovacích bodech v rozmezí $[-5,5]$ při
kombinované toleranci $2\cdot10^{-5}+2\cdot10^{-6}|r|$ pro
referenční hodnotu $r$. Nezávislé centrální diference v FP64
použily krok $10^{-4}$ a toleranci
$2\cdot10^{-4}+8\cdot10^{-4}|r|$. Test prověřil všechny
parametry a vstupy PBN v každém sestavení. Největší absolutní
odchylka byla $1{,}40\cdot10^{-3}$ pro $K=4,d=8$, v toleranci
vzhledem k velikosti referenčního gradientu. Pro $K=4,d=16$
bylo maximum $5{,}11\cdot10^{-5}$. Výchozí testy a krátký
diagnostický běh PBN prošly také ASan a UBSan s vypnutou
detekcí úniků.

Při záměrně extrémní rychlosti učení skončil testovací běh
s neplatným parametrem nebo momentem v první dávce první
epochy. Tento test je vedený odděleně od výsledků.
U všech 315 diagnostických přehrání se reprodukoval
zaznamenaný numerický průběh a u selhání také dávka či fáze
validace a příčina. Všech 200 nových referenčních běhů FF a
BN reprodukovalo epochové křivky a metriky kvality E02 v
přesnosti CSV. Zdrojové moduly referenčních sítí a dat zůstaly
shodné s verzí uvedenou v záhlaví.

## Naměřené výsledky

Dohromady proběhlo 200 referenčních měření, 100 hlavních běhů
PBN a 15 běhů PBN s mírně nelineární inicializací. Oddělený
test obsahoval dalších 45 běhů devíti konfigurací. Pět seedů
používá stejné rozdělení Iris, takže měří citlivost na
inicializaci na jednom rozdělení.

![Trénovací a validační křivky E02.1](graf-e021-prubehy.svg)

V grafu odpovídá každá křivka mediánu pěti párovaných seedů.
Křivka končí, pokud už pro danou epochu chybí některý seed.
Plné CSV zachovává i průběhy běhů, které později selhaly.

### Kvalita a funkční minimum

Každá buňka uvádí parametry po poslední epoše a pro checkpoint
s nejnižší validační ztrátou. V závorce je počet seedů z pěti,
které samy splnily práh. Všechny uvedené konfigurace dokončily
všech pět běhů.

| Průměrná validační přesnost | FF · poslední / min. ztráta | BN · poslední / min. ztráta | PBN · poslední / min. ztráta |
|---|---|---|---|
| 80 % a 85 % | 11 (4) / 11 (4) | 15 (4) / 15 (4) | 15 (5) / 15 (5) |
| 90 % | 19 (5) / 19 (5) | 27 (4) / 45 (5) | 15 (5) / 15 (5) |
| 92 % | 69 (3) / 29 (2) | 39 (3) / 105 (2) | 22 (3) / 15 (2) |
| 93 % | Nedosaženo | Nedosaženo | Nedosaženo |

U cíle 90 % je minimum PBN kodér šířky 1 bez vnitřní
vrstvy ($K=0,d=1$). Dosáhl validační přesnosti 90,67 %
na konci a 92,00 % při nejnižší ztrátě. Konečná minima
všech tří sítí dosáhla na odděleném testu stejné průměrné
přesnosti 96,67 %. Testovací ztráty byly 0,08217 (FF),
0,11444 (BN) a 0,10346 (PBN). U PBN měl checkpoint z minima
validační ztráty testovací přesnost 95,33 % a ztrátu 0,09972.

### Výpočet a paměť

Měřeno postupně v párovaném pořadí na Intel Core i7-3537U,
Linux x86-64, GCC 16.2.1 s `-O2`. V tabulce pro $K=4,d=16$
je latence průměr z mediánů měřených sérií pro jednotlivé
seedy. Čas trénování je průměr pěti úplných běhů a u PBN
zahrnuje kontroly konečnosti. Počet parametrů BN a PBN je
shodný. Algoritmická trénovací paměť zahrnuje i rezervované
místo pro validační checkpoint. Špička RSS zahrnuje celý
proces a je samostatně v CSV.

| Metrika při $K=4,d=16$ | FF | BN | PBN |
|---|---:|---:|---:|
| Parametry | 2 243 | 2 563 | 2 563 |
| Dopředné MAC | 2 160 | 2 160 | 2 160 |
| Volání tanh při inferenci | 80 | 80 | 0 |
| Čistý čas trénování | 0,693 s | 0,873 s | 1,077 s |
| Latence inference | 1,737 µs | 4,161 µs | 1,308 µs |
| Model a pracovní prostor inference | 9 188 B | 10 468 B | 10 468 B |
| Algoritmická paměť trénování | 52 976 B | 58 416 B | 58 416 B |
| Konečná validační přesnost | 91,33 % | 91,33 % | 85,33 % |
| Konečná validační ztráta | 0,57438 | 0,59062 | 829,35 |
| Nejnižší validační ztráta | 0,17423 | 0,17568 | 0,22080 |

![Validační přesnost a latence podle počtu parametrů](graf-e021-efektivita.svg)

Při porovnatelné kvalitě na prahu 90 % využila PBN pro model
a pracovní prostor inference 88 B oproti 108 B u FF a 140 B
u BN. U těchto nejmenších konfigurací jsou časy inference
blízko sebe (0,122 µs PBN, 0,119 µs FF, 0,099 µs BN).
Výsledek nedokládá časovou výhodu PBN při srovnatelné kvalitě.
Časové hodnoty platí pro tento běh a tento hardware.

### Stabilita a inicializace

V hlavní sadě selhalo 10 ze 40 běhů PBN při $K=4$, první
selhání nastalo v 37. epoše. Všech 60 hlavních běhů PBN
s $Kle 2$ skončilo s konečnými hodnotami. V osmi případech
bylo první selhání zaznamenáno u parametrů či momentů po
aktualizaci, jednou při trénovacím průchodu nebo výpočtu
jeho ztráty a jednou při validaci. U $K=4,d=16$ dokončilo
trénování všech pět seedů, ale průměr maxima absolutní skryté
aktivace přes diagnostické checkpointy dosáhl $1{,}84\cdot10^{20}$.
Dokončení bez NaN či Inf tedy může doprovázet vysoká ztráta
a extrémní citlivost extrapolace.

![Maxima PBN a normy gradientů podle hloubky](graf-e021-stabilita.svg)

Mírná kubická inicializace zachovala průměrnou konečnou
validaci 89,33 % při $(K,d)=(0,2)$. Při $(2,2)$ dosáhla
85,33 % oproti 91,33 % s identitou. Při $(4,2)$ dokončily u
obou inicializací tři seedy z pěti. Jejich průměrné konečné
přesnosti byly 75,56 % pro mírnou kubiku a 54,44 % pro
identitu. Tyto dva průměry popisují pouze dokončené běhy.

## Závěr

Čistý neuron je pro Iris použitelný v malé síti (H01).
Odstranění tanh snižuje analytické náklady aktivace a při
stejné široké topologii se projevilo nižší latencí vůči BN
na měřeném počítači (H02). Nejmenší spolehlivě dokončená
PBN pro průměrných 90 % je menší než obě reference, zatímco
časová výhoda při této kvalitě se neprokázala (H03).
Teoretická kapacita kompozice roste s hloubkou, ale tato
měření ukazují, že se při větší hloubce může hůře promítnout
do dosažené přesnosti i do stability (H04). Vhodnost PBN
pro dynamický neuronový graf zůstává otevřená (H05).

PBN je konkrétním příkladem obecného popisu
$\hat y=f(x,w)$, kde $x$ jsou vstupy a $w$ zahrnuje synaptické
váhy, biasy i koeficienty polynomů. Skládání parametrizovaných
funkcí umožňuje popsat architekturu, její trénování a náklady
ve společném matematickém rámci. Na Iris přinesla tato volba
model s 15 parametry, který u všech pěti seedů dosáhl alespoň
90 % validační přesnosti. Při hloubce 4 však selhalo 10 ze
40 hlavních běhů PBN. Reprezentační schopnost a stabilita
trénování tak vyžadují vlastní ověření.

[Společný závěr E02](specifikace-bnn.md#závěr) popisuje možnosti
navazující teorie. Naměřená minima platí v testovaném rastru
na jednom rozdělení Iris a jednom měřeném počítači.

## Slovník pojmů

| Pojem | Význam v E02.1 |
|---|---|
| Preaktivace | Vážený součet a bias, který PBN předává přímo polynomu. |
| Bernsteinova báze | Čtyři kubické funkce argumentu, jejichž váhy tvoří trénovatelné koeficienty neuronu. |
| Extrapolace | Vyhodnocení čistého polynomu mimo interval od 0 do 1. |
| Hornerovo schéma | Vyhodnocení mocninného tvaru kubiky pomocí vnořeného násobení. |
| Checkpoint | Váhy z vybrané epochy. Pro srovnání se používá poslední epocha nebo nejnižší validační ztráta. |
| MAC | Násobení a přičtení součinu do akumulátoru ve vážené vrstvě. |
| RSS | Rezidentní paměť procesu včetně režie běhového prostředí. |
