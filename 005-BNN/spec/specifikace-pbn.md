# E02.1 · Čistá Bézierova neuronová síť

| Údaj | Hodnota |
|---|---|
| Projekt | `005-BNN` |
| Revize | 1 |
| Stav | Návrh k revizi před implementací |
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
tanh potřebné pro trénování. Navržené `PBN_Network` a
`PBN_Optimizer` převezmou tyto hranice. PBN ve stopě ukládá
preaktivace $z$. Optimalizátor vlastní gradienty a oba
momenty. Inference používá dočasné stavy bez trénovací stopy.
Dopředná, dávková a diagnostická rozhraní navážou na E02.
Přesné signatury zůstávají otevřené do schválení návrhu.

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
| Přímá Bernsteinova báze · navržena pro hlavní běhy | Při extrapolaci při velkém $\lvert z\rvert$ hrozí odečítání velkých členů. Testy ověří chybu v přiměřeném rozsahu. | Stejná polynomiální báze jako v historickém BN umožní měřit samostatně vliv odstranění tanh. Bez odvozených koeficientů v paměti modelu. |
| Mocninný tvar a Hornerovo schéma | Při převodu se mohou ztratit malé koeficienty. Při daleké extrapolaci může být chyba jiná než u přímé báze. | Tři násobení a tři sčítání po převodu. Převod za běhu stojí další operace. Předpočet by vyžadoval čtyři hodnoty FP32 na neuron a obnovu po každé aktualizaci. |

Doporučená přímá varianta poskytne srovnatelný skalární
výpočet na ověřované platformě Linux x86-64.
Hornerovo schéma se ověří numericky jako alternativní
reprezentace. Mocninné koeficienty se při tomto návrhu
počítají pro diagnostiku, jejich trvale uložená paměť je
0 B. Pokud se Horner použije v benchmarku, výsledky se
povedou odděleně od hlavního srovnání nebo se změří také
odpovídající hybridní varianta.

## Metodika měření

Existující rozdělení Iris je 90/30/30, se seedem 51
a se standardizací výlučně z trénovací množiny. E02 má
přesně 20 topologií ($K=4$, $d\in\{1,2,3,4,6,8,12,16\}$ a
$K\in\{0,1,2\}$, $d\in\{1,2,3,4\}$). Pro každou navrženou
variantu se zachová deterministické pořadí, seedy vah 42–46,
1 000 epoch, Adam s rychlostí 0,001, dávka 16 a FP32.
Pro běhy citlivosti se navrhují $(K,d)=(0,2),(2,2),(4,2)$.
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
oddělený test podle validační přesnosti a funkčních minim.
Při shodě rozhodne nižší počet parametrů. Vyhodnocení se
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

PBN ohlásí první neplatnou ztrátu, stav, gradient nebo
parametr s epochou, dávkou a příčinou. Běh se ukončí
bez náhrady parametrů. Četnost selhání se uvádí vedle
statistik dokončených běhů. Podrobná diagnostika při
přehrání zachytí maxima aktivací a preaktivací, normu a
maxima gradientů podle vrstev, hodnoty $c_j$ a $a_j$ a
rozsahy na trénovacích a validačních datech. Vzorkovaná
funkce a derivace použijí společnou mřížku E02 od −5 do 5
s krokem 0,25. Pro čistou síť je hranice extrapolace v této
mřížce přímo $z=0$ a $z=1$. Hybridní argument zůstává mezi
0 a 1 pro každou konečnou preaktivaci.

Výstupní adresář se navrhuje `.cache/linux_x86_64/e02.1/`.
Souhrny `runs.csv`, `summary.csv`, `minimum-configurations.csv`,
`parameter-efficiency.csv` a `training-trace.csv` doplní
`pbn-coefficients.csv`, `pbn-activations.csv`,
`pbn-trace.csv` a `numerical-stability.csv`.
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

## Výsledky

Provedena byla revize výchozí topologie, modulů, datových
podmínek a existujících exportů. E02.1 zatím nemá naměřené
výsledky.

## Závěr

Návrh je připraven k revizi. Vyhodnocení hypotéz následuje
po ověření implementace a měření.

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
