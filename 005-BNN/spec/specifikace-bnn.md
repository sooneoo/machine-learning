# E02 · Bézier Neural Network

| Údaj | Hodnota |
|---|---|
| Projekt | `005-BNN` |
| Revize | 4 |
| Datum | 2026-12-17 |
| Stav | Experiment uzavřen, závěr schválen |
| Výchozí stav reference E01 | `22f20d9` |

## Cíl a rozsah

E02 porovná reprezentační, parametrickou, paměťovou a výpočetní
efektivitu konvenční dopředné sítě a sítě s kubickými Bézierovými
neurony. Obě sítě řeší klasifikaci Iris se stejnými daty a párovanou
inicializací. E01 zůstává uzavřený, včetně zdrojových souborů a výsledků.
E02 má pevnou dopřednou topologii a Adam. Rekurence, strukturální
plasticita, změna stupně polynomu, pozornost, MoE, automatické
routování či ladění hyperparametrů a dodatečná regularizace nejsou
součástí experimentu.

| Hypotéza | Jak ji budeme posuzovat |
|---|---|
| H01 · Vyšší reprezentační schopnost neuronu | Matematická inkluze pevných aktivací a příklad nové skalární funkce. Experiment A prověří přínos v síti na Iris. |
| H02 · Podobná nebo lepší přesnost při menším modelu | Experimenty B a D porovnají parametrické rozpočty a minimum mezi testovanými konfiguracemi. |
| H03 · Možnost menší šířky nebo hloubky | Experiment C porovná šířky a hloubky při pevné kvalitě. |
| H04 · Vliv na rychlost učení a generalizaci | Porovnáme křivky ztrát, okamžik dosažení cíle, rozdíl mezi trénováním a validací a vybrané testovací výsledky. |
| H05 · Kompenzace dražšího neuronu menší sítí | Při srovnatelné kvalitě zohledníme všechny operace, latenci, propustnost a paměť. |

Ani jedna hypotéza není předem potvrzena. Teoretické vyjádření jedné
funkce samo neprokazuje, že ji optimalizátor najde nebo že pomůže na Iris.

## Data a převzatá reference

Iris má čtyři reálné atributy v centimetrech a tři druhy reprezentované
one-hot vektorem. Lokální soubor `.cache/data/iris.data` je bajtově
shodný se souborem E01. [Zdroj dat a rozdělení v E01](../../004-recursive-nn/spec/specifikace-recursive-nn.md#úloha-a-data).

`Dataset` již byl převzat beze změny. Referenční vstup z E01 má
90 trénovacích, 30 validačních a 30 testovacích vzorků. Rozdělení
používá seed 51 a epochové promíchání nezávislý stream se seedem
`0xa6c172e34b592d08`. Průměry a populační směrodatné odchylky se
určují z trénovací množiny. Výsledný převod se použije na všechny
části. Při odpovídajících bězích mají modely shodné pořadí vzorků.
Testovací část je vyhrazena pro předem vybrané konfigurace
a checkpointy.

Skutečný zdroj E01 používá kodér, $K$ vnitřních hustých vrstev se
dvěma vstupy a lineární dekodér. Kodér vytváří neměnný stav $h_0$.
Každá další vrstva dostává předchozí stav i $h_0$. Každý krok má
samostatná $W_k,U_k,b_k$.

$$
\begin{aligned}
a_0&=W_e\mathbf{x}+b_e, &h_0&=\phi(a_0),\\
a_{k+1}&=W_kh_k+U_kh_0+b_k, &h_{k+1}&=\phi(a_{k+1}),
  \qquad k=0,\ldots,K-1,\\
z&=W_oh_K+b_o,& \hat y_i&=\frac{\exp(z_i)}{\sum_j\exp(z_j)}.
\end{aligned}
$$

$\phi$ působí po složkách. Referenční síť používá $\phi=\tanh$.
BNN ji nahradí Bézierovou aktivací v kodéru a všech vnitřních
vrstvách. Dekodér je v obou případech lineární a ztráta se
počítá pouze z posledního výstupu. Pro $K=0$ dekodér čte přímo $h_0$.

Pro vstupní rozměr 4, vnitřní šířku $d$ a tři logity mají oba
modely $4d+2Kd^2+3d$ synaptických vah a $(K+1)d+3$ biasů.
Bézierovy koeficienty jsou ve vlastní sadě pro všech $(K+1)d$
aktivovaných neuronů. Výstupní logity vlastní Bézierovy koeficienty
nemají.

$$
\begin{aligned}
P_{\mathrm{FF}}(d,K)&=K(2d^2+d)+8d+3,\\
P_{\mathrm{BNN}}(d,K)&=P_{\mathrm{FF}}(d,K)+4(K+1)d.
\end{aligned}
$$

Pro $d=16,K=4$ vychází 2 243 a 2 563 parametrů. Pro $d=1,K=0$
vychází 11 a 15 parametrů. Skutečné počty polí ověří T07.

## Bézierův neuron

Preaktivace $a=b+\sum_{j=1}^{D}w_jx_j$ je stejná jako v referenci.
Pro $D$ vstupů má konvenční neuron $D+1$ parametrů a Bézierův
neuron $D+5$. Definujme $q=\tanh(a)$, $t=(q+1)/2$ a $u=1-t$.
Kubická aktivace používá nezávislé skalární koeficienty
$c_0,\ldots,c_3$ pro každý neuron.

$$
\begin{aligned}
B_n(t)&=\sum_{j=0}^{n}c_j\binom{n}{j}(1-t)^{n-j}t^j,\\
\boldsymbol{\beta}(t)&=(u^3,3u^2t,3ut^2,t^3),\\
h&=B_3(t)=\boldsymbol{\beta}(t)\cdot\mathbf c.
\end{aligned}
$$

V referenční inicializaci jsou $c_j=-1+2j/3$. Součet složek
$\boldsymbol{\beta}$ je jedna a jejich vážený součet s indexy
$j$ je $3t$. Proto $B_3(t)=2t-1$ a $h=q$. Váhy a biasy obou
sítí musí při stejném $d,K$ a seedu vzniknout ve stejném pořadí
náhodných tahů. Inicializace $\mathbf c$ probíhá přímo podle vzorce.
Matematická shoda připouští zaokrouhlovací odchylku v FP32.

Konkrétní důsledek H01 na úrovni jednotlivého neuronu poskytne
volba $\mathbf c=(0,1,1,0)$. Potom $h=3t(1-t)$, což je při
nenulové váze pro jednorozměrný vstup nemonotónní. Tanh afinního
výrazu v jedné proměnné je vždy monotónní nebo konstantní.
Tento příklad se týká funkcí jednoho neuronu. Praktický přínos
je předmětem trénovacích běhů. Koeficienty zůstanou v E02 volné.

## Ztráta a zpětný průchod

Pro správný index třídy $y$ a $m=\max_i z_i$ používáme stabilní
kategorickou křížovou entropii.

$$
 L=(m-z_y)+\ln\sum_i\exp(z_i-m),\qquad
 \delta_o=\frac{\partial L}{\partial z}=\hat{\mathbf y}-\mathbf e_y.
$$

Označme $g=\frac{\partial L}{\partial h}$ příchozí skalární gradient
do Bézierovy aktivace. Řetězové pravidlo dává následující vztahy.

$$
\begin{aligned}
\frac{\partial L}{\partial c_j}&=g\,\beta_j(t),\\
B_3'(t)&=3[(c_1-c_0)u^2+2(c_2-c_1)ut+(c_3-c_2)t^2],\\
\frac{\partial t}{\partial a}&=\frac{1-q^2}{2},&
\delta=\frac{\partial L}{\partial a}&=g\,B_3'(t)\frac{1-q^2}{2},\\
\frac{\partial L}{\partial w_j}&=\delta x_j,&
\frac{\partial L}{\partial b}&=\delta,&
\frac{\partial L}{\partial x_j}&=w_j\delta.
\end{aligned}
$$

Dekodér vytvoří $g_K=W_o^\top\delta_o$, gradienty vah
$\delta_oh_K^\top$ a biasu $\delta_o$. Při návratu přes vrstvu $k$
se z $g_{k+1}$ určí vektor $\delta_{k+1}$ podle typu aktivace.
Příspěvky do vah jsou $\delta_{k+1}h_k^\top$ a
$\delta_{k+1}h_0^\top$, příspěvek do biasu je $\delta_{k+1}$.
Řetězec předává $g_k=W_k^\top\delta_{k+1}$. Do derivace aktivace
kodéru vstupuje součet přímých a řetězcových příspěvků.

$$
\frac{\partial L}{\partial h_0}
 =g_0+\sum_{k=0}^{K-1}U_k^\top\delta_{k+1}.
$$

Při $K>0$ přispívají v prvním kroku $W_0$ i $U_0$. Při $K=0$
je součet prázdný a $g_0=W_o^\top\delta_o$. Koeficienty kodéru
dostávají gradient ze všech těchto cest. Při výchozích
koeficientech je $B_3'(t)=2$, takže odpovídající gradienty vah
a biasů jsou matematicky shodné s referencí.

## Optimalizace

Stejný bias-korigovaný Adam aktualizuje váhy, biasy i všechny
koeficienty. Gradient dávky se vydělí skutečným počtem jejích
vzorků. V jedné epoše tedy proběhne pět dávek po 16 a jedna
dávka s 10 vzorky. Na začátku jsou momenty nulové. Pro gradient
dávky $g_r$ a skalární parametr $\theta$ platí následující aktualizace.

$$
\begin{aligned}
m_r&=\beta_1m_{r-1}+(1-\beta_1)g_r,\\
v_r&=\beta_2v_{r-1}+(1-\beta_2)g_r^2,\\
\theta_r&=\theta_{r-1}-
\alpha\frac{m_r/(1-\beta_1^r)}
{\sqrt{v_r/(1-\beta_2^r)}+\varepsilon}.
\end{aligned}
$$

Přebíráme $\beta_1=0{,}9$, $\beta_2=0{,}999$ a $\varepsilon=10^{-8}$.
Každý skalár má vlastní gradient a oba momenty. Stejná rychlost
učení platí i pro $\mathbf c$. Zmrazení koeficientů je kontrolní
režim pro test ekvivalence, hlavní průzkum je trénuje.

## Architektura programu a návrh provedení

| Modul | Odpovědnost a hranice |
|---|---|
| `Dataset` | Převzaté načítání, rozdělení, normalizace a pořadí Iris. Vlastní vzorky a zpřístupňuje je trénovacím smyčkám. |
| `FF_Network`, `FF_Optimizer` | Referenční výpočet a Adam z E01. Kopie v E02 podporuje nulovou hloubku a volitelný záznam preaktivací. Vnitřní afinní krok sdílí funkci s BNN. |
| `B_Network` | Samostatný dopředný výpočet s vlastním modelem, maticemi a koeficienty. |
| `B_Optimizer` | Vlastní model, gradienty a momenty. Explicitní zpětný výpočet a aktualizace všech parametrů. |
| HAL | Převzatý monotónní čas a čtení špičky procesu na `linux_x86_64`. |
| `main.c` | Volba varianty, konfigurace, párované trénování, měření a export. |

```mermaid
flowchart LR
    Run["Spouštěč · konfigurace a měření"] --> Data["Dataset · stejná data a pořadí"]
    Run --> HAL["HAL · čas a rezidentní paměť"]
    Data --> FO["FF_Optimizer"]
    Data --> BO["B_Optimizer"]
    FO -->|Vlastní a aktualizuje| F["FF_Network"]
    BO -->|Vlastní a aktualizuje| B["B_Network"]
    F -->|Logity a mezistavy| Run
    B -->|Logity, mezistavy a koeficienty| Run
```

Jeden spustitelný program bude vybírat variantu přepínačem v
`main()`. Předpoklady výpočetních funkcí jsou platný inicializovaný
model, platné vstupní a pracovní buffery a konečné hodnoty.
Horké smyčky pracují s FP32 a pevnými maticemi po řádcích. Součty
statistik mohou zůstat v FP64 jako v E01. Implementace zachovává
vnořené vlastnictví modelu ve svém optimalizátoru.

E01 počítá všechny husté vrstvy ve FP32. Používá samostatné pole
stavu kodéru, dva střídavé pracovní stavy pro inferenci a ukládá
aktivace a logity pro zpětný průchod. Pro BNN je třeba uložit ještě
$q$, protože obecně nelze rekonstruovat $q$ z $h$. Běžná inference
nemusí uchovávat trénovací stopu. Preaktivace se ukládají do diagnostiky
pouze v režimu záznamu. Referenční export E01 obsahuje stavy po
aktivaci a logity. Kopie E02 zachycuje také preaktivace.

`FF_Network` z E01 používá pole délky `NN_STEPS`, takže sestavení
s nulovou hloubkou není platná varianta ISO C. Implementace E02
podmíněně vynechává vnitřní pole a související smyčky při $K=0$.
Tím se v modelu ani v jeho odhadu paměti nevytvoří zástupná
vrstva. Chování pro $K>0$ bylo porovnáno s E01.

### Volba výpočtu kubiky v FP32

| Přístup | Kvalita a náklady | Použití |
|---|---|---|
| Přímá Bernsteinova báze | Použije $t,u,t^2,u^2$ a čtyři bázové funkce. Stejné členy se dají využít pro analytické gradienty. Chybu zaokrouhlení změříme v T01 a T03. | Použitá skalární implementace. Bázové funkce lze dopočíst ze stopy, bez ukládání čtyř dalších hodnot na neuron. |
| De Casteljau | Vyhodnotí křivku ve třech úrovních lineární interpolace. Má více závislých mezivýsledků. Přínos v přesnosti nebo rychlosti by vyžadoval měření na stejných datech. | Alternativa k výchozímu výpočtu. |
| Hornerovo schéma | Může zkrátit vyhodnocení po převodu na mocninnou bázi. Převod se musí obnovit po aktualizaci a při odečítání koeficientů může měnit zaokrouhlení. | Možné pozdější měření proti přímé bázi. |

Implementace používá přímou bázi a při zpětném průchodu ji
dopočítává z uloženého $q$. Dopředný výpočet zahrnuje po jednom
`tanhf` 13 násobení a 5 sčítání či odčítání
na sestavení $t,u$, báze a výsledku. Zpětný výpočet aktivace
BNN včetně akumulace příspěvku koeficientů používá 26 násobení
a 14 sčítání či odčítání na neuron oproti 2 a 1 pro FF.
Účty popisují výrazy v C. Čas zahrnuje i knihovní funkce
a Adamovy aktualizace.

## Konfigurace a párování

Výchozí rozpočet je 1 000 epoch, dávka 16, Adam s rychlostí
učení 0,001, FP32 a seedy vah 42–46. E01 používá stejné
výchozí hodnoty. Šířka $d$, hloubka $K$ a parametry běhu se
konfigurují. Obě varianty dokončí plánovaný počet epoch.
Nejlepší checkpoint je vedlejší výsledek, nikoli podmínka
předčasného ukončení.

| Scénář | Konfigurace a výběr |
|---|---|
| E02-A | $K=4$ a $d\in\{1,2,3,4,6,8,12,16\}$ pro oba modely. |
| E02-B | Páry podle nejmenšího absolutního rozdílu skutečných parametrů. Pro každou konfiguraci BNN se z A nebo C vybírá kandidát FF ze stejné sjednocené množiny. Při shodě rozhodne stejná hloubka, potom menší počet parametrů a nakonec menší $K$ a $d$. Uvede se absolutní i relativní rozdíl. Párování nepoužívá dosaženou přesnost. |
| E02-C | $K\in\{0,1,2,4\}$ a $d\in\{1,2,3,4\}$ pro oba modely. |
| E02-D | Pro každou síť samostatně vybrat nejmenší testovaný model, jehož průměrná validační přesnost dosáhne 80, 85, 90 nebo 93 %. Pro každý práh uvést počet úspěšných seedů a případné nedosažení. |

Sjednocení A a C dává 20 topologií na architekturu a 200
hlavních trénovacích běhů před případnými opakováními. B a D
použijí tyto výsledky. Pořadí v D určuje počet
parametrů, vyšší průměrná validační přesnost a nakonec menší
hloubka a šířka. Kritéria po poslední epoše a podle nejlepšího
checkpointu jsou uvedena odděleně. Nejlepší checkpoint v D
znamená váhy s nejnižší validační ztrátou pro daný seed. Maximum validační přesnosti
a minimum validační ztráty zaznamenáme samostatně. Při shodě
se zaznamená první epocha dané hodnoty.

Konfigurace s neplatným během zůstane ve výstupu včetně důvodu.
Výběr minim D požaduje všech pět platných běhů. Statistiky
platných numerických hodnot uvádějí počet hodnot a vedle něj
počet selhání, aby platné výsledky nenahrazovaly neúspěšné.
Výběr konfigurací i checkpointů skončí před prvním použitím
testovací množiny. Iris už byl použit v E01, takže testovací
výsledek E02 nemá povahu nového nezávislého potvrzení.

## Měření a diagnostika

| Oblast | Měření |
|---|---|
| Kvalita | Křížová entropie a přesnost trénování, validace a vybraného testu. Nejnižší validační ztráta a nejvyšší validační přesnost s epochami, konečné hodnoty a rozdíly train–validace pro shodný checkpoint. |
| Parametry | Počty neuronů podle vrstev, váhy, biasy, Bézierovy koeficienty, celkové parametry a bajty FP32. |
| Paměť | Model, pracovní prostor a stav inference, gradienty, Adam a trénovací stopy. Celkový algoritmický prostor sečíst bez dvojího započítání. Procesní špičku RSS hlásit samostatně. |
| Výpočet | Synaptické MAC, skalární násobení a sčítání nebo odčítání navíc, volání `tanhf` a vyhodnocení polynomu. Rozlišit dopředný průchod, gradienty a čas Adamovy aktualizace. |
| Výkon | Čistý čas trénování a vzorky za sekundu, průměrná a mediánová latence inference a její propustnost. Vyřadit validaci, diagnostiku a export z čistého času. |
| Průběh učení | Ztráty podle epoch, vzorků a čistého času. První dosažení každého z validačních prahů z D s epochou, vzorky a časem. Nedosažená hodnota je prázdná, s příznakem nedosažení. |

Přebíráme metodiku E01 s 128 předem zakódovanými vstupy,
24 průchody sadou na sérii, jedním zahřátím a sedmi měřenými
sériemi. Propustnost se odvozuje z mediánu. Trénovací objekt
zaniká před měřením inference, kde zůstává jen výsledný model.
Časové výsledky níže platí pro Intel Core i7-3537U, Linux
x86-64, GCC 16.2.1 a optimalizaci `-O2`. V rámci každé
topologie a seedu běžely oba modely postupně a pořadí se střídalo. Časy trénování zahrnou dopředný
výpočet, všechny gradienty BNN a Adamovo zpracování koeficientů.

Diagnostika dopředného průchodu používá stejné reprezentativní
validační řádky v obou sítích. Uloží vstup, očekávanou třídu,
preaktivace, aktivace, mezistavy, logity, softmax, predikci a
ztrátu. BNN přidá $t$ a $\mathbf c$. Mezistavy lze dekódovat
stejným dekodérem jako v E01, ale tyto predikce se označí jako
diagnostické. Dekodér se učí pouze z konečného stavu.

Pro každý Bézierův neuron se před trénováním, po něm a
v nastavitelných intervalech zaznamená vrstva, index, epocha,
$\mathbf c$, gradienty koeficientů, rozsahy preaktivace a
aktivace, průměr absolutního gradientu a saturace transformace
tanh. Diagnostika běží samostatným reprodukovatelným přehráním
a na trénovacích datech s pevnými vahami počítá průměrné
gradienty koeficientů i průměrnou absolutní hodnotu příchozího
gradientu $g$. Výchozí interval je 100 epoch. Pro saturaci se počítá podíl $|q|\geq0{,}99$.
Diagnostika neaktualizuje model. Vzorkovaná aktivace obsahuje
$z$, $t(z)$, $B(t(z))$ a $\frac{\partial h}{\partial z}$ na společné
mřížce od −5 do 5 s krokem 0,25 a pozorovaný rozsah preaktivací.
Mřížka se exportuje při inicializaci a po poslední epoše. Tvar křivky
sám neprokazuje funkční specializaci neuronu.

### Výstupní soubory

| Soubor | Obsah |
|---|---|
| `runs.csv` | Konfigurace, seed, stav běhu, metriky a checkpointy. |
| `summary.csv` | Průměr, medián, minimum, maximum, výběrová směrodatná odchylka a počty platných, úspěšných a neúspěšných běhů. |
| `training-trace.csv` | Epochy, počty vzorků, trénovací a validační ztráta a přesnost, kumulativní čistý čas. |
| `forward-trace.csv`, `bezier-trace.csv` | Diagnostické průchody odpovídajících vzorků. |
| `bezier-coefficients.csv`, `bezier-activations.csv` | Hodnoty a gradienty koeficientů a vzorkované aktivační funkce. |
| `parameter-efficiency.csv` | Páry rozpočtů včetně rozdílů v počtu parametrů. |
| `minimum-configurations.csv` | Minima pro stanovené prahy a počty seedů. |
| `selected-test.csv` | Výsledky sjednoceného výběru konfigurací pro oddělený test. |

Záznamy jednotlivých běhů obsahují architekturu, konfiguraci a seed.
Výstupy jsou v `.cache/linux_x86_64/e02/` pod kořenem projektu.
Souhrny agregují seedy, párování používá výhradně skutečné počty
parametrů a úspěšnost minim se odvozuje z validace.

## Přijímací ověření

| Test | Podmínka |
|---|---|
| T01 | Po inicializaci Bézierova aktivace odpovídá tanh pro kladné, záporné, nulové a velké argumenty. |
| T02 | Inicializované sítě dávají shodné aktivace, logity, pravděpodobnosti a ztrátu včetně $K=0$. |
| T03 | Centrální diference ověří gradienty vah, biasů, koeficientů, vstupních aktivací a celé sítě včetně přímých cest z kodéru. |
| T04 | Při počátečních koeficientech souhlasí gradienty odpovídajících vah a biasů. |
| T05 | Se zmrazenými koeficienty se obě sítě chovají ekvivalentně v krátkém párovém trénování. |
| T06 | Adam aktualizuje koeficienty s nenulovým gradientem a použije skutečnou velikost poslední dávky. |
| T07 | Počty modelových parametrů, gradientů a obou momentů souhlasí s očekáváním i při nulové hloubce. |
| T08 | Neplatné NaN a Inf způsobí zdokumentované selhání a nezmizí ze statistiky. |
| T09 | Stejná konfigurace a seed reprodukují numerické výstupy; časy jsou vyňaty. |
| T10 | Data, normalizace, rozdělení a pořadí vzorků odpovídají E01. |

## Výsledky ověření

Jednotkové testy prošly pro všech 20 topologií. T03 použil
FP64 s nezávislým de Casteljauovým vyhodnocením, centrální
diferenci s krokem $10^{-4}$ a toleranci
$2cdot10^{-6}+2cdot10^{-4}|g_{mathrm{ref}}|$.
Maximální odchylka pro $K=4,d=16$ byla $1{,}95cdot10^{-7}$
a pro $K=0,d=1$ byla $3{,}07cdot10^{-7}$. Kontrola zahrnovala
všechny parametry a čtyři reálné vstupy. Zmrazení koeficientů
uchovalo shodu při kontrolním trénování. Po uvolnění koeficientů
Adam ověřeně aktualizoval jejich hodnoty i při neúplné dávce.

T09 potvrdil shodu zaznamenaných průběhů a metrik kvality mezi
100 primárními běhy BNN a jejich diagnostickým přehráním.
U všech 35 vybraných testovacích přehrání souhlasily závěrečné
a checkpointové validační a trénovací metriky. Pro T10 se
bajtově shodovala data a zdroj modulu Dataset s E01. Všech
40 referenčních běhů E02-A reprodukovalo v přesnosti CSV
každou epochovou ztrátu a validační přesnost E01.
Výchozí sestavení prošlo také ASan a UBSan s vypnutou detekcí
úniků v místním prostředí.

## Naměřené výsledky

Všech 200 hlavních běhů doběhlo bez numerického selhání.
Oba modely byly vyhodnoceny po 1 000 epochách a samostatně
z checkpointu s nejnižší validační ztrátou. Souhrny uvádějí
výběrovou směrodatnou odchylku a skutečný počet měření.

![Mediány trénovací a validační ztráty pro všech 20 topologií](graf-e02-prubehy.svg)

### Stejná topologie a výpočetní cena

Níže jsou průměry pěti seedů pro $K=4,d=16$. Čistý čas obsahuje
také výpočet gradientů a Adam. Algoritmická paměť zahrnuje
datovou sadu, model, pomocné objekty a prostor pro uložený
validační checkpoint. Typ checkpointu rezervuje prostor
pro větší z obou modelů i v referenčním běhu. Modelová a
pracovní paměť inference tvoří
samostatný součet. Procesní špička RSS je evidována v CSV.

| Metrika | FF | BNN |
|---|---:|---:|
| Trénovatelné parametry | 2 243 | 2 563 |
| Konečná validační přesnost | 91,33 % | 91,33 % |
| Konečná validační ztráta | 0,57438 | 0,59062 |
| Nejnižší validační ztráta | 0,17423 | 0,17568 |
| První dosažení 90 % validace, epocha | 25 | 20 |
| Čistý čas do prvních 90 % validace | 9,31 ms | 11,76 ms |
| Čistý čas 1 000 epoch | 0,332 s | 0,573 s |
| Průměrná latence inference | 1,844 µs | 2,605 µs |
| Model a pracovní prostor inference | 9 188 B | 10 468 B |
| Algoritmická paměť trénování | 52 960 B | 58 400 B |

Obě varianty mají 2 160 synaptických MAC na dopředný průchod.
Bézierovy aktivace v této topologii navíc spotřebují 1 040
násobení a 400 sčítání nebo odčítání. Validační ztráta po
svém minimu často rostla při dalším poklesu trénovací ztráty.
Validace je malá a další trénování může zvyšovat jistotu
chybných predikcí i při téměř stejné přesnosti.

### Parametrické rozpočty a minima

Při stejných 39 parametrech dosáhla BNN $(K=0,d=3)$
92 % a FF $(K=2,d=2)$ 86 %. Při 29 parametrech byl výsledek
opačný, FF $(K=1,d=2)$ dosáhla 91,33 % a BNN $(K=2,d=1)$
80 %. Při 27 parametrech dosáhly obě architektury 90 %.
Vliv rozpočtu se zde prolíná s volbou šířky a hloubky.

![Validační přesnost a latence podle počtu parametrů](graf-e02-efektivita.svg)

| Práh průměrné validace | FF po poslední epoše | BNN po poslední epoše | FF podle min. ztráty | BNN podle min. ztráty |
|---|---|---|---|---|
| 80 % a 85 % | 11 parametrů, 4/5 | 15 parametrů, 4/5 | 11 parametrů, 4/5 | 15 parametrů, 4/5 |
| 90 % | 19 parametrů, 5/5 | 27 parametrů, 4/5 | 19 parametrů, 5/5 | 45 parametrů, 5/5 |
| 93 % | Nedosaženo | Nedosaženo | Nedosaženo | Nedosaženo |

U každého minima je uveden počet seedů, které dosáhly daného
prahu jednotlivě. Konečná minima pro 90 % mají obě $K=0,d=2$.
BNN pro 90 % podle nejnižší validační ztráty má $K=1,d=2$.
Jde o minima testované sady konfigurací.

### Oddělený test a tvar aktivací

Pro oddělený test byly předem vybrány konfigurace s nejvyšším
průměrem validační přesnosti v každém ze dvou režimů checkpointu
a s minimálním počtem parametrů pro 90 % validace. Sjednocení
dalo sedm konfigurací. Pro konečná minima s 19 a 27 parametry
byla průměrná testovací přesnost obou 96,67 %. Konečná testovací
ztráta byla 0,08217 pro FF a 0,11444 pro BNN. U těchto stejných
konfigurací měl checkpoint podle nejnižší validační ztráty
testovací přesnost 96,67 % a 95,33 % a ztrátu 0,08247 a 0,08255.
Úplný přehled testovaných checkpointů obsahuje export.

![Výchozí a naučené aktivace čtyř neuronů kodéru](graf-e02-aktivace.svg)

Graf ukazuje tvar jednotlivých aktivací při změně preaktivace
a odlišuje konečný rozsah skutečně pozorovaný na trénovacích
datech. Změny koeficientů dokládají, že Adam aktivace upravoval.
Vztah těchto změn k roli jednotlivých neuronů z průchodů
a samotných křivek určit nelze.

## Závěr

Kubický Bézierův neuron přidává schopnost nemonotónní skalární
transformace a při inicializaci reprodukuje tanh (H01).
Měření Iris nepotvrdilo soustavný přínos pro kvalitu celé sítě.
Při cíli 90 % měla v prozkoumané sadě nižší parametrickou cenu
FF (H02). Obě varianty cíle dosáhly bez vnitřních vrstev a
stejnou šířkou kodéru (H03). BNN někdy dosáhla cíle v méně
epochách, což se při stejné topologii nemuselo projevit v
čistém čase. Test a validační ztráta neprokázaly soustavnou
výhodu generalizace (H04). Dražší Bézierův výpočet se u
nejmenších modelů s cílovou přesností nevyrovnal zmenšením sítě
(H05).

Společným závěrem E02 a E02.1 je, že vážený součet následovaný
aktivační funkcí je jednou z možných konstrukcí sítě. Obecněji
lze nelineární trénovatelný model popsat parametrizovanou funkcí

$$
\hat y=f(x,w),
$$

kde $\hat y$ je predikce, $x$ je vektor vstupů a $w$ je vektor
trénovatelných parametrů. Model lze stavět skládáním dílčích
funkcí $f_\ell(\,\cdot\,,w_\ell)$, jejichž parametry $w_\ell$
jsou součástí $w$. Výstup jedné funkce pak vstupuje do další
a výsledná funkce má vnořenou strukturu.

Tento pohled otevírá prostor pro matematickou teorii, která
propojí volbu dílčích funkcí, parametrizaci a způsob skládání
s průchodem gradientů a podmínkami pro stabilní trénování.
Stejný popis umožňuje zkoumat, jaké funkce daná skladba dokáže
reprezentovat a jaké výpočetní a paměťové náklady vyžaduje její
vyhodnocení. Výsledky [E02.1](specifikace-pbn.md#závěr) dávají
konkrétní příklad přínosu malého polynomiálního modelu i rizik
hlubší kompozice. Naměřené srovnání platí pro jedno rozdělení
Iris, pět seedů inicializace a měřený hardware.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Bézierova aktivace | Kubický polynom ve čtyřech trénovatelných koeficientech, vyhodnocený pro transformovanou preaktivaci. |
| Bernsteinova báze | Čtyři funkce parametru t, které určují, jak se na výstupu projeví jednotlivé koeficienty. |
| Preaktivace | Vážený součet vstupů s posunem před aplikací aktivační funkce. |
| Logit | Lineární výstup dekodéru před softmaxem. |
| Checkpoint | Stav parametrů v jedné epoše pro oddělené validační a testovací vyhodnocení. |
| MAC | Násobení a přičtení součinu do akumulátoru při hustém výpočtu. |
| RSS | Rezidentní paměť procesu, která zahrnuje i režii mimo síť. |
| Centrální diference | Odhad derivace porovnáním ztrát po kladné a záporné změně parametru. |
| Kompozice funkcí | Skládání dílčích parametrizovaných funkcí, kdy se výstup jedné použije jako vstup následující. |
