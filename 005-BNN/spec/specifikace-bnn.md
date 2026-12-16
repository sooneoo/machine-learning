# E02 · Bézier Neural Network

| Údaj | Hodnota |
|---|---|
| Projekt | `005-BNN` |
| Revize | 2 |
| Datum | 2026-12-16 |
| Stav | Návrh k posouzení před zahájením implementace |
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
| `FF_Network`, `FF_Optimizer` | Referenční výpočet a Adam z E01. Případná úprava v E02 smí řešit nulovou hloubku nebo přístup k diagnostice při zachování matematického chování. |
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
statistik mohou zůstat v FP64 jako v E01. Návrh zachovává
vnořené vlastnictví modelu ve svém optimalizátoru.

E01 počítá všechny husté vrstvy ve FP32. Používá samostatné pole
stavu kodéru, dva střídavé pracovní stavy pro inferenci a ukládá
aktivace a logity pro zpětný průchod. Pro BNN je třeba uložit ještě
$q$, protože obecně nelze rekonstruovat $q$ z $h$. Běžná inference
nemusí uchovávat trénovací stopu. Preaktivace půjdou do diagnostiky
pouze v režimu záznamu. Referenční export E01 obsahuje stavy po
aktivaci a logity. Pro požadované preaktivace je nutné rozšířit
záznam v kopii E02, se zkouškou shody nezaznamenávajícího průchodu.

`FF_Network` z E01 používá pole délky `NN_STEPS`, takže sestavení
s nulovou hloubkou není platná varianta ISO C. Návrh pro E02
podmíněně vynechá vnitřní pole a související smyčky při $K=0$.
Tím se v modelu ani v jeho odhadu paměti nevytvoří zástupná
vrstva. Stávající kód pro $K>0$ se zachová.

### Volba výpočtu kubiky v FP32

| Přístup | Kvalita a náklady | Použití |
|---|---|---|
| Přímá Bernsteinova báze | Použije $t,u,t^2,u^2$ a čtyři bázové funkce. Stejné členy se dají využít pro analytické gradienty. Chybu zaokrouhlení změříme v T01 a T03. | Návrh pro výchozí skalární implementaci. Bázové funkce lze dopočíst ze stopy, bez ukládání čtyř dalších hodnot na neuron. |
| De Casteljau | Vyhodnotí křivku ve třech úrovních lineární interpolace. Má více závislých mezivýsledků. Přínos v přesnosti nebo rychlosti by vyžadoval měření na stejných datech. | Alternativa k výchozímu výpočtu. |
| Hornerovo schéma | Může zkrátit vyhodnocení po převodu na mocninnou bázi. Převod se musí obnovit po aktualizaci a při odečítání koeficientů může měnit zaokrouhlení. | Možné pozdější měření proti přímé bázi. |

První návrh využívá přímou bázi s přepočtem v gradientu.
Analytické účty operací budou odpovídat hotovému výrazu v C.
Například přímočarý výpočet s opakovaným použitím $t^2,u^2$
použije po jednom `tanhf` 13 násobení a 5 sčítání či odčítání
na sestavení $t,u$, báze a výsledku. Počet se aktualizuje při
jakékoli změně výpočetního postupu. FMA v sestaveném programu
se hodnotí odděleně od analytického účtu.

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
| E02-B | Páry podle nejmenšího absolutního rozdílu skutečných parametrů. Návrh je pro každou konfiguraci BNN z A nebo C vybrat kandidáta FF ze stejné sjednocené množiny. Při shodě rozhodne stejná hloubka, potom menší počet parametrů a nakonec menší $K$ a $d$. Uvede se absolutní i relativní rozdíl. Párování nepoužívá dosaženou přesnost. |
| E02-C | $K\in\{0,1,2,4\}$ a $d\in\{1,2,3,4\}$ pro oba modely. |
| E02-D | Pro každou síť samostatně vybrat nejmenší testovaný model, jehož průměrná validační přesnost dosáhne 80, 85, 90 nebo 93 %. Pro každý práh uvést počet úspěšných seedů a případné nedosažení. |

Sjednocení A a C dává 20 topologií na architekturu a 200
hlavních trénovacích běhů před případnými opakováními. B a D
použijí tyto výsledky. Výchozí návrh pořadí v D je počet
parametrů, vyšší průměrná validační přesnost a nakonec menší
hloubka a šířka. Kritéria po poslední epoše a podle nejlepšího
checkpointu se vyhodnotí odděleně. Pro nejlepší checkpoint D
navrhujeme vybrat na každém seedu váhy s nejnižší validační
ztrátou a porovnat jejich přesnost. Maximum validační přesnosti
a minimum validační ztráty zaznamenáme samostatně. Při shodě
se zaznamená první epocha dané hodnoty.

Konfigurace s neplatným během zůstane ve výstupu včetně důvodu.
Návrh pro minima D požaduje všech pět platných běhů. Statistiky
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
Platformu, překladač, sestavovací volby a podmínky měření
uvedeme s časovými výsledky. Časy trénování zahrnou dopředný
výpočet, všechny gradienty BNN a Adamovo zpracování koeficientů.

Diagnostika dopředného průchodu použije stejné reprezentativní
validační řádky v obou sítích. Uloží vstup, očekávanou třídu,
preaktivace, aktivace, mezistavy, logity, softmax, predikci a
ztrátu. BNN přidá $t$ a $\mathbf c$. Mezistavy lze dekódovat
stejným dekodérem jako v E01, ale tyto predikce se označí jako
diagnostické. Dekodér se učí pouze z konečného stavu.

Pro každý Bézierův neuron se před trénováním, po něm a
v nastavitelných intervalech zaznamená vrstva, index, epocha,
$\mathbf c$, gradienty koeficientů, rozsahy preaktivace a
aktivace, průměr absolutního gradientu a saturace transformace
tanh. Návrh je diagnostiku při daném checkpointu provést nad
trénovací množinou s pevnými vahami a zaznamenat průměrné
gradienty koeficientů i průměrnou absolutní hodnotu příchozího
gradientu $g$. Pro saturaci se počítá podíl $|q|\geq0{,}99$.
Diagnostika neaktualizuje model. Vzorkovaná aktivace obsahuje
$z$, $t(z)$, $B(t(z))$ a $\frac{\partial h}{\partial z}$ na společné
mřížce od −5 do 5 a pozorovaný rozsah preaktivací. Tvar křivky
sám neprokazuje funkční specializaci neuronu.

### Výstupní soubory

| Soubor | Obsah |
|---|---|
| `runs.csv` | Konfigurace, seed, stav běhu, metriky a checkpointy. |
| `summary.csv` | Průměr, medián, minimum, maximum, výběrová směrodatná odchylka a počty platných, úspěšných a neúspěšných běhů. |
| `training-trace.csv` | Epochy, počty vzorků, trénovací a validační ztráta a přesnost, kumulativní čistý čas. |
| `forward-trace.csv`, `bezier-trace.csv` | Diagnostické průchody odpovídajících vzorků. |
| `bezier-coefficients.csv`, `bezier-activations.csv` | Hodnoty a gradienty koeficientů a vzorkované aktivační funkce. |
| `parameter-efficiency.csv` | Páry rozpočtů včetně rozdílů a minima pro stanovené prahy. |

Každý záznam ponese identifikátor architektury, konfigurace a
seedu. Zápis checkpointu doplní epochu. Výstupy patří do
ignorované `.cache/`. Naměřené trajektorie budou ve statických
grafech pod `spec/`.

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

Numerická reference v T03 má použít FP64 a centrální diferenci.
Výchozí návrh je krok $10^{-4}$ s kombinovanou absolutní a
relativní tolerancí, jejíž konkrétní hodnoty a skutečné odchylky
se uvedou při ověření. U T05 se očekává blízkost po krátkém běhu
s tolerancí FP32. Shodu na úrovni bitů matematická ekvivalence
sama nezaručuje.

## Výsledky

Před přípravou E02 byly ověřeny bajtové kopie Iris a tří
referenčních modulů. T01–T10, experimenty A–D a grafy měření
budou provedeny po schválení implementace. V této revizi nejsou
naměřené výsledky Bézierovy sítě.

## Závěr

Specifikace vymezuje párové srovnání aktivací, parametrických
rozpočtů a hloubek. Přímá Bernsteinova báze, způsob párování
rozpočtů a pravidla diagnostiky jsou předloženy k potvrzení.
O výsledku rozhodnou měření, včetně případů, kdy Bézierova
síť nepřinese výhodu.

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
