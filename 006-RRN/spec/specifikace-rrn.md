# 006-RRN · Recursive Routing Network

| Údaj | Hodnota |
|---|---|
| Projekt | `006-RRN` |
| Revize | 3 |
| Datum | 2026-12-17 |
| Stav | Experiment uzavřen, závěr schválen |
| Výchozí zdroj | `005-BNN` v revizi `ccc52d6` |
| Cílová platforma | `linux_x86_64` |

## Účel, rozsah a jednotky

Ověřit, zda tvrdé routování podle vstupu přinese na Iris měřitelný
přínos proti pevné rekurenci a původní FFN z 005-BNN. Stejná
klasifikační vrstva ve všech RRN a kontrola s pevnou hloubkou oddělí
účinek směrování od účinku opakované transformace. Výsledek se posoudí
přes pět seedů a společné rozdělení dat. Uniformní routování i nižší
přesnost jsou možné výsledky.

Rozsah je jedna klasifikační vrstva, jeden router a dvě možnosti
rozhodnutí, skončit nebo pokračovat. Mimo rozsah jsou změny topologie,
počtu neuronů či spojení, další větve, polynomiální aktivace, nové
bezgradientní metody a stabilizace nad rámec referenční metodiky.

Původní příznaky jsou v centimetrech, standardizované vstupy,
logity a ztráty jsou bezrozměrné. Přesnost se uvádí v procentech,
její změna v procentních bodech. Trénovací čas je v sekundách,
latence v mikrosekundách na vzorek, propustnost ve vzorcích za
sekundu, algoritmická paměť v bajtech a špička RSS v MiB.

## Referenční model a data

`Dataset`, matematiku `FF_Network`, `FF_Optimizer`, pomocné operace
pro husté vrstvy, Glorotovu inicializaci a Adam a rozhraní HAL
přebíráme z 005-BNN. Soubory a výsledky 005-BNN zůstávají beze změny.
Výchozí [specifikace 005-BNN](../../005-BNN/spec/specifikace-bnn.md)
popisuje také formát exportů a podmínky referenčního měření.

Pro FFN s vnitřní šířkou $d$ a $D$ vnitřními kroky platí

$$
\begin{aligned}
s_0 &= \tanh(W_e x+b_e),\\
s_{k+1} &= \tanh(W_k s_k+U_k s_0+b_k), \qquad 0\le k<D,\\
z &= W_o s_D+b_o,\\
P_{\rm FF}(d,D)&=D(2d^2+d)+8d+3.
\end{aligned}
$$

$W_e,b_e$ jsou parametry kodéru, $W_k,U_k,b_k$ patří kroku $k$
a $W_o,b_o$ dekodéru. Tanh působí po složkách. Výchozí konfigurace
$(d,D)=(16,4)$ má 2 243 parametrů. V původní mřížce 005-BNN jsou
k rozpočtu 28 nejblíže $(3,0)$ s 27 a $(2,1)$ s 29 parametry.

Používá se původní [soubor Iris z UCI](https://archive.ics.uci.edu/dataset/53/iris)
`iris.data` jako v 005-BNN, se 150 vzorky,
čtyřmi vstupy a třemi druhy. Stratifikované rozdělení používá seed 51
a velikosti 90/30/30. Pro příznak $j$ se z trénovací části vypočte
průměr $\mu_j$ a populační směrodatná odchylka $\sigma_j$.
Standardizace $x_j=(u_j-\mu_j)/\sigma_j$ používá stejné hodnoty i
pro validaci a test. Pro epochové promíchání se převezme nezávislý
seed `0xa6c172e34b592d08`. Párované běhy spotřebují shodné pořadí
trénovacích vzorků. Soubor použitý pro měření má SHA-256
`6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0`.

## Teorie RRN

### Rekurence a tvrdá inference

Pro $x\in\mathbb R^4$ je $h_0=0$ a sítě používají společné matice
$W_x\in\mathbb R^{3\times4}$, $W_h\in\mathbb R^{3\times3}$ a
posun $b\in\mathbb R^3$. Router má $W_r\in\mathbb R^{1\times3}$
a $b_r\in\mathbb R$. Rozpočet $K$ je `MAX_ITERATIONS`.

$$
\begin{aligned}
h_t &= W_x x+W_h h_{t-1}+b, & 1\le t\le K,\\
r_t &= W_r h_t+b_r, & 1\le t<K,\\
\tau(x)&=\min\bigl(\{t<K:r_t\ge 0\}\cup\{K\}\bigr),\\
\hat y&=\operatorname*{argmax}_i (h_{\tau(x)})_i.
\end{aligned}
$$

Každý vzorek začíná s nulovým stavem. Poslední povolený krok je
vynucené ukončení a skóre routeru se v něm nepočítá. Při shodě
logitů rozhodne nejnižší index třídy. Klasifikační vrstva má
$12+9+3=24$ parametrů, s routerem má RRN 28. Softmax je případný
výstupní převod pro pravděpodobnosti a ztrátu. Rekurentní stav
obsahuje pouze logity.

Pro pevné $t$ platí po rozepsání rekurence

$$
h_t=\left(\sum_{j=0}^{t-1}W_h^j\right)(W_x x+b).
$$

Výstup je tedy afinní. V adaptivní síti je oblast ukončení v kroku
$t$ průnik podmínek $r_j(x)<0$ pro $j<t$ a $r_t(x)\ge 0$ pro
$t<K$. Na každé oblasti platí jiná možná afinní transformace.
Například nechť první logit splňuje $h_{t,1}=x_1+h_{t-1,1}$,
ostatní složky jsou nulové a router používá $r_t=h_{t,1}$
při $K=2$. Pro $x_1=-1,0,1$ vyjdou první logity $-2,0,1$ a
počty iterací $2,1,1$. Hodnota ve středu se liší od průměru
krajních výstupů, což slouží i jako konstrukce jednotkového testu.

### Trénovací účelová funkce

Adaptivní trénování vyhodnotí všech $K$ stavů. Pro správný index
třídy $y$ značí $m_t=\max_i(h_t)_i$ stabilizační posun křížové
entropie a $\pi_t=\operatorname{softmax}(h_t)$ tříprvkový
vektor pravděpodobností tříd.

$$
\begin{aligned}
L_t &= m_t-(h_t)_y+\ln\sum_{i=1}^{3}\exp((h_t)_i-m_t),\\
q_t &= \sigma(r_t) \quad(t<K), & q_K&=1,\\
S_1&=1, & S_{t+1}&=S_t(1-q_t), & p_t&=S_t q_t,\\
C_t&=\frac{t-1}{K-1}\quad(K>1), & C_1&=0\quad(K=1),\\
A_t&=L_t+\lambda_C C_t, &
L&=\sum_{t=1}^K p_t L_t, &
J&=\sum_{t=1}^K p_t A_t,\\
\mathbb E[\tau]&=\sum_{t=1}^K t p_t.
\end{aligned}
$$

$\sigma(s)=1/(1+\exp(-s))$ je logistická funkce.
$S_t$ je pravděpodobnost dosažení kroku $t$, $q_t$ podmíněná
pravděpodobnost ukončení, $p_t$ pravděpodobnost ukončení právě
v kroku $t$ a $\lambda_C$ váha ceny výpočtu. Součet $p_t$ je jedna,
protože $p_t=S_t-S_{t+1}$ a $S_{K+1}=0$. Pevné varianty berou
$p_K=1$ a $p_t=0$ pro $t<K$, s $\lambda_C=0$ a ztrátou pouze
z posledního stavu. Router se u pevných variant nevyhodnocuje
ani neaktualizuje.

### Analytický gradient

$V_t$ označuje podmíněnou očekávanou účelovou funkci od kroku
$t$ po jeho dosažení. $g_t$ je derivace podle skóre routeru
a $\delta_t$ celková derivace podle logitů včetně pozdějších stavů.
$e_y$ je jednotkový vektor správné třídy.

$$
\begin{aligned}
V_K &= A_K, & V_t&=q_t A_t+(1-q_t)V_{t+1} \quad(t<K),\\
g_t &= \frac{\partial J}{\partial r_t}
    = S_t q_t(1-q_t)(A_t-V_{t+1}) \quad(t<K), & g_K&=0,\\
\delta_{K+1}&=0, &
\delta_t &= p_t(\pi_t-e_y)+W_r^\top g_t+W_h^\top\delta_{t+1},\\
\frac{\partial J}{\partial W_x}&=\sum_{t=1}^K\delta_t x^\top, &
\frac{\partial J}{\partial W_h}&=\sum_{t=1}^K\delta_t h_{t-1}^\top, &
\frac{\partial J}{\partial b}&=\sum_{t=1}^K\delta_t,\\
\frac{\partial J}{\partial W_r}&=\sum_{t=1}^{K-1}g_t h_t^\top, &
\frac{\partial J}{\partial b_r}&=\sum_{t=1}^{K-1}g_t.
\end{aligned}
$$

Pro pevnou cestu vymizí všechny příspěvky routeru a lokální
gradient ztráty existuje pouze v kroku $K$. BPTT stále přenese
gradient přes všechny použité stavy a sečte příspěvky do sdílených
parametrů. Pro $K=1$ je gradient $W_h$ nulový díky $h_0=0$.
Faktor $W_h^\top$ v každém kroku může gradient zesilovat nebo
tlumit. Tvrdý práh a očekávaná účelová funkce mohou vést k odlišné
kvalitě i počtu kroků.

## Architektura programu

```mermaid
flowchart LR
    M["Main · plán a spuštění běhů"] --> B["Benchmark · měření a export"]
    B --> D["Dataset · načtení a standardizace"]
    B --> H["HAL · čas a špička RSS"]
    B -->|Trénovací dávky| FFO["FF_Optimizer"]
    B -->|Trénovací dávky| RO["RRN_Optimizer"]
    FFO -->|Vlastní a aktualizuje model| FF["FF_Network"]
    RO -->|Vlastní a aktualizuje model| R["RRN_Network"]
    D -->|Standardizované vzorky| B
    B -->|Vstup pro inferenci| FF
    B -->|Vstup a rozpočet kroků| R
    FF -->|Logity| B
    R -->|Logity a způsob ukončení| B
    RO -->|Ztráty, gradienty a měkká statistika| B
```

| Modul | Rozhraní, data a vlastnictví |
|---|---|
| `Dataset` | Vlastní záznamy, normalizační statistiky a permutaci. Výpočetní moduly si záznamy půjčují po dobu volání. |
| `FF_Network`, `FF_Optimizer` | Referenční inicializace, dopředný výpočet a Adam s původním pořadím operací. Optimalizátor vlastní model, gradienty a momenty. |
| `RRN_Network` | Vlastní sdílené parametry. Inicializace a afinní krok poskytují základ pro inferenci i trénink. Inference vrací logity, počet kroků a způsob ukončení. Pracovní stav patří jednomu volání. |
| `RRN_Optimizer` | Vlastní model, gradienty a momenty. Vyhodnocuje měkkou účelovou funkci, BPTT a aktualizaci Adam. Při inferenci se jeho rozhraní nepoužívá. |
| `Benchmark` | Vlastní konfiguraci a měřené výstupy běhu. Řídí dávky, časování, diagnostiku, vyhodnocení a CSV. |
| `Main`, HAL | `src/main.c` publikuje plán a spouští jednotlivé běhy jediného runneru. HAL měří monotónní čas a procesní špičku RSS na Linuxu x86-64. |

```mermaid
flowchart TD
    S["Nový vzorek · nulový stav"] --> C["Afinní krok"]
    C --> L{"Dosažen rozpočet K?"}
    L -->|Ano| F["Konečné logity · ukončení rozpočtem"]
    L -->|Ne| A{"Router aktivní?"}
    A -->|Ne| C
    A -->|Ano| R{"Skóre routeru nezáporné?"}
    R -->|Ne| C
    R -->|Ano| H["Konečné logity · ukončení routerem"]
```

### Numerická reprezentace a vlastnictví

Parametry, gradienty, Adam a dopředné výpočty používají FP32
jako reference. Čas a souhrnné statistiky používají FP64. Matice
jsou po řádcích, klasifikační a routovací rozměry jsou statické.
Volající vlastní pevně omezené buffery. Návrh počítá s maximální
kapacitou osmi kroků pro trénovací stopu a se dvěma třísložkovými
buffery pro střídání rekurentního stavu inference. Vyhodnocení
jednoho vzorku předpokládá inicializovaný model, konečné vstupy,
platný výstup a rozpočet v intervalu 1 až 8. Konfigurace a data
se kontrolují na vstupní hranici. Pokud bude nutná dynamická
alokace v runneru, použije `lib/alloc` a zkontroluje její výsledek
jednou při získání paměti.

`rrn_infer` používá `rrn_step` a `rrn_score`. Při pevné cestě
volající předává prázdný ukazatel routeru. `rrn_training_trace`
a `rrn_accumulate` používají pracovní stopu `RRN_Trace` pouze
pro trénink a diagnostiku. Adamův stav routeru je v samostatném
`RRN_RouterOptimizer`. Paměť modelu, dávky a stop je na zásobníku.
Referenční zdroje jsou převzaté v revizi projektu, takže sestavení
006-RRN používá jeho vlastní kopii zdrojů 005-BNN. Dvacet
specializací FFN sdílí jeden runner a rozměry jsou dané mřížkou
experimentu uvnitř platformního sestavení. HAL je v
`src/hal_linux_x86_64.c` a výstup Doxygen je nastaven do `.cache/`.

Sigmoid pro trénování se vyhodnotí se znaménkovým rozlišením
argumentu exponenciály, aby výpočet konečných skóre nezpůsobil
přetečení uvnitř této funkce.

### Volby provedení

| Rozhodnutí | Možnosti, náklady a rizika | Použitá varianta |
|---|---|---|
| Rozsah FFN | Výchozí síť a modely 27/29 parametrů dávají 15 FFN běhů. Původní mřížka dává 100 FFN běhů a zachovává kontext minim a citlivost na topologii. Kvalita a paměť jednotlivých modelů jsou při obou volbách stejné. | Celá mřížka, s výchozí a oběma nejbližšími topologiemi jako hlavními referencemi. |
| Topologie FFN uvnitř runneru | Specializace podle původních konstant zachová přesné rozměry a možnost optimalizace GCC, za cenu většího binárního souboru a více kompilace. Obsluha rozměrů za běhu sníží duplicitu kódu, vyžaduje nové rozvržení paměti a může změnit režii malých sítí. | Specializovat kopie referenčních modulů v rámci jednoho sestavení a vybírat konfigurace ve funkcích `main.c`. Ověřit shodu proti 005-BNN. |
| Počáteční $W_h$ | Nulové $W_h$ potlačí rekurentní efekt v inicializaci a sjednotí počáteční logity všech kroků. Malé nenulové hodnoty rozliší kroky od začátku při stejné paměti a složitosti inference. V obou případech se může při trénování růst gradientu projevit později. | Glorot se společným generátorem SplitMix64, ve společném pořadí $W_x,W_h,W_r$ a s nulovými biasy. Vzorky $W_h$ vynásobit $0{,}25$, čímž je počáteční maximální absolutní řádkový součet nejvýše $0{,}75$. |
| Výpočet gradientu routeru | Přímý součet přínosů všech pozdějších ukončení je krátký referenční výpočet pro testy, stojí $O(K^2)$. Podmíněné ztráty $V_t$ dávají $O(K)$ času a umožňují při BPTT použít skalární průběžnou hodnotu. Obě metody jsou matematicky shodné a v FP32 mají odlišné zaokrouhlení. | Zpětný výpočet přes $V_t$, nezávislé přímé vyhodnocení ztráty pro centrální diference. |
| Výpočet afinního kroku | Přímý krok přepočítá $W_xx+b$ při každé iteraci. Výpočet jednou na vzorek ušetří 12 MAC za každý další krok, vyžaduje další trojici skalárů a může měnit pořadí zaokrouhlení. Přínos malých operací k latenci závisí na kompilátoru a CPU. | Přímý skalární krok jako výchozí měření. První krok může využít známé $h_0=0$ a vynechat devět MAC. Další změna výkonové strategie vyžaduje dohodu a měření proti této verzi. |

## Metodika měření

Každý běh používá 1 000 epoch, dávku 16 (poslední dávka 10),
rychlost učení 0,001, seedy 42–46 a bias-korigovaný Adam
($\beta_1=0{,}9$, $\beta_2=0{,}999$, $\varepsilon=10^{-8}$).
Gradient dávky se dělí skutečným počtem vzorků. U RRN se pro
stejný seed používají společné počáteční hodnoty shodných
parametrů. Gradientní clipping se nepoužije.

| Varianta | Konfigurace | Počet běhů | Parametry modelu / zapojené |
|---|---|---:|---|
| FFN | Původní sjednocení $D=4$ a $d\in\{1,2,3,4,6,8,12,16\}$ s $D\in\{0,1,2,4\}$ a $d\in\{1,2,3,4\}$ | 100 | $P_{\rm FF}(d,D)$ / všechny |
| RRN-FIXED-1 | $K=1$, $\lambda_C=0$ | 5 | 24 / 15 |
| RRN-FIXED-K | $K\in\{2,4,8\}$, $\lambda_C=0$ | 15 | 24 / 24 |
| RRN-ADAPTIVE | $K\in\{4,8\}$, $\lambda_C\in\{0;0{,}01;0{,}05\}$ | 30 | 28 / podle dosažené cesty |

Plán dává 150 běhů. Pevná RRN používá stejný tvar
klasifikační vrstvy, prostor pro neaktivní router se eviduje
samostatně, pokud jej konkrétní rozložení typu rezervuje.
Zapojení parametru znamená účast jeho skupiny na vykonané cestě,
bez ohledu na její aktuální číselné hodnoty. U adaptivní varianty
je na vzorek zapojeno 15 klasifikačních parametrů v každém běhu
a dalších 9 při $\tau\ge2$. Čtyři parametry routeru se započtou,
pokud se router vyhodnotil. Trénovatelné parametry, maximální
rozpočet, parametry použité na vzorek a skutečně rezervované
bajty se vykazují odděleně.

### Kvalita, průběh a směrování

- Pro trénink, validaci a test zaznamenat přesnost a křížovou
  entropii predikce z tvrdé inferenční cesty. Uvést mezery
  trénink–validace a trénink–test ze shodného stavu modelu.
  Hlavní srovnání vychází z poslední epochy. Vedlejší srovnání
  používá první epochu s nejnižší tvrdou validační ztrátou.
  Samostatně zapsat nejlepší validační přesnost a její první
  výskyt. Všechny konfigurace jsou zadané předem. Testovací
  vyhodnocení koncových a vybraných checkpointů všech platných
  běhů proběhne po dokončení výběru podle validace, bez změny
  hyperparametrů.
- Zaznamenat první dosažení prahů 80, 85, 90, 92 a 93 %
  validační přesnosti včetně epochy, počtu vzorků a čistého
  trénovacího času. Nedosažení dostane samostatný příznak.
- Pro adaptivní síť vykázat $L$, $J$, $\mathbb E[\tau]$ a skutečný
  počet kroků na stejných datech a parametrech. Měkkou predikci pro
  srovnání přesnosti určuje maximum směsi $\sum_t p_t\pi_t$.
  Měkká trénovací ztráta zůstává očekávaná křížová entropie $L$.
- Pro tvrdé routování po částech dat a checkpointech zaznamenat
  průměr, medián, minimum, maximum, populační směrodatnou odchylku
  iterací, histogram, ukončení routerem a rozpočtem. Zaznamenat
  průměrný počet kroků podle skutečné třídy a přesnost a ztrátu
  podle ukončovací iterace. Prázdné skupiny mají počet nula a
  metrika kvality se u nich ponechá prázdná. Ukončení pevných
  variant se vykáže jako vyčerpání rozpočtu.
- Pro vývoj routeru zaznamenat epochu 0, každý stý checkpoint,
  checkpoint nejlepší validační ztráty a konec. Zapsat měkké a tvrdé
  statistiky a původní řádek vzorku u detailního průchodu, aby šlo
  propojit změnu rozhodnutí s konkrétním vstupem. Na validaci
  porovnat počty kroků také s obtížností měřenou ztrátou v prvním
  kroku. Výsledek popisuje pozorovanou souvislost.
  Jediný obsazený koš histogramu adaptivní varianty je degenerace
  směrování pro danou část dat a checkpoint.

### Výkon a stabilita

- Čistý čas trénování zahrnuje promíchání, všechny kroky dopředného
  a zpětného výpočtu a Adam. Validace, export a podrobná diagnostika
  jsou mimo tento interval. Obě architektury používají stejný
  překladač, příznaky a systémové podmínky. Běhy jsou postupné,
  s párováním seedů a střídáním pořadí. Každý běh dostane samostatný
  proces, aby měření špičky RSS patřilo příslušnému běhu.
- Z 005-BNN se převezme časování 128 předem připravených validačních
  vstupů (cyklicky z 30), 24 průchodů na sérii, jedno zahřátí
  a sedm měřených sérií. Uvést průměr a medián času na vzorek
  a propustnost z mediánu. Primární rozhraní měří logity a
  `argmax`, kompatibilní měření 005-BNN vrací pravděpodobnosti.
  Latenci jednotlivých vstupů odhadnout opakovaným měřením téhož
  vstupu v sérii pro oba modely. Časování se provádí bez záznamu
  stop, s kontrolním součtem výstupů mimo vyhodnocení metriky.
- Počítat provedené synaptické MAC, další násobení, sčítání,
  odčítání, dělení, volání matematických funkcí, vyhodnocení
  routeru a porovnání. Porovnání prahu, výběr maxima a řízení
  iterací vykázat samostatně. Synaptický MAC značí operaci ve
  zdrojovém výpočtu, hardwarové FMA se vykáže pouze po ověření.
  U přímého kroku s vynecháním nulové rekurence odpovídá počet
  synaptických MAC hodnotě $12+21(\tau-1)+3R$, kde $R$ je
  počet vyhodnocení routeru. V adaptivním režimu je $R=\min(\tau,K-1)$,
  v pevném je $R=0$. Účty se ověří proti skutečné cestě kódem.
- Samostatně vykázat parametry, gradienty, momenty a řídicí stav
  Adamu, rekurentní stav inference, trénovací stopu, pracovní
  prostor, checkpoint, dataset a celkovou algoritmickou trénovací
  paměť bez dvojího započítání. Procesní špičku RSS uvést vedle
  algoritmické paměti. Při časování inference zanikne trénovací
  objekt a zůstane model a nutné měřicí vstupy.
- Diagnostika sleduje maximální absolutní hodnotu mezistavů a
  výstupů, maximální absolutní složku a eukleidovskou normu
  gradientu zprůměrovaného v dávce, NaN a Inf. Maxima aktivací
  se sledují na trénovacích i validačních vzorcích při konci
  každé epochy. RRN přitom znovu projde celý rozpočet, aby byly
  dostupné i mezistavy za tvrdým ukončením. Záznam normy a maxima
  gradientu vychází ze všech skutečných dávek. Při prvním
  neplatném výpočtu zapsat epochu, dávku, druh hodnoty a důvod,
  poté běh ukončit. Plánovaný identifikátor zachovat i při chybě
  vstupu, měření nebo exportu. Souhrny uvádějí počet platných
  hodnot, počet plánovaných běhů a počet selhání.

### Export a interpretace

Známé názvy sloupců z 005-BNN se zachovají se stejným významem.
Klíč řádku pro individuální běh zahrnuje `model,depth,width,seed`
a doplní `max_iterations,lambda_c`. Pro FFN jsou rekurentní
údaje prázdné. V metadatech běhu budou skutečné podmínky, seedy,
rozměry a typ měření. Výstupy patří do ignorované `.cache/`.

| Soubor | Obsah |
|---|---|
| `runs.csv`, `summary.csv` | Stav každého běhu a souhrny podle konfigurací s průměrem, mediánem, extrémy, výběrovou směrodatnou odchylkou a počty. |
| `training-trace.csv`, `selected-test.csv`, `quality-checkpoints.csv`, `minimum-configurations.csv` | Průběh po epochách, oddělený test, kvalita checkpointů a minima parametrů pro validační prahy. |
| `parameter-efficiency.csv`, `paired-comparisons.csv` | Rozpočty všech variant a párované rozdíly pro stejný seed vůči pevné rekurenci a FFN s 27/29 parametry. |
| `numerical-stability.csv` | Normy, maxima, výskyt NaN a Inf a stav selhání. |
| `routing-trace.csv` | Krokové logity a dostupná skóre, $q_t$, $p_t$, tvrdé ukončení a checkpoint. |
| `routing-statistics.csv`, `routing-distribution.csv` | Iterace a způsob ukončení, skupiny tříd a iterací, měkká a tvrdá kvalita. |
| `routing-samples.csv`, `inference-latency.csv` | Tvrdá cesta a klasifikace jednotlivých vzorků, série latencí podle validačního řádku. |

Interpretace porovná párované rozdíly přes pět seedů. Pro vliv
routování se porovná adaptivní síť s pevnou při stejném $K$ a
také podle skutečně vykonaných kroků. Pro vliv penalizace se
porovnají všechny tři hodnoty $\lambda_C$ při stejném $K$.
Srovnání s FFN zahrne kvalitu a přesnost vzhledem k parametrům,
MAC, latenci a paměti. Odpověď na využití obtížnosti zohlední
histogramy, výsledky po třídách a ztrátu prvního kroku. Pět
seedů na stejném rozdělení popisuje citlivost na inicializaci.
Iris a toto rozdělení již byly použity v dřívějších experimentech.

## Přijímací ověření

| Požadavek | Scénář |
|---|---|
| Afinní dopředný výpočet, sdílené parametry a reset stavu | Ručně spočítat první a další logity a opakovat původní vzorek po různých mezilehlých vstupech. |
| Tvrdé rozhodnutí a rozpočet | Ověřit kladné, nulové a záporné skóre, vynucení na $K$ bez posledního vyhodnocení routeru, $K=1$ a deterministické pořadí tříd při shodě. Projít inferenční volání bez sigmoid. |
| Velikost modelu a aktivní parametry | Ověřit $24+4$, zapojení 15 a 24 v pevných variantách a počty pro obě nejbližší FFN. |
| Pravděpodobnost ukončení | Porovnat všechny $p_t$ s přímým součinem, ověřit nezápornost, součet jedna, $K=1$ a velká kladná i záporná skóre. |
| Analytický gradient | Centrální diference nezávislého vyhodnocení $J$ z přímého součtu v FP64 proti FP32 analytickému gradientu pro všech 28 parametrů při $K=4,8$ a s nulovou i nenulovou penalizací. Ověřit také pevný $K=1,2,4,8$ včetně nulových příspěvků neaktivních parametrů. Návrh používá krok $10^{-4}$ a toleranci $2\cdot10^{-6}+2\cdot10^{-4}|g_{\rm ref}|$. |
| Afinní reprezentace při pevné cestě | Ověřit $f((1-a)x+ay)=(1-a)f(x)+af(y)$ pro pevné parametry, několik vstupů a všechny pevné rozpočty. |
| Globální nelinearita tvrdého směrování | Použít ruční příklad z teorie a ověřit počty iterací a porušení afinní identity. |
| Referenční shoda a izolace | Porovnat normalizované záznamy, pořadí dávek, logity a trénovací trajektorii FFN s 005-BNN při shodných rozměrech a seedu. Ověřit, že v `005-BNN` nevznikly změny. |
| Úplnost experimentu | Sestavit a spustit C runner a jednotkové testy na `linux_x86_64`. Zkontrolovat jeden záznam stavu pro každý plánovaný běh a záměrný neplatný numerický stav, návaznost CSV a konzistenci histogramů. |

Testy poběží lokálně v `tests/main.c` se sdíleným `lib/unit`.
Výpočty RRN pokryjí moduly `src/rrn_network.c` a
`src/rrn_optimizer.c`, integraci `src/benchmark.c` a
`src/main.c`. Veřejné hlavičky budou pod `include/<modul>/`.

## Pozorovaný průběh a výsledky

Na Intel Core i5-12500H s Linuxem x86-64 a GCC 16.2.1 s `-O2`
doběhlo všech 150 běhů. Kontrola centrálními diferencemi prošla
pro všechny parametry, pevné rozpočty a kombinace rozpočtu a
penalizace adaptivní sítě v testu. Původní runner 005-BNN
reprodukoval všech 100 000 epoch FFN v přesnosti CSV pro trénovací
ztrátu, validační ztrátu a validační přesnost. Při záměrně
chybějícím datasetu zůstalo v exportu všech 150 neúspěšných
položek plánu s uvedenou příčinou.

![Změřené průběhy ztráty a přesnosti na Iris](graf-rrn-uceni.svg)

### Kvalita a výpočetní náklady

Tabulka uvádí průměry pěti seedů pro konečný model. Latence je
průměr mediánů měření logitů s výběrem třídy. MAC adaptivní sítě
jsou průměrem skutečných cest na třiceti validačních vstupech.

| Model | Parametry | Validace (%) | Test (%) | Testovací ztráta | Trénování (ms) | Latence (µs) | MAC | Paměť inference (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FFN, 19 parametrů | 19 | 90,00 | 96,67 | 0,082 | 6,9 | 0,017 | 14 | 96 |
| FFN, 27 parametrů | 27 | 90,00 | 96,67 | 0,082 | 7,1 | 0,026 | 21 | 132 |
| FFN, 29 parametrů | 29 | 91,33 | 95,33 | 0,127 | 8,9 | 0,037 | 22 | 152 |
| FFN, výchozí | 2 243 | 91,33 | 96,67 | 0,302 | 135,9 | 0,800 | 2 160 | 9 176 |
| RRN-FIXED-1 | 24 | 88,00 | 94,67 | 0,122 | 4,7 | 0,013 | 12 | 132 |
| RRN-FIXED-K, $K=2$ | 24 | 89,33 | 96,67 | 0,073 | 6,7 | 0,021 | 33 | 132 |
| RRN-FIXED-K, $K=4$ | 24 | 90,67 | 96,67 | 0,148 | 11,8 | 0,038 | 75 | 132 |
| RRN-FIXED-K, $K=8$ | 24 | 89,33 | 96,67 | 0,351 | 20,7 | 0,085 | 159 | 132 |
| RRN-ADAPTIVE, $K=4$, $\lambda_C=0{,}05$ | 28 | 90,67 | 96,67 | 0,231 | 17,3 | 0,032 | 70,5 | 148 |
| RRN-ADAPTIVE, $K=8$, $\lambda_C=0{,}05$ | 28 | 90,67 | 95,33 | 0,560 | 37,4 | 0,056 | 132,6 | 148 |

Při $K=4$ se konečná testovací přesnost adaptivní a pevné sítě
shodovala u každého seedu pro všechny tři penalizace. Validační
rozdíly jednotlivých párů byly od −3,33 do +3,33 procentního
bodu a v průměru nula. Při $K=8$ bylo zlepšení validace
o 1,33 procentního bodu doprovázené poklesem testovací
přesnosti o 0,67 až 1,33 procentního bodu podle penalizace.
Na kontrolní síti už dva pevné kroky dosáhly 96,67 % u všech
pěti seedů a nejnižší testovací ztráty mezi RRN.

Adaptivní $K=4$ s penalizací 0,05 se stejnou testovací
přesností potřebovala přibližně o 17 % kratší latenci než pevné
čtyři kroky a o 46 % delší trénování. Srovnání s FFN o 27
parametrech dalo při stejné testovací přesnosti delší latenci
i vyšší testovací ztrátu 0,231 proti 0,082. Algoritmická
trénovací paměť byla 7 284 B pro adaptivní RRN, 7 188 B pro
pevnou RRN a 6 892 B pro FFN s 27 parametry. Průměrná
procesní špička RSS těchto malých modelů byla přibližně 2,65
až 2,68 MiB včetně režie procesu. Časové výsledky platí pro tuto
konfiguraci CPU a překladače.

### Routování, penalizace a numerická stabilita

![Vývoj tvrdých a očekávaných iterací na validaci](graf-rrn-routovani.svg)

Penalizace 0, 0,01 a 0,05 snížila průměr tvrdých iterací na
validaci postupně z 3,76 přes 3,65 na 3,41 při $K=4$ a ze 7,27
přes 6,79 na 5,97 při $K=8$. Při $K=8$ a penalizaci 0,05
ukončil router před rozpočtem 62 ze 150 validačních průchodů
napříč seedy. Pro setosu, versicolor a virginicu měl v tomto
pořadí průměrně 5,34, 7,64 a 4,94 iterace. Celkem 25 z 30
adaptivních běhů používalo více ukončovacích iterací, pět mělo
na konečné validaci degenerované směrování. U běhů s proměnlivým
počtem iterací měl vztah počtu kroků a ztráty v prvním kroku
medián Pearsonovy korelace 0,46 a rozsah −0,01 až 0,83.
Závislost na této míře obtížnosti se tedy mezi seedy lišila.

Měkká predikce a tvrdý router klasifikovaly po poslední epoše
shodně všech 900 validačních a 900 testovacích průchodů přes
adaptivní běhy. Na mezičasech validace se vyskytlo 148 rozdílů
z 8 100 průchodů. Po poslední epoše byl rozdíl mezi očekávanými
a skutečnými iteracemi podle konfigurace a seedu v rozmezí
−0,24 až +0,10 kroku. Průměrný rozdíl predikční ztráty
$L$ vůči tvrdé ztrátě byl podle konfigurace od −0,045 do
+0,157. Například při $K=8$ a penalizaci 0,05 bylo na validaci
$L=0{,}959$, $J=0{,}994$ a tvrdá ztráta 1,005.

V platných bězích se neobjevily NaN ani Inf. Největší
pozorovaná absolutní hodnota stavu nebo routovacího skóre
dosáhla 1 746 u adaptivního $K=8$. Největší absolutní složka
průměrného gradientu dávky byla 5,29 a největší norma 7,83,
obě v adaptivní konfiguraci $K=8$. Lepší trénovací ztráta
při větším $K$ byla spojena s výrazně vyšší validační ztrátou.
U adaptivní sítě s penalizací 0,05 vzrostla při přechodu ze 4 na 8
kroků z 0,445 na 1,005. Výsledky vycházejí z jednoho pevného
rozdělení s 30 validačními a 30 testovacími vzorky. Jeden vzorek
představuje 3,33 procentního bodu přesnosti v jednom běhu.

## Závěr

RRN je funkční řešení klasifikace Iris. Tvrdý router umožnil
globálně nelineární zobrazení a adaptivní model dosáhl až
96,67 % průměrné testovací přesnosti. Penalizace zkrátila
inferenční cestu vůči stejně hluboké pevné RRN. Shodné konečné
testovací přesnosti dosáhla také pevná RRN se dvěma kroky a FFN
s 19 parametry. Tato FFN měla v hlavním měření nižší latenci i
menší paměť inference než adaptivní RRN se 28 parametry.

[Navazující měření rozpočtu](specifikace-rrn-rozpocet.md#závěr)
potvrdilo funkčnost i při sníženém počtu učených koeficientů.
Model se 7 parametry dosáhl 96,67 % na testu s jediným
příznakem a pevnou rekurentní maticí. Model se 16 parametry
zachoval všechny čtyři příznaky a jeho router prokazatelně
ovlivňoval i predikované třídy. Výsledky obou měření společně
neprokázaly algoritmickou ani paměťovou výhodu RRN oproti
konvenční dopředné síti za ověřených podmínek.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Afinní transformace | Maticové násobení s přičtením posunu. Všechny pevné rekurentní cesty RRN jsou vůči vstupu afinní. |
| Logit | Jedna ze tří hodnot stavu RRN, ze které se vybírá třída nebo odvozuje pravděpodobnost. |
| Routování | Rozhodnutí jednoho neuronu, zda vrátit aktuální logity nebo vyhodnotit další afinní krok. |
| Degenerace routování | Adaptivní cesta má pro všechny sledované vzorky stejnou ukončovací iteraci. |
| Křížová entropie | Záporný logaritmus pravděpodobnosti správného druhu Iris. |
| BPTT | Zpětný průchod rozvinutými stavy, který zahrnuje pozdější vliv každého kroku a sčítá příspěvky do společných vah. |
| Adam | Aktualizační pravidlo využívající korekci vychýlení a dva klouzavé momenty každého gradientu. |
| Glorotova inicializace | Výchozí rozsah vah podle vstupního a výstupního rozměru matice. |
| Checkpoint | Uložené parametry v konkrétní epoše pro oddělené vyhodnocení. |
| Centrální diference | Odhad derivace z hodnot účelové funkce po souměrném posunu jednoho parametru. |
| Pearsonova korelace | Míra lineární souvislosti mezi počtem kroků a ztrátou při prvním kroku na validačních vzorcích. |
| Generalizační mezera | Rozdíl ztráty nebo přesnosti mezi trénovací a jinou částí dat pro stejné parametry. |
| MAC, FMA | MAC počítá součin a přičtení v algoritmu. FMA je hardwarová operace, která je provede s jediným zaokrouhlením. |
| RSS | Rezidentní paměť celého procesu včetně režie runneru. |
| HAL | Rozhraní k monotónním hodinám a procesní paměti konkrétní platformy. |
