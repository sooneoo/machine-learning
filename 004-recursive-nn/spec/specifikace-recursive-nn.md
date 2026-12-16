# E01 · Sdílení parametrů při klasifikaci Iris

| Údaj | Hodnota |
|---|---|
| Projekt | `004-recursive-nn` |
| Revize | 16 |
| Stav | Experiment uzavřen. Závěr schválen vlastníkem repozitáře. |

## Cíl a rozsah

Ověřit trénovatelnost dopředné sítě na Iris a porovnat ji s rekurzivní
sítí menšího parametrického rozsahu. Obě sítě dostávají ve všech krocích
výstup kodéru a předchozí stav. Jediným architektonickým rozdílem je
sdílení parametrů jádra. Počty parametrů udáváme ve skalárech, paměť
v bajtech nebo MiB, časy v sekundách nebo mikrosekundách.

## Úloha a data

Používáme původní soubor `iris.data` od R. A. Fishera se 150
nezměněnými záznamy, včetně hodnot, ke kterým UCI uvádí errata.
Dataset má licenci CC BY 4.0. [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris)
· [DOI 10.24432/C56C76](https://doi.org/10.24432/C56C76).
Každý vstup má čtyři atributy v centimetrech. V pořadí jde o délku
a šířku kališního lístku a délku a šířku korunního lístku. One-hot
cíle jsou $(1,0,0)$ pro setosa, $(0,1,0)$ pro versicolor a $(0,0,1)$
pro virginica.

Dataset má 90 trénovacích, 30 validačních a 30 testovacích vzorků.
Každá třída má v příslušné množině 30, 10 a 10 vzorků. Fisherovo–Yatesovo
promíchání používá SplitMix64 a výběr bez modulo zkreslení. Seed
rozdělení 51 je první seed od 42, při němž se totožné vstupy
nedostaly do různých množin. Tato podmínka byla ověřena z dat bez
použití výsledků modelů. Pořadí epochy má nezávislý stream se seedem
`0xa6c172e34b592d08`. Inicializace vah používá seed 42.

Pro atribut $i=0,\ldots,3$ počítáme z 90 trénovacích řádků následující hodnoty.
$$
\mu_i=\frac{1}{90}\sum_r x_{ri},\qquad
\sigma_i=\sqrt{\frac{1}{90}\sum_r(x_{ri}-\mu_i)^2},\qquad
x'_i=\frac{x_i-\mu_i}{\sigma_i}.
$$

Momenty jsou populační a vychází pouze z trénovacích řádků.
Stejnou transformaci používají všechny tři množiny. Síť dostává
obecné reálné vstupy včetně záporných čísel. Vyhrazený test slouží
pouze k vyhodnocení hotových modelů.

## Dopředný výpočet

Označme $d=16$ šířku stavu a $K=4$ počet vnitřních kroků. Vektory
jsou sloupcové. Kodér určí $h_0$, který se pro daný vstup dále nemění.
Dekodér vytvoří logity $z$ z posledního stavu.

$$
h_0=\tanh(W_e\mathbf x+b_e),\qquad
h_{k+1}=\tanh(W_k h_k+U_k h_0+b_k),\qquad
z=W_o h_K+b_o.
$$

Ve feedforward síti má každé $k=0,\ldots,K-1$ vlastní $W_k,U_k,b_k$.
V rekurzivní síti jsou to pro všechna $k$ stejné $W,U,b$. Hloubka
$K$ je pevná pro všechny vzorky. Pravděpodobnost třídy $i$ je
$\hat y_i=\exp(z_i)/\sum_j\exp(z_j)$. Greedy predikce vybírá největší
logit a při shodě nižší index.

| Část | Matice a vektory | Dopředná síť | Rekurzivní síť |
|---|---|---:|---:|
| Kodér | $W_e\in\mathbb R^{16\times4}, b_e\in\mathbb R^{16}$ | 80 | 80 |
| Jádro | $W_k,U_k\in\mathbb R^{16\times16}, b_k\in\mathbb R^{16}$ | 2 112 | 528 |
| Dekodér | $W_o\in\mathbb R^{3\times16}, b_o\in\mathbb R^{3}$ | 51 | 51 |
| Celkem | | 2 243 | 659 |

Modely mají 8 972 a 2 636 bajtů parametrů v FP32. Sdílení ubírá
$(K-1)(2d^2+d)=1\,584$ parametrů, tedy 70,62 %. Obě inference
mají $4d+2Kd^2+3d=2\,160$ hustých akumulací součinu, 80 volání
$\tanh$ a softmax nad třemi logity.

## Ztráta a zpětná propagace

Používáme kategorickou křížovou entropii konečného výstupu, kde
$y$ je index správné třídy a $m=\max_i z_i$.

$$
L=-\ln\hat{y}_y=(m-z_y)+\ln\sum_i\exp(z_i-m),\qquad
\delta_o=\frac{\partial L}{\partial z}=\hat{\mathbf y}-\mathbf e_y.
$$

Položme $q_K=W_o^\top\delta_o$, kde $q_k$ označuje gradient předávaný
řetězcem předchozích stavů do $h_k$. Pro kroky v opačném pořadí
se gradient preaktivace získá derivací $\tanh$ po složkách:

$$
\delta_{k+1}=q_{k+1}\odot(\mathbf 1-h_{k+1}\odot h_{k+1}),
\qquad q_k=W_k^\top\delta_{k+1}.
$$

Jeden krok přispěje vnějšími součiny a posunem:

$$
\nabla_{W_k}L=\delta_{k+1}h_k^\top,\quad
\nabla_{U_k}L=\delta_{k+1}h_0^\top,\quad
\nabla_{b_k}L=\delta_{k+1}.
$$

Do kodéru vede řetězcová cesta přes $W_0$ a samostatná cesta z
každého použití $h_0$. Pravidlo součtu je použito před derivací
kodéru. V kroku nula přispěje jak $W_0$, tak $U_0$.

$$
\frac{\partial L}{\partial h_0}=q_0+
  \sum_{k=0}^{K-1}U_k^\top\delta_{k+1},\qquad
\delta_e=\frac{\partial L}{\partial h_0}
  \odot(\mathbf 1-h_0\odot h_0).
$$

$$
\nabla_{W_e}L=\delta_e\mathbf x^\top,\quad
\nabla_{b_e}L=\delta_e,\quad
\nabla_{W_o}L=\delta_o h_K^\top,\quad
\nabla_{b_o}L=\delta_o.
$$

U sdílených parametrů je každý výskyt v rozvinutém výpočtu vstupem
téže proměnné. Řetězové pravidlo proto dává:

$$
\nabla_WL=\sum_k\delta_{k+1}h_k^\top,\quad
\nabla_UL=\sum_k\delta_{k+1}h_0^\top,\quad
\nabla_bL=\sum_k\delta_{k+1}.
$$

Pokud všechny dopředné vrstvy začnou se shodnými parametry rekurzivní
sítě, jsou indukcí shodné stavy a výstupy. Součet dopředných
gradientů jádra odpovídá sdíleným gradientům. Pro $K=1$ jsou shodné
také aktualizace.

### Adam

Pro parametr $\theta$ a dávku $B$ vstupuje do aktualizace průměr
$g_t=B^{-1}\sum_{i=1}^{B}\partial L_i/\partial\theta$. Sdílené
příspěvky se sčítají už při zpracování vzorku. Dávka používá
neměnné váhy a teprve její dokončení posune Adam o jeden krok.

$$
\begin{aligned}
m_t &= \beta_1m_{t-1}+(1-\beta_1)g_t,\
v_t &= \beta_2v_{t-1}+(1-\beta_2)g_t^2,\
\theta_t &= \theta_{t-1}-
\alpha\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\varepsilon}.
\end{aligned}
$$

Momenty začínají na nule. Používáme $\beta_1=0{,}9$, $\beta_2=0{,}999$
a $\varepsilon=10^{-8}$. Obě matice jádra mají každá vlastní
Glorotovu inicializaci podle svých rozměrů, všechny posuny začínají
na nule. Společný seed páruje kodér, dekodér a první dvojici matic
před aktualizací. Modely mají vlastní úložiště.

## Provedení v C a metodika

```mermaid
flowchart LR
    Run["Spouštěč a měření"] --> Data["Dataset · čtení, rozdělení, standardizace"]
    Data --> FFOpt["FF_Optimizer"]
    Data --> ROpt["R_Optimizer"]
    FFOpt --> FF["FF_Network · čtyři sady"]
    ROpt --> R["R_Network · jedna sada"]
    FF --> Run
    R --> Run
    Run --> HAL["HAL · čas a rezidentní paměť"]
```

`Dataset` vlastní všech 150 záznamů v pevném poli. Na hranici
načítání kontroluje tvar, počty tříd, platné hodnoty a nenulovou
směrodatnou odchylku. `dataset_record()` půjčuje další trénovací
záznam podle permutace. Validační a testovací řádky zůstávají pevné.
Modely a Adam používají FP32, výpis průměrných ztrát akumuluje v FP64.
Sítě a optimalizátory mají oddělené moduly v `src/` a veřejné
deklarace v `include/`. Inference zachovává $h_0$ a střídá dva
pracovní vektory. Trénování uchovává pět stavů pro zpětný výpočet.
Hustý kodér i jeho vnější součin zpracují všechny čtyři hodnoty.

Jedna epocha obsahuje všech 90 promíchaných trénovacích záznamů.
Při dávce 16 jsou aktualizace po 16, 16, 16, 16, 16 a 10 vzorcích.
Adam dělí gradient skutečným počtem vzorků. Epochová ztráta váží
průměr každé dávky počtem jejích vzorků. Výchozí běh používá
1 000 epoch a rychlost učení 0,001. Počet epoch, rychlost učení,
dávka a cesta k datům jsou argumenty běhu. Šířka a hloubka jsou
sestavovací konstanty. Příkazy a přípravu lokálního souboru popisuje
[README](../README.md).

CSV vypisuje konfiguraci, seed, epochu, počet vzorků, kumulativní
čistý čas, průběžnou trénovací a validační ztrátu a validační
přesnost. Čas zahrnuje i promíchání. Validace a výpis probíhají
mimo měřený úsek. Finální ukazatele na třech množinách používají
stejné hotové váhy. Linuxový HAL měří monotónní čas a špičku
rezidentní paměti `VmHWM`. Optimalizátor zanikne před inferencí.
Měření inference používá jednu zahřívací a sedm měřených sérií
s opakovanými validačními vstupy. Výstup obsahuje průměrnou
latenci, medián a propustnost vypočtenou z mediánu.

Diagnostika na validační sadě zachovává logity, pravděpodobnosti,
aktivace, podíl $|h|\ge0{,}99$ a rozdělení predikcí podle třídy.
CSV s mezistavy identifikuje vzorek číslem původního řádku.
Dekodér mezistavů slouží k pozorování s pevnými parametry.
Při trénování se ztráta počítá pouze z posledního stavu.

## Ověření

Testy ověřují 150 načtených řádků, mapování tříd, stratifikaci,
disjunktní indexy a shodný normalizační převod všech množin.
Dále ověřují permutaci epochy, hustý výpočet, křížovou entropii,
Adam, skutečnou velikost poslední dávky a počet parametrů.
Nezávislá FP64 centrální diference pro reálné vstupy obou
znamének použila $\varepsilon=10^{-4}$ a toleranci
$2\cdot10^{-6}+2\cdot10^{-4}|g_{64}|$. Maximální absolutní
odchylka byla $1{,}27\cdot10^{-7}$ pro $K=4$ a
$5{,}85\cdot10^{-8}$ pro $K=1$. Kontrola $K=1$ ověřila shodu
výstupů, gradientů a aktualizací včetně Adamových momentů. Při
$K=4$ shodné vrstvy daly stejné výstupy a součty gradientů jádra.

## Naměřené výsledky

Nejdřív byl ověřen dopředný model, potom se stejnou konfigurací
rekurzivní. Oba běhy dokončily 1 000 epoch bez neplatných hodnot.

| Ukazatel | Dopředná síť | Rekurzivní síť |
|---|---:|---:|
| Trénovací ztráta | 0,000059 | 0,000095 |
| Validační ztráta | 0,504850 | 0,411110 |
| Testovací ztráta | 0,309705 | 0,296036 |
| Trénovací přesnost | 90/90 | 90/90 |
| Validační přesnost | 28/30 | 28/30 |
| Testovací přesnost | 29/30 | 29/30 |
| Počet parametrů | 2 243 | 659 |
| Špička rezidentní paměti v MiB | 2,57 | 2,54 |
| Čistý čas trénování v sekundách | 0,368 | 0,404 |
| Průměrná latence inference v µs | 2,33 | 2,33 |

![Trénovací a validační ztráta na Iris](graf-e01-iris.svg)

Trénovací ztráta mezi první a poslední epochou výrazně klesla,
zatímco validační ztráta po svém minimu začala růst. Při konečných
vahách měly na validaci oba modely správně všech deset vzorků
setosa a po devíti vzorcích ze zbývajících dvou tříd.
Rozpor mezi vývojem ztrát odpovídá přeučení nebo příliš
sebevědomým chybným predikcím. Minima validační ztráty slouží
k interpretaci průběhu. Referenční výsledky jsou z poslední epochy.

## Hledání nejmenší šířky

Hloubka $K=4$ a výpočetní rovnice obou sítí zůstaly pevné.
Pro každou šířku $d\in\{1,\ldots,16\}$ jsme použili stejnou
trénovací a validační množinu, 1 000 epoch, dávku 16 a Adam
s rychlostí učení 0,001. Pro každou dvojici šířky a modelu
jsme zkoušeli seedy vah 42–46. Rozdělení i promíchání vzorků
byly shodné. Vyhrazený test se při průzkumu nevyhodnocoval.

Cílem bylo dosáhnout alespoň 27 správných predikcí z 30
na validační množině po 1 000. epoše. Vedle nejmenší šířky,
která uspěla alespoň jednou, rozlišujeme nejmenší šířku
s úspěchem ve všech pěti inicializacích. Druhý údaj
zachycuje citlivost na seed v rámci tohoto protokolu.
Počet parametrů roste s šířkou $d$ podle

$$
P_\mathrm{dop}=8d^2+12d+3,\qquad P_\mathrm{rek}=2d^2+9d+3.
$$

Přehled všech pokusů a příkaz k jejich reprodukci uvádí
[README](../README.md). Závěr se týká této rodiny sítí,
konkrétního rozdělení a kritéria. Jiná hloubka, jiné rozdělení
nebo jiný trénovací postup mohou minimum změnit.

### Výsledky hledání

Celkem proběhlo 160 běhů. V tabulce jsou tři nejmenší šířky.
Zlomky udávají počet inicializací, které splnily limit po
1 000 epochách.

| Šířka | Dopředná, parametry | Dopředná, úspěch | Rekurzivní, parametry | Rekurzivní, úspěch |
|---:|---:|---:|---:|---:|
| 1 | 23 | 2/5 | 14 | 1/5 |
| 2 | 59 | 4/5 | 29 | 5/5 |
| 3 | 111 | 5/5 | 48 | 5/5 |

Při šířce 1 dosáhly oba modely v úspěšných bězích 28 z 30.
Dopředná síť uspěla se seedy 43 a 44, rekurzivní se seedem 46.
Šířka 1 je nejmenší kladná šířka této rodiny. Rekurzivní
varianta při ní potřebuje 56 bajtů parametrů a dopředná
92 bajtů. Úspora činí 39,1 %.

Při požadavku úspěchu ve všech pěti inicializacích má nejmenší
dopředná síť šířku 3 a 111 parametrů, rekurzivní šířku 2
a 29 parametrů. To je 444 a 116 bajtů vah a posunů v FP32,
tedy úspora 73,9 %. Parametry a pracovní vektory pro jednu
predikci zaberou 504 a 164 bajtů. Rozdíl v těchto malých
polích není patrný ve špičce rezidentní paměti celého procesu.

![Úspěšnost jednotlivých šířek a vývoj validační ztráty](graf-e01-iris-sirky.svg)

Menší síť zde může úlohu zvládnout, ale výsledek závisí na
inicializaci. Průzkum vybíral šířku na jediné validační
množině. Zobecnění vybraných šířek na nová data nelze odvodit
z opakování inicializací nad stejným rozdělením.

## Hloubka rekurze při 29 parametrech

Tento experiment ověřuje, zda při pevném počtu parametrů zlepší
více aplikací sdílené transformace validační výsledky. Používá
rekurzivní síť se šířkou 2 a hloubkami $K=1,2,4,8,16,32,64$.
Počet parametrů je vždy 29, z toho 10 v kodéru, 10 v jádru
a 9 v dekodéru. Parametry zabírají 116 bajtů v FP32. S pracovními
vektory pro jednu inferenci jde o 164 bajtů při každé hloubce.
Dopředný výpočet má $14+8K$ hustých akumulací součinu.
Trénovací záznam aktivací a logitů má $8K+20$ bajtů.

Každý z 35 běhů začal od nuly. Pro každou hloubku jsme použili
stejných pět seedů vah 42–46. Při shodném seedu startují modely
ze shodných vah. Rozdělení Iris, pořadí vzorků, 1 000 epoch,
dávka 16 a Adam s rychlostí učení 0,001 zůstaly stejné.
Přesnost a ztrátu porovnáváme po 1 000. epoše. Limit úspěchu
je 27 správných predikcí z 30. Testovací množinu jsme
nevyhodnocovali.

### Výsledky podle hloubky

Latence je medián pěti průměrných latencí z měření jednotlivých
běhů. Čas trénování a ztráty uvádíme rovněž jako mediány.

| Hloubka | Trénovací ztráta | Validační ztráta | Správně z 30, medián [rozsah] | Běhy ≥ 90 % | Čas trénování (s) | Latence inference (µs) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,0122 | 0,2334 | 27 [27–28] | 5/5 | 0,018 | 0,119 |
| 2 | 0,0064 | 0,3116 | 27 [26–28] | 4/5 | 0,024 | 0,157 |
| 4 | 0,0067 | 0,4077 | 27 [27–28] | 5/5 | 0,034 | 0,226 |
| 8 | 0,0082 | 0,4706 | 27 [26–28] | 4/5 | 0,054 | 0,383 |
| 16 | 0,0178 | 0,3920 | 27 [27–27] | 5/5 | 0,097 | 0,694 |
| 32 | 0,1349 | 0,5132 | 26 [22–28] | 2/5 | 0,183 | 1,313 |
| 64 | 0,0976 | 0,2689 | 28 [19–28] | 3/5 | 0,438 | 2,529 |

![Průběhy trénovací a validační ztráty a rozsah konečné přesnosti pro sedm hloubek](graf-e01-iris-hloubky.svg)

Hloubka 1 dosáhla limitu ve všech pěti bězích a měla nejnižší
medián validační ztráty. Hloubka 64 měla nejvyšší medián
přesnosti, zároveň největší rozptyl a přibližně 21krát delší
medián latence. Průběhy u hlubších variant ukazují, že se při
stejném počtu epoch učily pomaleji. Pro tento výsledek mohou
být důležité podmínky optimalizace. Měření neurčuje horní mez
reprezentační schopnosti hlubších variant.

Jednotkové testy prošly pro všech sedm hloubek. Pro $K=4$ se
všech pět průběhů a konečných výsledků shodovalo se samostatným
průzkumem šířky 2. U $K=64$ reprodukoval opakovaný běh se
seedem 46 průběh ztrát i přesnost. Souhrn i jednotlivé
epochové záznamy vznikají v `.cache/linux_x86_64/iris-depths/`.
Reprodukční příkaz je v [README](../README.md).

## Rostoucí hloubka a klesající počet parametrů

Doplňkový experiment mění dvě veličiny zároveň. Hloubku vždy
zdvojnásobí a šířku sníží o jednu složku. Šířka začíná na 7,
aby měla všechna měření různý počet parametrů a poslední síť
měla nejmenší kladnou šířku 1. Sdílené jádro a zbytek architektury
jsou stejné. Pro šířku $d$ a $K$ kroků má síť
$2d^2+9d+3$ parametrů a její dopředný výpočet obsahuje
$7d+2Kd^2$ hustých akumulací součinu.

Protokol zůstává stejný jako v předchozím průzkumu hloubky.
Každý z 35 běhů začal od nuly, opět se seedy vah 42–46.
Použili jsme stejné rozdělení Iris, stejné pořadí vzorků,
1 000 epoch, dávku 16 a Adam s rychlostí učení 0,001.
Limit 27 z 30 vyhodnocujeme po poslední epoše na validaci.
Testovací množinu jsme nevyhodnocovali.

| Hloubka | Šířka | Parametry | Validační ztráta, medián | Správně z 30, medián [rozsah] | Běhy ≥ 90 % | Latence inference (µs) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 164 | 0,2954 | 27 [27–28] | 5/5 | 0,296 |
| 2 | 6 | 129 | 0,4129 | 27 [27–28] | 5/5 | 0,349 |
| 4 | 5 | 98 | 0,3619 | 28 [27–28] | 5/5 | 0,489 |
| 8 | 4 | 71 | 0,6219 | 27 [26–28] | 3/5 | 0,745 |
| 16 | 3 | 48 | 0,5637 | 27 [26–28] | 4/5 | 1,014 |
| 32 | 2 | 29 | 0,5132 | 26 [22–28] | 2/5 | 1,309 |
| 64 | 1 | 14 | 0,4682 | 20 [19–28] | 2/5 | 1,787 |

![Průběhy trénovací a validační ztráty při současné změně hloubky a šířky](graf-e01-iris-hloubka-sirka.svg)

Na této posloupnosti byl nejmenší úspěšný model ve všech
pěti inicializacích model s 98 parametry. Předchozí pokus
ukázal, že síť s 29 parametry a jedním nebo čtyřmi kroky
splnila stejný limit ve všech pěti inicializacích. Volba
kombinace šířky a hloubky je tedy důležitější než tvrzení
o jednoduché kompenzaci.

Dílčí srovnání při zachování šířky poskytuje předchozí průzkum.
U šířky 1 zvýšil přechod ze čtyř na 64 kroků počet úspěchů
z 1/5 na 2/5. Limit navíc překročil seed 43. U šířky 2
změna ze čtyř na 32 kroků snížila počet úspěchů z 5/5 na 2/5.

Ve zkoumané posloupnosti klesla velikost parametrů z 656
na 56 bajtů, zatímco trénovací záznam aktivací a logitů
narostl z 68 na 272 bajtů. Průměrná latence inference
v tabulce je medián pěti průměrných latencí z jednotlivých
běhů. Mezi krajními variantami vzrostla přibližně šestkrát.

Jednotkové testy prošly pro všech sedm kombinací. Překryvy
$K=4,d=5$ a $K=32,d=2$ reprodukovaly trénovací a validační
křivky i konečné výsledky všech pěti předchozích běhů.
Souhrn a jednotlivé epochové záznamy vznikají v
`.cache/linux_x86_64/iris-depth-width/`. Reprodukční příkaz
uvádí [README](../README.md).

## Závěr

Opakovaný průchod stejnou hustou vrstvou se v tomto experimentu
ukázal jako prakticky funkční. Na klasifikaci Iris se rekurzivní
přístup neověřil jako obecně lepší řešení. Sdílení vah snížilo
počet parametrů při srovnatelné přesnosti. Zvyšování hloubky
další úbytek parametrů spolehlivě nekompenzovalo a prodloužilo
inferenční čas.

Rekurzivní síť dosáhla při tomto rozdělení stejné validační i
testovací přesnosti a měla o 70,62 % méně parametrů. Její konečná
křížová entropie byla nižší. Malá testovací sada, jeden seed
inicializace a jediné měření časů omezují zobecnění těchto výsledků
na jiná rozdělení a hodnocení výkonu.

Při snižování šířky dosáhly obě varianty validačního cíle i
s jedinou složkou stavu. Při požadavku úspěchu ve všech pěti
inicializacích měla nejmenší rekurzivní varianta 29 parametrů
a nejmenší dopředná 111. Tyto hranice popisují pozorované
chování při pevném trénovacím rozpočtu a jednom rozdělení dat.

Průzkum hloubky ukazuje, že na tomto rozdělení Iris stačí k
validačnímu cíli i 29parametrová síť s jedním krokem. Vyšší
počet kroků při stejných 29 parametrech nepřinesl soustavné
zlepšení. Výsledek proto nedokládá, že bylo k vyrovnání
přesnosti nutné kompenzovat nižší počet parametrů hloubkou.

Při společném snižování šířky a zvyšování hloubky zůstala
klasifikace s velmi malým modelem v některých inicializacích
možná. Celá posloupnost ale nepotvrdila spolehlivou kompenzaci
úbytku parametrů. Protože se měnily dvě veličiny současně,
je při interpretaci třeba zohlednit i srovnání při stejné šířce.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Ablace | Párové srovnání, kde se mění sdílení parametrů jádra. |
| Stratifikace | Zachování počtů tří druhů v jednotlivých množinách. |
| Standardizace | Odečtení trénovacího průměru a dělení trénovací směrodatnou odchylkou. |
| Kodér | Hustá vrstva, která vytvoří neměnný vstup $h_0$ všech kroků jádra. |
| Sdílená vrstva | Jedna sada vah a posunů používaná opakovaně. |
| Logit | Výstup dekodéru před softmaxem, jedna hodnota na druh. |
| Softmax | Převod logitů na rozdělení pravděpodobností druhů. |
| Křížová entropie | Záporný přirozený logaritmus pravděpodobnosti správné třídy. |
| Adam | Aktualizace využívající průměrný gradient dávky a odhady jeho momentů. |
| Centrální diference | Odhad derivace porovnáním ztrát při stejně velké kladné a záporné perturbaci. |
| Rezidentní paměť | Část paměti procesu v RAM, jejíž špičku hlásí Linux. |
