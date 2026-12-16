# E01 · Sdílení parametrů při sledování ukazatelů

| Údaj | Hodnota |
|---|---|
| Projekt | `004-recursive-nn` |
| Revize | 11 |
| Stav | Implementace a omezená diagnostika ověřeny na Linuxu x86-64. Závěr k posouzení. |

## Cíl a rozsah

E01 zkoumá vliv sdílení parametrů mezi čtyřmi výpočetními kroky na
přesnost, ztrátu a výpočetní nároky. Obě sítě dostávají ve všech krocích
původní stav kodéru a stav předchozího kroku. Řeší stejný vstup stejným
počtem operací. Liší se tím, zda mají čtyři sady parametrů jádra, nebo
jednu opakovaně použitou sadu. Počty parametrů udáváme ve skalárech,
paměť v bajtech nebo MiB, časy v sekundách nebo mikrosekundách.

Dřívější běhy bez přímého vstupu z kodéru a s rozsahem jednoho až čtyř
přechodů zachycují [graf trénování](graf-pointer-chasing-trenovani.svg),
[graf inference](graf-pointer-chasing-inference.svg) a [běh na 100 epoch](graf-pointer-chasing-trenovani-100.svg).
Patří k předchozí architektuře a jiné distribuci úloh.

## Úloha a generátor

Graf má $N=16$ uzlů s právě jedním následníkem $g(i)$ pro každý uzel $i$.
Platí $G_{ij}=1$ právě tehdy, když $g(i)=j$. Je-li $s$ počáteční uzel
a $n$ počet přechodů, je správný výstup $y=g^{(n)}(s)$, kde $g^{(0)}(s)=s$.
Po komponentách je cílem one-hot vektor $\mathbf e_y$. Vstup je
sloupcový vektor $\mathbf x$ délky $N^2+N+1=273$.

$$
\mathbf x=\operatorname{Concat}(\operatorname{Flatten}(G),\mathbf e_s,
\tfrac{n}{16}).
$$

`Dataset` používá vlastní stav SplitMix64. Začátek a jednotlivé
následníky volí rovnoměrně. Grafy připouštějí cykly i hrany do sebe.
Počet $n$ je rovnoměrný na zadaném celočíselném intervalu
$[n_{\min},n_{\max}]\subseteq[0,16]$. Pro šířku intervalu $m$ generátor
odmítá prefix délky $2^{64}\bmod m$ a teprve poté vezme zbytek po dělení.
Každý zbytek má stejně mnoho přijatých reprezentací. Normalizační
jmenovatel zůstává 16 i v diagnostice s pevným nebo užším rozsahem.
Referenční chůze grafem probíhá při označení vzorku, v diagnostice
referenční trasy a v testech.

`Dataset_Record` vlastní pole `X[273]` a `Y[16]`. `dataset_record()`
vrací adresu vloženého záznamu. Obsah vydrží do dalšího volání nad
týmž objektem a adresa do konce jeho životnosti. Volající inicializuje
platný interval a seed. Trénování, validace, test a inicializace vah
mají samostatné stavy. Seed modelu je 42. Trénovací, validační a
testovací seedy jsou postupně `0xa6c172e34b592d08`, `0xcd59b7248a10f63e`
a `0xfe29d876e445c1af`. Obě varianty odebírají stejný trénovací
proud ve stejném pořadí.

## Dopředný výpočet

Označme $d=64$ šířku stavu a $K=4$ počet vnitřních kroků. Vektory
jsou sloupcové. Kodér určí $h_0$, který se pro daný vstup dále nemění.
Dekodér vytvoří logity $z$ z posledního stavu.

$$
h_0=\tanh(W_e\mathbf x+b_e),\qquad
h_{k+1}=\tanh(W_k h_k+U_k h_0+b_k),\qquad
z=W_o h_K+b_o.
$$

Ve feedforward síti má každé $k=0,\ldots,K-1$ vlastní $W_k,U_k,b_k$.
V rekurzivní síti jsou to pro všechna $k$ stejné $W,U,b$. Hloubka
$K$ je nezávislá na $n$. Pravděpodobnost uzlu $i$ je
$\hat y_i=\exp(z_i)/\sum_j\exp(z_j)$. Greedy predikce vybírá největší
logit a při shodě nižší index.

| Část | Matice a vektory | Dopředná síť | Rekurzivní síť |
|---|---|---:|---:|
| Kodér | $W_e\in\mathbb R^{64\times273}, b_e\in\mathbb R^{64}$ | 17 536 | 17 536 |
| Jádro | $W_k,U_k\in\mathbb R^{64\times64}, b_k\in\mathbb R^{64}$ | 33 024 | 8 256 |
| Dekodér | $W_o\in\mathbb R^{16\times64}, b_o\in\mathbb R^{16}$ | 1 040 | 1 040 |
| Celkem | | 51 600 | 26 832 |

Rozdíl je $(K-1)(2d^2+d)$ parametrů. Obě inference provedou
$273d+2Kd^2+Nd=51\,264$ akumulací součinu, 320 volání $\tanh$,
16 exponenciál a skalární výpočet softmaxu. Pro čistou operaci
matice-vektor počítáme jedno násobení a jedno sčítání na akumulaci.
Čas knihovních funkcí se měří, nepřevádí se na odhad FLOP.

## Ztráta a zpětná propagace

Používáme jen kategorickou křížovou entropii konečného výstupu.
Pro $m=\max_i z_i$ platí:

$$
L=-\ln\hat y_y=(m-z_y)+\ln\sum_i\exp(z_i-m),\qquad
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

## Provedení v C a měření

```mermaid
flowchart LR
    R["Spouštěč a měření"] --> D["Generátor Dataset"]
    R --> F["FF_Optimizer"]
    R --> K["R_Optimizer"]
    D -->|Záznam X a Y| F
    D -->|Záznam X a Y| K
    F -->|Vlastní a aktualizuje| FN["FF_Network · čtyři sady"]
    K -->|Vlastní a aktualizuje| KN["R_Network · jedna sada"]
    R --> H["HAL · čas a rezidentní paměť"]
    FN -->|Pět stavů a logity| R
    KN -->|Pět stavů a logity| R
```

Veřejná rozhraní jsou v `include/ff`, `include/recursive` a
`include/dataset`. Moduly mají samostatné zdroje v `src/`. Math
pomocné funkce používají řádková pole a FP32. Ztráty agregujeme v FP64.
Dopředná inference uchovává $h_0$ a střídá dva pracovní vektory.
Dopředný průchod pro trénování uchová všech pět stavů a logity
jednoho vzorku. Zpětný průchod střídá dva vektory gradientů a
akumuluje přímé cesty do třetího. Transponovaný součin prochází
řádky původní matice bez vytváření kopie. Hustý kodér zpracovává
všechny složky včetně skaláru s počtem přechodů.

Trénovací objekt vlastní parametry, gradienty a dvě sady Adamových
momentů v automatickém úložišti. Po trénování a odečtu trénovacího
paměťového maxima se zachová jen model. Inference běží po skončení
životnosti optimalizátoru. Algoritmus používá platné inicializované
objekty, kladnou velikost dávky, konečné FP32 hodnoty a nepřekrývající
se pracovní výstupy. Platformní čas a čtení paměti implementuje
`src/hal_linux_x86_64.c`.

| ID | Výstup a způsob měření |
|---|---|
| M01–M03 | Po každé epoše počty vzorků, kumulativní čistý čas, průměr trénovací ztráty a průběžná validační ztráta. Validace ani výpis se do čistého času nezapočítávají. |
| M04–M07 | Průměrná ztráta a přesnost konečných vah nad přehráním trénovacího proudu a nad validační sadou. |
| M08–M09 | Počet parametrů a paměť jejich FP32 prvků. |
| M10 | `VmHWM` linuxového procesu před zánikem trénovacího objektu. Zahrnuje průběžnou validaci a režii procesu. |
| M11 | Bajty parametrů a vektorů jedné predikce, bez optimalizátoru a časovací sady vstupů. Jde o výpočet obsahu polí, nikoli procesní RSS. |
| M12–M13 | Součet trénovacích časů epoch a podíl počtu vzorků tímto časem. |
| M14–M15 | Medián času jedné predikce a jeho převrácená hodnota. Po zahřátí se sedmkrát měří dopředný průchod předem zakódovanou sadou. |
| M16–M17 | Validační ztráta a přesnost podle počtu přechodů 0–16. Poslední krok je běžná predikce. |
| M18 | Analytické počty dopředných akumulací a operací aktivace a softmaxu. Zpětný průchod uvádí $273d+4Kd^2+2Nd=85\,056$ hustých akumulací. Počet nezahrnuje skalární operace ztráty, derivaci aktivací ani Adamovy aktualizace. |
| M19–M20 | Konečná ztráta a přesnost na rezervovaném testovacím proudu. |

CSV navíc uvádí bajty gradientů, Adamových momentů, skalárního
stavu optimalizátoru, trénovacích aktivací a zpětných pracovních
vektorů. Pro každé $n$ se sledují vnitřní stavy, dekódované výstupy,
podíl $|h|\ge0{,}99$ a rozdělení předpovězených uzlů. Kód skupiny
je přímo $n$. Výstupní dekodér byl trénován pouze na $h_K$.
Čtení mezistavů slouží k diagnostice s pevnými parametry.

## Podmínky a ověření

Výchozí běh používá 1 000 epoch, 4 096 záznamů na epochu,
dávku 64, rozsah 0–16 a rychlost učení 0,0001. Volby pro obě rychlosti
učení i diagnostické rozsahy uvádí [README](../README.md).
Validace a test používají po 4 096 záznamech. Ve všech
diagnostikách jsou stejná hloubka, šířka, FP32 a normalizátor.

`tests/main.c` ověřuje generátor včetně obou mezí a přibližné
rovnoměrnosti, cyklů a reprodukce, ručně určenou trajektorii
s neměnným $h_0$, stabilní ztrátu, parametry, zpětný průchod,
Adam a přeučení 32 různých fixních záznamů. Sestavení se zvláštním
cache pro $K=1$ ověřuje shodu včetně gradientů, obou momentů a
aktualizovaných parametrů. Při $K=4$ se porovnávají gradienty
$W,U,b$, enkodéru a shoda výstupů.

Centrální diference používá samostatnou referenci v FP64,
$\varepsilon=10^{-4}$ a toleranci $2\cdot10^{-6}+2\cdot10^{-4}|g_{64}|$.
Vybrané prvky pokrývají kodér včetně sloupce normalizace, dekodér,
obě matice a posun v každé dopředné vrstvě i všechny typy sdílených
parametrů. Maximální absolutní odchylka byla $1{,}16\cdot10^{-7}$
pro $K=4$ a $3{,}19\cdot10^{-8}$ pro $K=1$. Na fixní sadě po
512 aktualizacích s $\alpha=0{,}01$ dosáhly obě sítě 32/32.
Křížová entropie byla $4{,}22\cdot10^{-5}$ pro dopřednou a
$5{,}41\cdot10^{-5}$ pro rekurzivní síť.

## Výsledky diagnostik

Na Linuxu x86-64, GCC s `-O2`, při $\alpha=0{,}001$ a 6 epochách
na variantu, tedy 24 576 trénovacích vzorcích na běh:

| Diagnostika | Přechody | Dopředná ztráta | Dopředná přesnost | Rekurzivní ztráta | Rekurzivní přesnost |
|---|---|---:|---:|---:|---:|
| D01 | 0 | 0,0075 | 100,00 % | 0,0116 | 100,00 % |
| D02 | 1 | 2,5294 | 17,09 % | 2,5494 | 16,72 % |
| D03 | 2 | 2,4872 | 19,31 % | 2,4971 | 18,77 % |
| D04 | 3 | 2,4326 | 22,85 % | 2,4470 | 21,34 % |
| D05 | 4 | 2,3450 | 27,03 % | 2,3542 | 27,12 % |
| D06 | 0–4 | 2,3300 | 28,27 % | 2,3466 | 27,56 % |
| D07 | 0–16 | 2,3221 | 26,78 % | 2,3361 | 26,54 % |

Hodnoty jsou ze samostatného testovacího proudu. Křivky znázorňují
průměrnou trénovací ztrátu po dokončených epochách, validaci D07
a stejný rozpočet v obou variantách.

![Průběh ztráty v diagnostikách E01](graf-e01-diagnostika.svg)

Největší rozdíl v krátkém běhu nastal mezi nulovým a kladným
počtem přechodů. D01 ověřuje přenos výchozího uzlu. Výsledek
D02 ukazuje, že už první přechod je za těchto podmínek obtížný.
Vyšší přesnost u některých větších počtů může souviset se
strukturou náhodných grafů a není sama o sobě dokladem sledování
trasy. Měření používá jeden seed vah a omezený trénovací rozpočet.
Kompletní běh 1 000 epoch nebyl spuštěn.

## Závěr

Ablace izoluje sdílení parametrů při shodné hloubce a shodných
hustých výpočtech. Rekurzivní jádro zmenšilo model o 24 768
FP32 parametrů. Testy potvrzují gradienty i schopnost obou sítí
přeučit se na fixní sadě. Krátké běhy se samostatnými grafy
potvrdily řešení případu bez přechodu. Výhoda ve schopnosti
řešit nenulové přechody nebo v rychlosti z těchto běhů určena není.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Ablace | Párové srovnání, kde je měněným architektonickým faktorem sdílení parametrů jádra. |
| Pointer chasing | Opakovaná volba následníka aktuálního uzlu v zadaném grafu. |
| Kodér | Hustá vrstva, která vytvoří neměnný vstup $h_0$ všech kroků jádra. |
| Sdílená vrstva | Jedna sada vah a posunů použitá při každém kroku rekurzivního jádra. |
| Logit | Výstup dekodéru před softmaxem, jedna hodnota na uzel. |
| Softmax | Převod logitů na rozdělení pravděpodobností koncového uzlu. |
| Křížová entropie | Záporný logaritmus pravděpodobnosti skutečného cíle. |
| Rejection sampling | Odmítnutí části náhodných hodnot, aby měly všechny přípustné počty přechodů stejnou pravděpodobnost. |
| Centrální diference | Odhad derivace porovnáním ztrát při stejně velké kladné a záporné perturbaci. |
| Adam | Aktualizace využívající průměrný gradient dávky a odhady jeho prvního a druhého momentu. |
| Akumulace součinu | Násobení váhy a vstupu či odchylky se součtem do výstupní hodnoty. |
| Rezidentní paměť | Část paměti procesu v RAM, jejíž špičku při trénování hlásí Linux. |
