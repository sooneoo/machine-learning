# Specifikace experimentu 004-recursive-nn

| Údaj | Hodnota |
|---|---|
| Projekt | `004-recursive-nn` |
| Revize | 10 |
| Stav | Implementováno a ověřeno na Linuxu x86-64, závěr k posouzení |
| Datum | 2026-12-16 |

## Cíl a rozsah

Experiment porovná reprezentační schopnost dopředné sítě a sítě
s rekurzivní smyčkou na úloze *pointer chasing*. V první etapě mají oba
modely čtyři navazující výpočetní kroky mezi kodérem a dekodérem.
Výzkumná otázka zní, zda opakované použití jedné vrstvy dokáže na
stejné úloze dosáhnout srovnatelné validační ztráty jako čtyři samostatně
parametrizované vrstvy. První etapa fixuje hloubku výpočtu i počet vah
v maticích každé varianty. Měření porovná průběh učení, výslednou
ztrátu, paměťové nároky, počet parametrů a rychlost inference.
Samostatná analýza se zaměří na to, jak se během inference mění
vnitřní reprezentace řešení.

## Matematická úloha

Nechť $N=16$ je počet uzlů a $I=\{0,\ldots,N-1\}$ množina jejich
indexů. Následnická funkce $p\colon I\to I$ přiřazuje každému uzlu
jednoho následníka. Orientovaný graf úlohy má tedy právě jednu
odchozí hranu na uzel. Pro počáteční uzel $s\in I$ a nezáporný celý
počet přechodů $k$ se hledá koncový uzel $y$.

$$
i_0=s,\qquad i_{t+1}=p(i_t)\quad (0\leq t<k),\qquad y=i_k.
$$

Výsledek každého kroku určuje, na kterou položku se podíváme v dalším
kroku. Pro tabulku $p=(2,0,1)$, počáteční index $s=0$ a $k=2$ vede
posloupnost $0\to2\to1$ k výsledku $y=1$. Příklad používá tři uzly
pro názornost.

## Vstup a výstup

Oba modely přijímají stejný vektor $\mathbf{x}\in\mathbb{R}^{273}$.
Jeho části následují v tomto pořadí.

| Část | Délka | Význam |
|---|---:|---|
| Orientovaný graf | $N^2=256$ | Po jednom one-hot vektoru délky $N$ pro každý zdrojový uzel. Prvek $A_{ij}$ je $1$ právě tehdy, když $p(i)=j$. |
| Počáteční uzel | $N=16$ | One-hot vektor $\mathbf{e}_s$. |
| Počet přechodů | $1$ | Hodnota $k/4$, kde $k\in\{1,2,3,4\}$. |

Výstupem obou modelů je vektor pravděpodobností
$\hat{\mathbf{y}}\in\mathbb{R}^{16}$. Každá složka odpovídá jednomu
kandidátovi na koncový uzel. Správný uzel $y$ vyjadřuje cílový
one-hot vektor $\mathbf{e}_y$.

## Architektury modelů

### Dopředné vyhodnocení

Označme $d=N^2+N+1=273$ rozměr vstupu, $K=64$ rozměr vnitřního
stavu a $T=4$ počet vnitřních kroků. Pro každou variantu značí
$W_E\in\mathbb{R}^{K\times d}$ její matici vah kodéru a
$W_D\in\mathbb{R}^{N\times K}$ její matici vah dekodéru. Vektory
$\mathbf{b}_E\in\mathbb{R}^K$ a $\mathbf{b}_D\in\mathbb{R}^N$
značí případné aditivní posuny. Varianta bez posunů používá v rovnicích
nulové vektory a tyto členy netrénuje.
$\mathbf{a}_t$ je vektor hodnot před aktivací a $\mathbf{h}_t$ stav
po aplikaci $\tanh$ po složkách.

V obou modelech proběhne nejprve kodér a po $T$ krocích dekodér.

$$
\begin{aligned}
\mathbf{a}_0 &= W_E\mathbf{x}+\mathbf{b}_E, &
\mathbf{h}_0 &= \tanh(\mathbf{a}_0),\\
\mathbf{z} &= W_D\mathbf{h}_T+\mathbf{b}_D, &
\hat{y}_j &= \frac{\exp(z_j)}{\sum_{\ell\in I}\exp(z_\ell)}
\qquad (j\in I).
\end{aligned}
$$

V dopředné síti má každý krok vlastní parametry $W_t\in\mathbb{R}^{K\times K}$
a případně $\mathbf{b}_t\in\mathbb{R}^K$. V rekurzivní síti se ve všech
krocích použije tatáž matice $W_R\in\mathbb{R}^{K\times K}$ a případně
tentýž vektor $\mathbf{b}_R\in\mathbb{R}^K$.

$$
\begin{aligned}
\mathbf{a}^{\mathrm{dop}}_t
  &= W_t\mathbf{h}^{\mathrm{dop}}_{t-1}+\mathbf{b}_t,
& \mathbf{h}^{\mathrm{dop}}_t &= \tanh(\mathbf{a}^{\mathrm{dop}}_t),\\
\mathbf{a}^{\mathrm{rek}}_t
  &= W_R\mathbf{h}^{\mathrm{rek}}_{t-1}+\mathbf{b}_R,
& \mathbf{h}^{\mathrm{rek}}_t &= \tanh(\mathbf{a}^{\mathrm{rek}}_t),
\qquad t=1,\ldots,T.
\end{aligned}
$$

Každý model používá svůj stav kodéru $\mathbf{h}_0$ a vlastní dekodér.
Rekurzivní výpočet provede $T$ aplikací vrstvy pro každý vstup. Počet
přechodů $k$ je součástí vstupu a určuje správný cílový uzel v grafu.

```mermaid
flowchart LR
    X["Vstupní vektor (273)"] --> E1["Kodér s tanh (273 → 64)"]
    X --> E2["Kodér s tanh (273 → 64)"]
    subgraph F["Dopředná síť"]
        E1 --> W1["Hustá vrstva W1 s tanh (64 → 64)"]
        W1 --> W2["Hustá vrstva W2 s tanh (64 → 64)"]
        W2 --> W3["Hustá vrstva W3 s tanh (64 → 64)"]
        W3 --> W4["Hustá vrstva W4 s tanh (64 → 64)"]
        W4 --> D1["Dekodér (64 → 16)"]
    end
    subgraph R["Síť s rekurzivní smyčkou"]
        E2 --> T["Sdílená hustá vrstva s tanh (64 → 64)"]
        T -->|Předchozí stav| T
        T -->|Po čtvrté aplikaci| D2["Dekodér (64 → 16)"]
    end
    D1 -->|Logity| Y1["Softmax (16)"]
    D2 -->|Logity| Y2["Softmax (16)"]
```

| Počet vah v maticích | Dopředná síť | Rekurzivní síť |
|---|---:|---:|
| Kodér a dekodér | 18 496 | 18 496 |
| Zpracování vnitřní reprezentace | 16 384 | 4 096 |
| Celkem | 34 880 | 22 592 |

Tabulka uvádí počty vah. Implementace navíc trénuje jeden aditivní
posun na každý výstup husté vrstvy. Dopředná síť má celkem 35 216
parametrů a rekurzivní síť 22 736. Oba modely provedou
stejný počet násobení ve vnitřních hustých vrstvách. Při shodných
parametrech kodéru a dekodéru a při $W_t=W_R$ a
$\mathbf{b}_t=\mathbf{b}_R$ pro každý krok mají obě sítě shodný
počáteční stav i stejný přechod. Indukcí jsou tedy shodné všechny
jejich stavy, logity i pravděpodobnosti. Samostatná parametrizace
dopředného modelu umožňuje v každém kroku zvolit jinou transformaci.
Srovnatelnost validační ztráty po trénování je třeba ověřit.

## Ztráta a gradienty

Ztráta na jednom záznamu je kategorická křížová entropie cílového
vektoru $\mathbf{e}_y$ a predikce $\hat{\mathbf{y}}$. Její gradient
vzhledem k logitům označíme $\boldsymbol{\delta}_D$.

$$
L=-\sum_{j\in I}(\mathbf{e}_y)_j\ln\hat{y}_j=-\ln\hat{y}_y,\qquad
\boldsymbol{\delta}_D=\nabla_{\mathbf{z}}L=\hat{\mathbf{y}}-\mathbf{e}_y.
$$

### Zpětný průchod

Označme $\boldsymbol{\delta}_t=\nabla_{\mathbf{a}_t}L$ gradient
podle hodnot před aktivací a $M_t$ matici použitou v kroku $t$.
Pro dopředný model je $M_t=W_t$, pro rekurzivní model je $M_t=W_R$.
Značka $\odot$ označuje násobení po složkách a $\mathbf{1}$ vektor
jedniček délky $K$. Derivaci $\tanh$ lze vypočítat ze stavu po
aktivaci jako $\mathbf{1}-\mathbf{h}_t\odot\mathbf{h}_t$.

$$
\begin{aligned}
\boldsymbol{\delta}_T
  &= (W_D^\top\boldsymbol{\delta}_D)\odot
     (\mathbf{1}-\mathbf{h}_T\odot\mathbf{h}_T),\\
\boldsymbol{\delta}_t
  &= (M_{t+1}^\top\boldsymbol{\delta}_{t+1})\odot
     (\mathbf{1}-\mathbf{h}_t\odot\mathbf{h}_t),
     \qquad t=T-1,\ldots,0.
\end{aligned}
$$

Gradienty matic jsou vnější součiny vektoru gradientu před aktivací
a vstupu příslušné vrstvy. Gradient případného posunu je přímo
vektor gradientu před aktivací. Matice gradientů má stejné
uspořádání jako matice vah a její prvek je
$(\nabla_W L)_{ji}=\frac{\partial L}{\partial W_{ji}}$.

$$
\begin{aligned}
\nabla_{W_D}L &= \boldsymbol{\delta}_D\mathbf{h}_T^\top,
& \nabla_{\mathbf{b}_D}L &= \boldsymbol{\delta}_D,\\
\nabla_{W_E}L &= \boldsymbol{\delta}_0\mathbf{x}^\top,
& \nabla_{\mathbf{b}_E}L &= \boldsymbol{\delta}_0,\\
\nabla_{W_t}L &= \boldsymbol{\delta}_t\mathbf{h}_{t-1}^\top,
& \nabla_{\mathbf{b}_t}L &= \boldsymbol{\delta}_t
  \qquad (t=1,\ldots,T;\ \text{dopředná síť}),\\
\nabla_{W_R}L &= \sum_{t=1}^{T}\boldsymbol{\delta}_t\mathbf{h}_{t-1}^\top,
& \nabla_{\mathbf{b}_R}L &= \sum_{t=1}^{T}\boldsymbol{\delta}_t
  \qquad (\text{rekurzivní síť}).
\end{aligned}
$$

Zpětný průchod rekurzivní sítí prochází rozvinutím všech čtyř
aplikací vrstvy. Součet příspěvků je gradient jediné sady sdílených
parametrů. Při shodných parametrech podle testu ekvivalence tedy
odpovídá součtu gradientů čtyř dopředných vrstev.

### Dávková ztráta a aktualizace Adamem

Pro dávku $B$ záznamů, kde $B\geq1$, je $L^{(q)}$ ztráta na
$q$-tém záznamu. Všechny predikce a gradienty dávky vzniknou
se stejnými parametry. Pro jeden trénovatelný skalární parametr
$\theta$ počítáme

$$
J=\frac{1}{B}\sum_{q=1}^B L^{(q)},\qquad
g_{\theta,r}=\frac{\partial J}{\partial\theta}
           =\frac{1}{B}\sum_{q=1}^B\frac{\partial L^{(q)}}{\partial\theta}.
$$

Index $r=1,2,\ldots$ počítá aktualizace po dávkách. Stejně jako
v `003-dense` Adam pro každý parametr udržuje první moment $m$ a
druhý moment $v$, oba s nulovou počáteční hodnotou. Aktualizaci
určuje průměrný gradient dávky a jeho čtverec.

$$
\begin{aligned}
m_{\theta,r} &= \beta_1m_{\theta,r-1}+(1-\beta_1)g_{\theta,r},\\
v_{\theta,r} &= \beta_2v_{\theta,r-1}+(1-\beta_2)g_{\theta,r}^2,\\
\hat{m}_{\theta,r} &= \frac{m_{\theta,r}}{1-\beta_1^r}, &
\hat{v}_{\theta,r} &= \frac{v_{\theta,r}}{1-\beta_2^r},\\
\theta_r &= \theta_{r-1}-\alpha
  \frac{\hat{m}_{\theta,r}}{\sqrt{\hat{v}_{\theta,r}}+\varepsilon}.
\end{aligned}
$$

$\beta_1$ a $\beta_2$ řídí vyhlazení momentů, korekce jmenovatelů
kompenzuje nulový počáteční stav a kladné $\varepsilon$ umožňuje
aktualizaci i při nulovém druhém momentu. $\alpha$ je rychlost učení.
Sdílená vrstva má jednu sadu momentů a aktualizuje se jednou za dávku.

## Architektura programu

Z `003-dense` přebíráme rozdělení na spouštěč, síť a optimalizátor.
Spouštěč řídí běh experimentu a měření. Síť drží parametry a provádí
dopředný výpočet. Optimalizátor počítá gradienty a aktualizuje parametry
své sítě. Podle `003-dense` vlastní optimalizátor síť jako vložený
člen. Volání `ff_optimizer_init` a `r_optimizer_init` inicializují
objekty v paměti volajícího. Rozhraní sítí poskytují výpočet
logitů, pravděpodobností a úplného dopředného záznamu. Optimalizátory
poskytují zvlášť funkci `*_optimizer_backward` pro jednu dávku a
`*_optimizer_update` pro její následnou aktualizaci.

| Modul | Zdrojový soubor | Odpovědnost |
|---|---|---|
| `FF_Network` | `src/ff_network.c` | Parametry a dopředný výpočet dopředné sítě. |
| `FF_Optimizer` | `src/ff_optimizer.c` | Trénování `FF_Network` nad záznamy z `Dataset`. |
| `R_Network` | `src/r_network.c` | Parametry a dopředný výpočet rekurzivní sítě. |
| `R_Optimizer` | `src/r_optimizer.c` | Trénování `R_Network` nad záznamy z `Dataset`. |
| `Dataset` | `src/dataset.c` | Generování grafu, počátečního uzlu, počtu přechodů a správného cíle. |

Dvojice modulů pro dopředný a rekurzivní model jsou vzájemně nezávislé.
Společný je modul `Dataset` a formát jeho záznamu. V `003-dense` dostával
optimalizátor připravená pole vstupů a cílů. Zde dostane objekt
`Dataset` a vyžádá si z něj jednotlivé záznamy. Síť dostává přímo
vektor `X`, takže nezávisí na generátoru. Rozhraní modulů jsou
v `include/ff/`, `include/recursive/` a `include/dataset/`.

```mermaid
classDiagram
    direction LR
    class Runner["Spouštěč"]
    Runner : +main()
    note for Runner "Šest měřicích funkcí a diagnostický průchod v src/main.c"
    class FF_Network
    class FF_Optimizer
    class R_Network
    class R_Optimizer
    class Dataset {
        +Dataset_Record record
        +dataset_record()
    }
    class Dataset_Record {
        +float X[273]
        +float Y[16]
    }
    Runner ..> FF_Optimizer : řídí trénování
    Runner ..> R_Optimizer : řídí trénování
    Runner ..> Dataset : připravuje generátor
    FF_Optimizer ..> FF_Network : předává X a aktualizuje parametry
    R_Optimizer ..> R_Network : předává X a aktualizuje parametry
    FF_Optimizer ..> Dataset : vyžádá si X a Y
    R_Optimizer ..> Dataset : vyžádá si X a Y
    Dataset "1" *-- "1" Dataset_Record : vlastní záznam
```

### Rozhraní generátoru

`Dataset_Record` má dvě pole typu `float`. Při $N=16$ má `X`
273 hodnot uspořádaných podle oddílu Vstup a výstup. Pole `Y` je
one-hot vektor délky 16 s jedničkou na pozici správného koncového uzlu.

```c
typedef struct {
    float X[N * N + N + 1];
    float Y[N];
} Dataset_Record;

Dataset_Record *dataset_record(Dataset *self);
```

`dataset_record` je jediná veřejná funkce modulu. Očekává platný
ukazatel na inicializovaný `Dataset`. Při každém volání vygeneruje
náhodný graf, počáteční uzel a počet přechodů. Cíl spočítá provedením
zadaného počtu přechodů podle následnické funkce. Zakódovaný vstup
a cíl zapíše do členu `self->record` a vrátí `&self->record`.
Výsledky dvou náhodných vygenerování se mohou shodovat.

`Dataset` vlastní jediný záznam jako vložený člen. Funkce předává
ukazatel na něj bez kopírování celé struktury. Optimalizátor použije
`X` přímo pro dopředný výpočet a `Y` jako cíl. Obě pole spotřebuje
před dalším voláním `dataset_record` nad stejným objektem. Další
volání přepíše obsah na stejné adrese. Po skončení životnosti
`Dataset` pozbývá platnosti i ukazatel na jeho záznam.

Volající inicializuje `Dataset` nastavením členu `rng_state`.
SplitMix64 losuje ze samostatné posloupnosti každého objektu.
Počáteční uzel a každý následník mají rovnoměrné rozdělení mezi
16 uzlů a počet přechodů rovnoměrné rozdělení mezi jeden až
čtyři. Graf může obsahovat cykly i hrany uzlu do sebe. Trénování
používá seed `0xa6c172e34b592d08` a validace `0xcd59b7248a10f63e`.
Obě varianty používají pro trénování stejný začátek trénovací
posloupnosti. Delší běh na ni navazuje dalšími záznamy ze stejného
generátoru. Validační posloupnost zůstává stejná. Kontrola přehráním
potvrdila 409 600 unikátních trénovacích grafů a 4 096 unikátních
validačních grafů bez průniku.

### Numerický výpočet výstupu a ztráty

Pro výpočet softmaxu se od všech logitů odečte jejich maximum
$m=\max_{j\in I}z_j$. Tím zůstane softmax matematicky stejný
a argumenty exponenciál budou nekladné. Následující rovnice vyjadřuje
ztrátu přímo pomocí logitů.

$$
L=(m-z_y)+\ln\!\left(\sum_{j\in I}\exp(z_j-m)\right).
$$

Tento tvar dává konečnou hodnotu i po zaokrouhlení vypočtené
pravděpodobnosti správné třídy na nulu, pokud je samotná ztráta
v použitém formátu reprezentovatelná.

### Uložení modelu a pracovní paměť

Z `003-dense` přebíráme pevná souvislá pole typu `float`. Váha
`weights[j][i]` spojuje vstup `i` s výstupem `j`. Položky jednoho
řádku matice jsou v paměti vedle sebe. Výchozí skalární dopředný
výpočet prochází po řádcích, spočítá skalární součin a u kodéru
a vnitřních vrstev použije `tanhf`. Pro softmax a ztrátu použije
posunuté logity a funkce `expf` a `logf`.

| Část sítě | Logické rozměry polí vah v C |
|---|---|
| Kodér obou variant | `[K][INPUT_COUNT]`, kde `INPUT_COUNT` je 273 |
| Vnitřní vrstvy `FF_Network` | `[T][K][K]`, vnější index vybírá jednu ze čtyř matic |
| Vnitřní vrstva `R_Network` | `[K][K]`, všechny kroky používají tutéž matici |
| Dekodér obou variant | `[N][K]` |

Každá matice je v C ploché pole v řádkovém pořadí. V dopředné
síti tvoří prostřední vrstvy čtyři taková pole.

Optimalizátor má vedle modelu pole akumulovaných gradientů a dvě pole
momentů se stejnou strukturou jako parametry příslušné sítě. Pro $P$
trénovatelných skalárů tedy tyto čtyři sady dohromady obsahují $4P$
hodnot typu `float`. K nim patří skalární stav Adamu a pracovní
data jednoho vzorku. Špička rezidentní paměti procesu se zjistí
samostatným měřením.

Spouštěč vytvoří stav vybrané varianty v automatickém objektu se
sjednoceným úložištěm pro obě varianty. Inicializace sestaví síť
přímo v objektu optimalizátoru bez mezilehlé kopie parametrů.
Model, generátor a trénovací pracovní pole mají pevnou velikost.

Podle `003-dense` si trénovací dopředný průchod ponechá stav po
aktivaci. Zde je to pole `[T + 1][K]`, které obsahuje stav kodéru
a všech čtyř kroků. Z těchto hodnot lze určit derivaci `tanh`
bez ukládání hodnot před aktivací. Stačí pracovní data pro jeden
vzorek, protože zpětný výpočet ho zpracuje před vyžádáním dalšího
záznamu z `Dataset`. Diagnostika může použít stejné uložené stavy.
Při běžné inferenci se střídají dva vektory délky `K`.
Vrstva čte celý předchozí stav a zapisuje do druhého vektoru.
Dva vektory omezí pracovní paměť inference na $2K$ hodnot pro vnitřní
stavy. Ověření porovná její výstup s průchodem, který uchovává
všechny stavy.

### Provedení trénovací dávky

Z `003-dense` přebíráme oddělený výpočet gradientů dávky a následnou
aktualizaci parametrů. Spouštěč předá optimalizátoru inicializovaný
`Dataset` a počet záznamů dávky. Optimalizátor vynuluje součty gradientů
a pro každý záznam provede dopředný a hned poté zpětný průchod.
Příspěvky přičte přímo do příslušných polí. Rekurzivní průchod
použije při všech čtyřech krocích totéž pole gradientů sdílené
vrstvy. Na konci zpětného průchodu se ztráta vydělí skutečným
počtem vzorků. Akumulované gradienty se násobí převráceným počtem
vzorků přímo při průchodu Adamem.

Při zpětném součinu $M_t^\top\boldsymbol{\delta}_t$ se prochází
uložené řádky matice $M_t$. Pro každý řádek se jeho hodnoty
vynásobí příslušnou složkou $\boldsymbol{\delta}_t$ a přičtou do
výstupního vektoru. Operace tak používá původní rozložení vah
a pomocný vektor místo kopie transponované matice.

Při aktualizaci Adamem začínají mocniny $\beta_1^r$ a $\beta_2^r$
na jedné. Při každém kroku se jednou vynásobí příslušným $\beta$,
stejně jako v `003-dense/src/adam.c`. Převrácené korekční činitele
se vypočtou jednou pro celou dávku. Průchod poli pak pro každý
parametr načte jeho gradient, upraví oba momenty a aktualizuje
váhu pomocí `sqrtf`. Tím je počet aktualizací sdílené vrstvy stejný
jako počet dávek.

Výpočetní funkce očekávají platný inicializovaný objekt, konečné
vstupy a parametry a u trénování kladný počet vzorků. Výstupní
a pracovní vektory musí mít předepsanou délku. Platnost ukazatelů
a velikosti se zajišťují při vytvoření objektů nebo při převzetí
vstupu. Časovač a zjištění špičkové rezidentní paměti budou
oddělené od modelů za platformním rozhraním s implementací
v `src/hal_linux_x86_64.c`.

### Možnosti zrychlení kodéru

Výchozí hustý výpočet pro každý výstup projde všech $d=273$ složek
vstupu. Pokud se využije struktura one-hot, lze pro každý vstupní
záznam jednou nalézt indexy nenulových položek v grafu i index
počátečního uzlu. Označme $\kappa$ normalizovaný počet přechodů
a $r$ index výstupu kodéru. Při uložení grafu po řádcích má stejný
vážený součet tvar

$$
(\mathbf{a}_0)_r=(\mathbf{b}_E)_r
  +\sum_{i\in I}(W_E)_{r,\,iN+p(i)}
  +(W_E)_{r,\,N^2+s}
  +\kappa(W_E)_{r,\,N^2+N}.
$$

Hustá verze má jednoduchý souvislý přístup k matici a poskytuje
referenci pro obě varianty. Verze využívající one-hot kódování
sníží počet použitých členů na $N+2=18$ na výstup kodéru. Vyžaduje
průchod zakódovaným vstupem a nepřímý přístup k vybraným vahám.
Měřená verze používá souvislý hustý výpočet. Varianta využívající
one-hot strukturu zůstává otevřená pro srovnání na shodných vstupech
s kontrolou výstupů a gradientů kodéru.

## Spouštění

Projekt má jeden spustitelný program. Cíle `make forward`
a `make recursive` jej spouštějí s příslušným přepínačem příkazové
řádky. `main()` v `src/main.c` podle přepínače zavolá funkci
pro zvolenou variantu. Oba cíle používají stejná pravidla sestavení.
Volba varianty přes cíle Make je pro tento experiment výslovně
zvolenou výjimkou z výchozího postupu repozitáře.

Spouštěč v `src/main.c` má samostatnou měřicí funkci pro každý
ze šesti ukazatelů. Měřicí funkce volají rozhraní příslušné sítě
a optimalizátoru.

## Podmínky trénování

| Nastavení | Referenční měření obou variant pro 100 epoch |
|---|---|
| Algoritmus aktualizace | Adam |
| Rychlost učení $\alpha$ | $0{,}001$ |
| Počet epoch | 100 |
| Záznamů na epochu | 4 096 |
| Záznamů v dávce | 64 |
| Aktualizací za běh | 6 400 |
| Validační záznamy | 4 096 |
| Počet vnitřních kroků na jeden vstup | 4 |

Koeficienty Adamu jsou z experimentu `003-dense`, $\beta_1=0{,}9$,
$\beta_2=0{,}999$ a $\varepsilon=10^{-8}$. Počáteční posuny jsou
nulové. Každá matice dostane rovnoměrně rozdělené váhy na intervalu
$[-a,a)$, kde $a=\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})}$
je Glorotova mez a $n_{\mathrm{in}}$, $n_{\mathrm{out}}$ jsou její
vstupní a výstupní rozměry. Obě varianty použijí seed vah 42.
Počáteční kodér, dekodér a první vnitřní matice jsou mezi běhy
shodné. Zbývající dopředné matice mají vlastní náhodné tahy.

Vzorky vznikají průběžně. Optimalizátor zpracuje dávku s jediným
záznamem v paměti a s průběžným součtem gradientů. Původní běh
použil $\alpha=0{,}1$ a deset epoch. Kontrolní běhy se stejnou
inicializací a stejnými deseti epochami ověřily vliv nižší rychlosti
učení.

## Metodika srovnání

Obě varianty dostanou stejnou posloupnost trénovacích záznamů, stejnou
velikost dávky a stejný počet aktualizací. Použijí společnou validační
množinu vyhrazenou pro hodnocení. Čas a paměť se měří na stejném
stroji se stejnou konfigurací sestavení a numerickou přesností.

| Ukazatel | Způsob měření |
|---|---|
| Rychlost učení | Po každé epoše ihned vypsat průměr ztrát vzorků v okamžiku jejich zpracování, kumulativní počet záznamů a součet dob trénování dokončených epoch v sekundách. Čas zahrnuje generování záznamů, dopředný a zpětný výpočet a aktualizace Adamu. Výpis a závěrečné vyhodnocení proběhnou mimo měřený úsek. |
| Špičková paměť při trénování | Zaznamenat maximum rezidentní paměti procesu v samostatném běhu varianty od inicializace do konce trénování. Uvést hodnotu v MiB ($1\,\mathrm{MiB}=2^{20}\,\mathrm{B}$). Hodnota zahrnuje síť, gradienty, stav Adamu, pracovní data i režii procesu. |
| Počet parametrů | Sečíst všechny trénovatelné váhy a případné aditivní posuny. Parametry sdílené vrstvy počítat jednou. Pole gradientů a momentů Adamu patří do spotřeby paměti. |
| Konečná trénovací ztráta | Po poslední epoše přehrát stejnou posloupnost trénovacích záznamů a spočítat průměrnou křížovou entropii s konečnými vahami, bez aktualizací. |
| Konečná validační ztráta | Se stejnými konečnými vahami spočítat průměrnou křížovou entropii na předem určených validačních záznamech, bez aktualizací. |
| Rychlost inference | Pro oba natrénované modely použít stejné předem zakódované vstupy a měřit dopředný průchod po jednom záznamu, včetně softmaxu. Po zahřátí zopakovat měření celé sady a uvést medián průměrných dob na záznam v mikrosekundách. Generování vstupů a výpis proběhnou mimo měřený úsek. |

Funkce pro průběh učení a špičkovou paměť sledují tentýž trénovací
běh. Funkce pro počet parametrů vychází přímo ze struktury sítě.
Tři funkce pro konečnou trénovací ztrátu, konečnou validační ztrátu
a rychlost inference vyhodnocují hotový model s pevnými parametry.

Průměr ztrát zaznamenaných během epochy zahrnuje predikce z různých
stavů vah. Konečná trénovací ztráta se vyhodnotí zvlášť s jediným
stavem vah. Posloupnost trénovacích záznamů musí být reprodukovatelná,
aby ji oba běhy i konečné vyhodnocení mohly přehrát i bez uložení
všech záznamů do paměti.

Spouštěč zapíše hlavičku CSV před trénováním a po každé dokončené
epoše vypíše a vyprázdní výstupní buffer. Řádky jsou dostupné i
při čtení výstupu přes rouru. Závěrečný souhrn následuje po
trénování a vyhodnocení.

Časy vycházejí z monotónních hodin. Špičku rezidentní paměti
získává linuxový HAL z hodnoty `VmHWM` v `/proc/self/status`
bezprostředně po trénování. Měření využilo Linux x86-64, Intel
Core i7-3537U, GCC 16.2.1 s `-O2` a přidělení k logickému CPU 0
pomocí `taskset`. V původním desetiepochovém experimentu se každá
varianta změřila pětkrát od stejné inicializace, s pořadím variant
střídaným mezi dvojicemi. Pro ověření nového nastavení proběhlo jedno
měření každé varianty.
Při měření inference se použilo 128 předem zakódovaných vstupů,
24 průchodů sadou na opakování, jedno zahřátí a sedm měřených
opakování. Čas zahrnuje i kontrolní součet vybraných výstupů.

## Analýza průběhu inference

Dopředná síť může v jednotlivých vrstvách postupně měnit reprezentaci
grafu a zvýrazňovat rysy důležité pro cílový uzel. Síť se sdílenou
vrstvou může opakovaným použitím stejné transformace buď sledovat
průběžné uzly, nebo zpřesňovat odhad konečného cíle. Jde o hypotézy.
Celý vstup je dostupný už kodéru a čtyři kroky modelu samy o sobě
neurčují, kolik přechodů v grafu model uvnitř výpočtu provede.

Samostatná diagnostická funkce v `src/main.c` vyhodnotí natrénovaný
model zvolené varianty. Oba běhy použijí stejné předem vybrané
záznamy ve stejném pořadí. Pro každý vzorek se zaznamená graf,
počáteční uzel $s$, počet přechodů $k$ a referenční posloupnost
$i_0,\ldots,i_k$. Diagnostika zachytí stav $\mathbf{h}_0$
po kodéru, stavy $\mathbf{h}_1,\ldots,\mathbf{h}_4$ po jednotlivých
krocích, konečné logity a výstup po softmaxu. Pět stavů znamená
$5K=320$ hodnot typu `float` na vzorek a model, vedle vstupu a výstupu.
Diagnostika běží odděleně od měření rychlosti a paměti. Formát
záznamu je CSV. Souhrn používá celou validační množinu a úplné
vektory se ukládají pro první čtyři vzorky každé délky trasy.
Souhrn navíc počítá podíl aktivací v oblasti $|h|\geq0{,}99$
a četnosti konečných predikcí jednotlivých uzlů.

### Možnosti vyhodnocení mezistavů

| Postup | Co lze vyčíst | Náklady a omezení |
|---|---|---|
| Záznam aktivací | Ukáže, jak výrazně se stav mezi kroky mění. Lze sledovat například vzdálenost $\lVert\mathbf{h}_t-\mathbf{h}_{t-1}\rVert_2$ ve sdílené vrstvě. | Stačí jeden dopředný průchod na vzorek a uložení stavů. Číselná podobnost složek mezi různými vrstvami nebo sítěmi sama o sobě neurčuje jejich význam. |
| Použití výstupního dekodéru na každý mezistav | Ukáže, od kterého kroku dává stávající dekodér vysokou pravděpodobnost správnému cíli. | Na každý dodatečný stav připadá jeden malý dopředný výpočet. Dekodér byl trénován pouze na posledním stavu, takže nízká pravděpodobnost v raném kroku sama nestačí k závěru o obsahu stavu. |
| Lineární sonda nad každým mezistavem | Změří, jak spolehlivě lze ze stavu předpovědět konečný cíl $i_k$ nebo zvolený mezilehlý uzel $i_j$. | Vyžaduje samostatné trénování malých klasifikátorů na CPU. Všechny sondy potřebují srovnatelnou kapacitu a oddělené hodnocení. Úspěšná sonda ukazuje čitelnost informace, její využití sítí zůstává otevřené. |

První analýza používá výstupní dekodér na všech pěti stavech.
Pro každý krok porovnává průměrnou
křížovou entropii vůči konečnému cíli na stejných vzorcích obou
modelů. Pro ověření vztahu mezi kroky sítě a navštívenými uzly
navrhujeme doplnit lineární sondy. Úspěšnost každé sondy bychom
měřili zvlášť pro jednotlivé hodnoty $k$ a pouze pro existující
cíle $0\leq j\leq k$. Úspěšnost sond po kodéru slouží jako výchozí
stav. U opakujících se uzlů může několik kroků odkazovat na stejný
uzel, proto takové případy při interpretaci odlišíme.

Pokles ztráty při čtení mezistavů výstupním dekodérem by podpořil
hypotézu postupného zpřesňování odhadu. Postupný posun čitelnosti
od $i_0$ k $i_k$ by podpořil hypotézu sledování trasy. K určení,
zda síť určitou složku stavu
pro predikci skutečně využívá, by bylo třeba samostatně ověřit
dopad zásahu do stavu. Lineární sondy zůstávají možností další etapy.

## Návrh ověření

- Dekódovat graf a počáteční uzel z vygenerovaného `X`, ověřit one-hot
  kódování a nezávisle zkontrolovat, že `Y` označuje uzel dosažený
  po zadaném počtu přechodů.
- Ověřit, že opakovaná volání nad jedním objektem vracejí adresu jeho
  vloženého záznamu a že obě pole odpovídají právě vrácenému vzorku.
  Ověřit, že generování v jiném objektu tento záznam nepřepíše.
- Nastavit shodné parametry kodéru a dekodéru obou sítí a každé ze
  čtyř dopředných vrstev dát parametry sdílené vrstvy. Na stejném
  vstupu porovnat stavy po jednotlivých krocích, výstupy po softmaxu
  a ztrátu v rámci numerické tolerance. Při stejných parametrech má
  gradient sdílené vrstvy odpovídat součtu gradientů čtyř dopředných
  vrstev před aktualizací parametrů.
- Ověřit, že softmax dává součet pravděpodobností blízký jedné
  a že posun všech logitů o stejnou hodnotu zachová pravděpodobnosti
  i ztrátu.
- Porovnat analytický gradient vybraných vah kodéru, dekodéru a
  vnitřních vrstev obou sítí s centrální diferencí ztráty. Ověřit
  průměrování gradientů dávky a první dva kroky Adamu proti ručnímu
  výpočtu včetně nulového počátečního gradientu.
- Ověřit, že oba cíle Make spustí určenou variantu téhož programu.
- Ověřit, že spouštěč volá pro každý ukazatel samostatnou měřicí
  funkci a že vyhodnocení konečných ztrát a inference zachová váhy.
- Na stejném vstupu ověřit, že diagnostický průchod zaznamená stav po
  kodéru a právě čtyři navazující stavy. Konečný výstup musí souhlasit
  s běžnou inferencí při stejných parametrech.

Ekvivalenci a gradienty ověřují testy v `tests/main.c`. Oba cíle
spouštění a diagnostické záznamy byly ověřeny na `linux_x86_64`.
Nezávislá kontrola v CSV ověřila délky vektorů i referenční
posloupnost hran podle uloženého grafu. Běžné příkazy uvádí
[README](../README.md).

## Naměřené výsledky

### Původní nastavení s rychlostí učení 0,1

| Ukazatel | Dopředná síť | Rekurzivní síť |
|---|---:|---:|
| Čas trénování v sekundách, medián a rozsah | 2,21 [2,14–7,96] | 2,62 [2,39–9,00] |
| Špička rezidentní paměti v MiB, medián | 2,73 | 2,54 |
| Trénovatelné parametry | 35 216 | 22 736 |
| Konečná trénovací ztráta | 3,1364 | 3,0678 |
| Konečná validační ztráta | 3,1156 | 3,0480 |
| Validační přesnost | 6,42 % | 6,42 % |
| Inference v µs na vzorek, medián a rozsah | 34,5 [30,5–44,8] | 38,5 [31,8–81,3] |

![Trénovací ztráta podle množství dat a uplynulého času](graf-pointer-chasing-trenovani.svg)

Obě sítě snížily ztrátu hlavně v prvních dvou epochách. Pak
hodnoty kolísaly a zůstaly nad ztrátou rovnoměrné predikce
$\ln(16)\approx2{,}773$. Tabulka uvádí konečné ztráty po přehrání
trénovací a validační množiny s pevnými vahami.
Výsledky ztráty a přesnosti se při zopakování se stejnou
inicializací shodovaly. Všechny predikce na validaci u obou modelů
ukazovaly na uzel 2. Nižší křížová entropie rekurzivní varianty
se tedy neprojevila změnou předpovězených uzlů.

Sdílená vrstva ušetřila 12 480 parametrů, tedy 35,4 % vzhledem
k dopředné síti. Společně s gradienty a dvěma poli Adamu to
představuje 195 KiB rozdílu v uložených hodnotách `float`.
Naměřený rozdíl mediánů špiček procesu byl přibližně 0,19 MiB.
Mediány času vyšly nižší u dopředné varianty. Rozsahy běhů se
překrývaly a obě varianty výrazně zpomalily ve čtvrtém měření.
Z těchto časů nelze odvodit stabilní výkonnostní výhodu.

#### Pozorování mezistavů při rychlosti učení 0,1

![Ztráta dekodéru a podíl saturovaných aktivací po jednotlivých krocích](graf-pointer-chasing-inference.svg)

U obou sítí ztráta při čtení mezistavů stejným výstupním
dekodérem mezi kroky klesala i rostla. V posledním stavu měly
všechny zaznamenané složky na validační množině absolutní
hodnotu alespoň 0,99. Derivace `tanh` je v takové oblasti nejvýše
$1-0{,}99^2=0{,}0199$. To dokládá silnou saturaci aktivací při
vyhodnocení. Mezistavy neposkytly důkaz postupného
zpřesňování odhadu nebo sledování jednotlivých hran. Použitý
dekodér byl trénován pouze na posledním stavu.

### Kontrola rychlosti učení při deseti epochách

Při $\alpha=0{,}001$ a stejné inicializaci klesla validační
ztráta na 2,4025 u dopředné a 2,4040 u rekurzivní sítě.
Validační přesnost obou sítí dosáhla přibližně 22,5 % a podíl
silně saturovaných složek v posledním stavu klesl na nulu.
Při původní rychlosti 0,1 bylo už po osmi aktualizacích v posledním
stavu saturováno přibližně 98 % složek dopředné sítě a 87 %
složek rekurzivní sítě. Současně výrazně zeslábl gradient kodéru.
Nižší rychlost učení tak přímo pomohla při stejném rozpočtu vzorků.

### Měření s rychlostí učení 0,001 a 100 epochami

| Ukazatel | Dopředná síť | Rekurzivní síť |
|---|---:|---:|
| Čas trénování v sekundách | 19,56 | 18,65 |
| Špička rezidentní paměti v MiB | 2,75 | 2,61 |
| Konečná trénovací ztráta | 2,2831 | 2,3022 |
| Konečná validační ztráta | 2,2909 | 2,3140 |
| Validační přesnost | 21,73 % | 22,66 % |
| Inference v µs na vzorek, medián opakování | 34,07 | 31,66 |

![Trénovací ztráta během 100 epoch podle množství dat a uplynulého času](graf-pointer-chasing-trenovani-100.svg)

Po první desítce epoch klesala ztráta obou sítí pomaleji. Proti
kontrole po deseti epochách se konečná validační ztráta snížila
o 0,112 u dopředné sítě a o 0,090 u rekurzivní. Podíl složek
posledního stavu s $|h|\geq0{,}99$ byl 0,65 % a 0,03 %.
Nižší křížová entropie se projevila jen malou změnou přesnosti.
Časy obou variant pocházejí z jednoho běhu a rozdíl je orientační.

## Závěr

Nižší rychlost učení omezila saturaci a obě sítě se dostaly pod
ztrátu rovnoměrné predikce. Prodloužení trénování ze 10 na 100 epoch
dále snížilo validační ztrátu. Přesnost zůstala u obou variant
přibližně na 22 %. Tento výsledek pro jednu inicializaci ponechává
otázku reprezentační schopnosti otevřenou.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Pointer chasing | Opakovaný přechod na index uložený v právě navštívené položce tabulky. |
| One-hot kódování | Vektor s jedinou jedničkou na pozici kódovaného uzlu a nulami na ostatních pozicích. |
| Reprezentační schopnost | Schopnost architektury s vhodnými parametry vracet správný koncový index pro všechny vstupy ve zkoumaném rozsahu. |
| Dopředná síť | Síť, která zpracuje vstup v pevném sledu vrstev. |
| Rekurzivní smyčka | Čtyři aplikace téže vrstvy se sdílenými parametry, při nichž stav z předchozího kroku vstupuje do dalšího. |
| Hustá vrstva | Vrstva s maticí vah, v níž je každý výstup spojen se všemi vstupy. |
| Kodér a dekodér | Husté vrstvy, které převádějí vstup na vnitřní reprezentaci a výsledný vnitřní stav na výstup. |
| Hloubka výpočtu | Počet na sebe navazujících výpočetních kroků, přičemž opakování přechodu ve smyčce se také započítává. |
| Optimalizátor | Modul, který z predikce a správného cíle počítá gradienty a podle nich aktualizuje parametry své sítě. |
| Datový záznam | Dvojice zakódovaného vstupu a správného výstupu uložená v jediném znovu používaném členu objektu `Dataset`. |
| $\tanh$ | Hyperbolický tangens, který po složkách mění výstupy kodéru a vnitřních vrstev na hodnoty v intervalu $(-1,1)$. |
| Logit | Výstup dekodéru před softmaxem, jedna hodnota pro každý možný koncový uzel. |
| Softmax | Převod logitů na pravděpodobnosti koncových uzlů se součtem jedna. |
| Kategorická křížová entropie | Ztráta, která je u one-hot cíle záporným přirozeným logaritmem pravděpodobnosti správného uzlu. |
| Adam | Aktualizace parametrů na základě odhadů prvního a druhého momentu jejich gradientů. |
| Dávka | Skupina trénovacích záznamů, jejichž gradienty se použijí pro jednu aktualizaci parametrů. |
| Epocha | Úsek trénování s předem určeným počtem záznamů z generátoru. |
| Validační množina | Předem určené záznamy používané k hodnocení výsledné ztráty bez aktualizace modelu. |
| Inference | Dopředný výpočet pravděpodobností koncového uzlu z hotového vstupu s pevnými parametry modelu. |
| Rezidentní paměť | Část paměti procesu přítomná v operační paměti. Její špička při trénování zachytí i pracovní data a režii procesu. |
| Aktivace | Výstup neuronu po aplikaci aktivační funkce. Vektor aktivací tvoří stav po kodéru nebo vnitřním kroku. |
| Lineární sonda | Pomocný klasifikátor, který z pevného mezistavu předpovídá uzel grafu. Trénování sondy nemění zkoumanou síť. |
| Vnější součin | Součin sloupcového vektoru odchylek a řádkového vektoru vstupů vrstvy. Jeho prvky tvoří příspěvky ke gradientům jednotlivých vah. |
| Centrální diference | Odhad derivace z rozdílu ztrát při stejně velké kladné a záporné změně zvoleného parametru. |
| Saturace aktivace | Oblast blízko krajních hodnot hyperbolického tangentu, kde je jeho derivace malá. Pro diagnostiku se zde počítají hodnoty s absolutní velikostí alespoň 0,99. |
