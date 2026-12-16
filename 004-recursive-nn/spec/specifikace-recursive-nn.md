# Specifikace experimentu 004-recursive-nn

| Údaj | Hodnota |
|---|---|
| Projekt | `004-recursive-nn` |
| Revize | 6 |
| Stav | Návrh modelů, měření a analýzy inference, implementace čeká na schválení |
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
| Počet přechodů | $1$ | Normalizovaná hodnota $k$. Rozsah hodnot $k$ a pravidlo normalizace zůstávají otevřené. |

Výstupem obou modelů je vektor pravděpodobností
$\hat{\mathbf{y}}\in\mathbb{R}^{16}$. Každá složka odpovídá jednomu
kandidátovi na koncový uzel. Správný uzel $y$ vyjadřuje cílový
one-hot vektor $\mathbf{e}_y$.

## Architektury modelů

Každý model má hustý kodér $E\colon\mathbb{R}^{273}\to\mathbb{R}^{64}$
a hustý dekodér $D\colon\mathbb{R}^{64}\to\mathbb{R}^{16}$. Značky
$E$ a $D$ označují vrstvy příslušné varianty. Vnitřní reprezentace
má v obou případech rozměr $K=64$. V rovnicích funkce
$F_1,\ldots,F_4$ představují čtyři samostatně parametrizované husté
vrstvy dopředného modelu s maticemi vah $W_1,\ldots,W_4$. Funkce $R$
představuje jednu hustou vrstvu rekurzivního modelu, která při každé
aplikaci používá stejné parametry.

Kodér a všechny vnitřní husté vrstvy používají po složkách aktivaci
$\tanh$. Dekodér vypočte ze stavu po čtvrtém kroku vektor logitů
$\mathbf{z}\in\mathbb{R}^{16}$ a softmax z něj vytvoří pravděpodobnosti.

$$
\begin{aligned}
\mathbf{h}_0 &= E(\mathbf{x}),\\
\mathbf{h}^{\mathrm{dop}}_t &= F_t(\mathbf{h}^{\mathrm{dop}}_{t-1}),
  & \mathbf{h}^{\mathrm{dop}}_0 &= \mathbf{h}_0,\\
\mathbf{h}^{\mathrm{rek}}_t &= R(\mathbf{h}^{\mathrm{rek}}_{t-1}),
  & \mathbf{h}^{\mathrm{rek}}_0 &= \mathbf{h}_0,
  \qquad t=1,\ldots,4.
\end{aligned}
$$

Dekodér v každé variantě zpracuje její stav po čtvrtém kroku. Počet
aplikací vrstvy v rekurzivním modelu je pevně čtyři pro každý vstup.
Hodnota $k$ určuje cílový uzel v grafu. Každý výpočetní krok modelu
může obecně zpracovat celou vnitřní reprezentaci.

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

Tabulka uvádí počty vah bez případných aditivních posunů. Při použití
jednoho posunu na každý výstup husté vrstvy bude mít dopředná síť
celkem 35 216 parametrů a rekurzivní síť 22 736. Oba modely provedou
stejný počet násobení ve vnitřních hustých vrstvách. Rozdíl spočívá
v jejich parametrizaci. Při shodných parametrech kodéru
a dekodéru a při $F_1=F_2=F_3=F_4=R$ vrátí obě architektury
matematicky stejný výstup. Samostatná parametrizace dopředného modelu
umožňuje v každém kroku zvolit jinou transformaci. Srovnatelnost je
tak daná shodnou úlohou, rozměry a počtem kroků. Srovnatelnost
validační ztráty je třeba ověřit.

## Ztráta a gradienty

Pro každý uzel $j\in I$ dává softmax pravděpodobnost
$\hat{y}_j=\frac{\exp(z_j)}{\sum_{\ell\in I}\exp(z_\ell)}$.
Ztráta na jednom záznamu je kategorická křížová entropie cílového
vektoru $\mathbf{e}_y$ a predikce $\hat{\mathbf{y}}$.

$$
L=-\sum_{j\in I}(\mathbf{e}_y)_j\ln\hat{y}_j=-\ln\hat{y}_y,\qquad
\frac{\partial L}{\partial z_j}=\hat{y}_j-(\mathbf{e}_y)_j.
$$

Ve zpětném průchodu je derivace aktivace $\tanh$ rovna $1-h^2$,
kde $h$ je výstup příslušného neuronu. V rekurzivním modelu se
gradient šíří přes všechny čtyři aplikace sdílené vrstvy. Její
parametry mají jeden společný gradient, součet příspěvků ze všech
čtyř aplikací. Adam tento součet použije při aktualizaci sdílených
parametrů.

## Architektura programu

Z `003-dense` přebíráme rozdělení na spouštěč, síť a optimalizátor.
Spouštěč řídí běh experimentu a měření. Síť drží parametry a provádí
dopředný výpočet. Optimalizátor počítá gradienty a aktualizuje parametry
své sítě. Výchozím návrhem podle `003-dense` je vlastnictví sítě hodnotou
uvnitř optimalizátoru. Rozhraní pro vytvoření sítě a optimalizátoru
i přesné signatury dopředného výpočtu a trénování zůstávají otevřené.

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
vektor `X`, takže nezávisí na generátoru.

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

Zatím je otevřený způsob inicializace `Dataset`, rozdělení náhodných
voleb a nastavení generátoru pro reprodukovatelné srovnání obou
variant.

### Numerický výpočet výstupu a ztráty

Pro výpočet softmaxu se od všech logitů odečte jejich maximum
$m=\max_{j\in I}z_j$. Tím zůstane softmax matematicky stejný
a argumenty exponenciál budou nekladné. Následující rovnice vyjadřuje
ztrátu přímo pomocí logitů.

$$
L=(m-z_y)+\ln\!\left(\sum_{j\in I}\exp(z_j-m)\right).
$$

Tento tvar funguje i při zaokrouhlení vypočtené pravděpodobnosti
správné třídy na nulu.

## Spouštění

Projekt bude mít jeden spustitelný program. Cíle `make forward`
a `make recursive` jej spustí s příslušným přepínačem příkazové
řádky. `main()` v `src/main.c` podle přepínače zavolá funkci
pro zvolenou variantu. Oba cíle používají stejná pravidla sestavení.
Volba varianty přes cíle Make je pro tento experiment výslovně
zvolenou výjimkou z výchozího postupu repozitáře.

Spouštěč v `src/main.c` bude mít samostatnou měřicí funkci pro každý
ze šesti ukazatelů. Měřicí funkce volají rozhraní příslušné sítě
a optimalizátoru.

## Podmínky prvního trénování

| Nastavení | Hodnota pro obě varianty |
|---|---|
| Algoritmus aktualizace | Adam |
| Rychlost učení $\alpha$ | $0{,}1$ |
| Počet epoch | 10 |
| Počet vnitřních kroků na jeden vstup | 4 |

Adam udržuje pro každý trénovatelný parametr odhad prvního a druhého
momentu gradientu s korekcí jejich počátečního zkreslení. Pro první
běh navrhujeme převzít koeficienty z experimentu `003-dense`,
$\beta_1=0{,}9$, $\beta_2=0{,}999$ a $\varepsilon=10^{-8}$.

Generátor vrací záznamy průběžně. Pro přesné vymezení epochy je třeba
určit počet záznamů na epochu a velikost dávky. Aktualizace po každém
záznamu dává více kroků Adamu a gradient závisí na jediném vzorku.
Při nezávislém vzorkování průměrování gradientů v dávce snižuje
jejich kolísání. Větší dávka při stejném počtu záznamů znamená méně
aktualizací. Dávku lze zpracovat postupně s jediným záznamem a
průběžným součtem gradientů.

## Metodika srovnání

Obě varianty dostanou stejnou posloupnost trénovacích záznamů, stejnou
velikost dávky a stejný počet aktualizací. Použijí společnou validační
množinu vyhrazenou pro hodnocení. Čas a paměť se měří na stejném
stroji se stejnou konfigurací sestavení a numerickou přesností.

| Ukazatel | Způsob měření |
|---|---|
| Rychlost učení | Pro každou epochu zaznamenat průměr ztrát vzorků v okamžiku jejich zpracování, kumulativní počet záznamů a uplynulý čas trénování v sekundách. Čas zahrnuje generování záznamů, dopředný a zpětný výpočet a aktualizace Adamu. Výpis a závěrečné vyhodnocení proběhnou mimo měřený úsek. |
| Špičková paměť při trénování | Zaznamenat maximum rezidentní paměti procesu v samostatném běhu varianty od inicializace do konce trénování. Uvést hodnotu v MiB ($1\,\mathrm{MiB}=2^{20}\,\mathrm{B}$). Hodnota zahrnuje síť, gradienty, stav Adamu, pracovní data i režii procesu. |
| Počet parametrů | Sečíst všechny trénovatelné váhy a případné aditivní posuny. Parametry sdílené vrstvy počítat jednou. Pole gradientů a momentů Adamu patří do spotřeby paměti. |
| Konečná trénovací ztráta | Po desáté epoše přehrát stejnou posloupnost trénovacích záznamů a spočítat průměrnou křížovou entropii s konečnými vahami, bez aktualizací. |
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

Obě křivky ztráty zobrazíme po měření ve statickém grafu se dvěma
pohledy, podle počtu záznamů a podle času. První ukáže pokles ztráty
při stejném množství zpracovaných dat. Druhý ukáže, kolik času k tomu
každý model potřeboval. Způsob sběru špičkové paměti a počet opakování
časových měření upřesníme před experimentem.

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
Diagnostika poběží odděleně od měření rychlosti a paměti. Formát
záznamu a rozsah diagnostické množiny zůstávají otevřené.

### Možnosti vyhodnocení mezistavů

| Postup | Co lze vyčíst | Náklady a omezení |
|---|---|---|
| Záznam aktivací | Ukáže, jak výrazně se stav mezi kroky mění. Lze sledovat například vzdálenost $\lVert\mathbf{h}_t-\mathbf{h}_{t-1}\rVert_2$ ve sdílené vrstvě. | Stačí jeden dopředný průchod na vzorek a uložení stavů. Číselná podobnost složek mezi různými vrstvami nebo sítěmi sama o sobě neurčuje jejich význam. |
| Použití výstupního dekodéru na každý mezistav | Ukáže, od kterého kroku dává stávající dekodér vysokou pravděpodobnost správnému cíli. | Na každý dodatečný stav připadá jeden malý dopředný výpočet. Dekodér byl trénován pouze na posledním stavu, takže nízká pravděpodobnost v raném kroku sama nestačí k závěru o obsahu stavu. |
| Lineární sonda nad každým mezistavem | Změří, jak spolehlivě lze ze stavu předpovědět konečný cíl $i_k$ nebo zvolený mezilehlý uzel $i_j$. | Vyžaduje samostatné trénování malých klasifikátorů na CPU. Všechny sondy potřebují srovnatelnou kapacitu a oddělené hodnocení. Úspěšná sonda ukazuje čitelnost informace, její využití sítí zůstává otevřené. |

Pro první analýzu navrhujeme zaznamenat mezistavy a zkusit výstupní
dekodér na všech pěti stavech. Pro každý krok porovnáme průměrnou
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
dopad zásahu do stavu. Výběr postupu zbývá potvrdit.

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
  i ztrátu. Zkontrolovat jeden krok Adamu proti ručnímu výpočtu.
- Ověřit, že oba cíle Make spustí určenou variantu téhož programu.
- Ověřit, že spouštěč volá pro každý ukazatel samostatnou měřicí
  funkci a že vyhodnocení konečných ztrát a inference zachová váhy.
- Na stejném vstupu ověřit, že diagnostický průchod zaznamená stav po
  kodéru a právě čtyři navazující stavy. Konečný výstup musí souhlasit
  s běžnou inferencí při stejných parametrech.

Pro srovnání zbývá schválit rozdělení trénovacích a
hodnoticích dat, rozsah a normalizaci $k$, inicializaci parametrů,
použití aditivních posunů a parametry měření. Test shody
ověřuje matematickou ekvivalenci pro totožné parametry. Samostatné
trénování ukáže, jak se obě varianty učí za stejných podmínek.
Samotný neúspěch trénování nestačí k určení meze reprezentační
schopnosti.

## Závěr

Zvolený návrh umožní porovnat sdílené a samostatné parametry při stejné
hloubce výpočtu. Výsledek srovnání zatím není znám.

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
