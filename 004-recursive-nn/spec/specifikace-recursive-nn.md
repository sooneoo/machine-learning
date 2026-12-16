# Specifikace experimentu 004-recursive-nn

| Údaj | Hodnota |
|---|---|
| Projekt | `004-recursive-nn` |
| Revize | 2 |
| Stav | Návrh se zvolenými architekturami, implementace čeká na schválení |
| Datum | 2026-12-16 |

## Cíl a rozsah

Experiment porovná reprezentační schopnost dopředné sítě a sítě
s rekurzivní smyčkou na úloze *pointer chasing*. V první etapě mají oba
modely čtyři navazující výpočetní kroky mezi kodérem a dekodérem.
Výzkumná otázka zní, zda opakované použití jedné vrstvy dokáže na
stejné úloze dosáhnout srovnatelné přesnosti jako čtyři samostatně
parametrizované vrstvy. První etapa fixuje hloubku výpočtu i počet vah
v maticích každé varianty.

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

Výstupem obou modelů je vektor $\hat{\mathbf{y}}\in\mathbb{R}^{16}$.
Každá složka odpovídá jednomu kandidátovi na koncový uzel. Správný
uzel $y$ lze vyjádřit cílovým one-hot vektorem $\mathbf{e}_y$.

## Architektury modelů

Každý model má hustý kodér $E\colon\mathbb{R}^{273}\to\mathbb{R}^{64}$
a hustý dekodér $D\colon\mathbb{R}^{64}\to\mathbb{R}^{16}$. Značky
$E$ a $D$ označují vrstvy příslušné varianty. Vnitřní reprezentace
má v obou případech rozměr $K=64$. V rovnicích funkce
$F_1,\ldots,F_4$ představují čtyři samostatně parametrizované husté
vrstvy dopředného modelu s maticemi vah $W_1,\ldots,W_4$. Funkce $R$
představuje jednu hustou vrstvu rekurzivního modelu, která při každé
aplikaci používá stejné parametry.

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
    X["Vstupní vektor (273)"] --> E1["Kodér (273 → 64)"]
    X --> E2["Kodér (273 → 64)"]
    subgraph F["Dopředná síť"]
        E1 --> W1["Hustá vrstva W1 (64 → 64)"]
        W1 --> W2["Hustá vrstva W2 (64 → 64)"]
        W2 --> W3["Hustá vrstva W3 (64 → 64)"]
        W3 --> W4["Hustá vrstva W4 (64 → 64)"]
        W4 --> D1["Dekodér (64 → 16)"]
    end
    subgraph R["Síť s rekurzivní smyčkou"]
        E2 --> T["Sdílená hustá vrstva (64 → 64)"]
        T -->|Předchozí stav| T
        T -->|Po čtvrté aplikaci| D2["Dekodér (64 → 16)"]
    end
    D1 --> Y1["Dopředný výstup (16)"]
    D2 --> Y2["Rekurzivní výstup (16)"]
```

| Počet vah v maticích | Dopředná síť | Rekurzivní síť |
|---|---:|---:|
| Kodér a dekodér | 18 496 | 18 496 |
| Zpracování vnitřní reprezentace | 16 384 | 4 096 |
| Celkem | 34 880 | 22 592 |

Tabulka uvádí počty vah bez případných aditivních posunů. Oba modely
provedou stejný počet násobení ve vnitřních hustých vrstvách. Rozdíl
spočívá v jejich parametrizaci. Při shodných parametrech kodéru
a dekodéru a při $F_1=F_2=F_3=F_4=R$ vrátí obě architektury
matematicky stejný výstup. Samostatná parametrizace dopředného modelu
umožňuje v každém kroku zvolit jinou transformaci. Srovnatelnost je
tak daná shodnou úlohou, rozměry a počtem kroků. Stejnou přesnost na
úloze je třeba ověřit.

## Spouštění

Projekt bude mít jeden spustitelný program. Cíle `make forward`
a `make recursive` jej spustí s příslušným přepínačem příkazové
řádky. `main()` v `src/main.c` podle přepínače zavolá funkci
pro zvolenou variantu. Oba cíle používají stejná pravidla sestavení.
Volba varianty přes cíle Make je pro tento experiment výslovně
zvolenou výjimkou z výchozího postupu repozitáře.

## Návrh ověření

- Zkontrolovat délky vstupu a výstupu, kódování hran i počátečního
  uzlu a výpočet správného cíle na známé posloupnosti uzlů.
- Ověřit shodu výstupů modelů na stejném vstupu při shodném kodéru,
  dekodéru a shodných parametrech všech čtyř dopředných vrstev
  s rekurzivní vrstvou. Ověřit čtyři aplikace rekurzivní vrstvy.
- Ověřit, že oba cíle Make spustí určenou variantu téhož programu.

Pro srovnání přesnosti zbývá schválit generování grafů a rozdělení dat,
rozsah a normalizaci $k$, aktivace, použití aditivních posunů,
dekódování predikce, metriku a podmínky trénování. Výsledek trénování
bude vypovídat o naučení úlohy za daných podmínek. Samotný neúspěch
trénování nestačí k určení meze reprezentační schopnosti.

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
