# BNN · Dopředná síť s Bézierovými neurony

| Údaj | Hodnota |
|---|---|
| Projekt | `005-BNN` |
| Název | Bézier Neural Network |
| Revize | 1 |
| Datum | 2026-12-16 |
| Stav | Úvodní návrh s převzatými referenčními moduly |

## Cíl a rozsah

Experiment zkoumá nový matematický model neuronu založený na
Bézierových křivkách. Výzkumná otázka zní, zda se dopředná síť
z Bézierových neuronů dokáže učit klasifikaci Iris a jak se její
predikční kvalita a nároky liší od dopředné sítě převzaté z
`004-recursive-nn`. Porovnání zahrne počet trénovatelných skalárů,
validační ztrátu a přesnost. Případná tvrzení o času nebo paměti
budou vycházet z měření obou variant za stejných podmínek.

Obě větve jsou dopředné. Tato etapa řeší matematiku neuronu a jeho
začlenění do sítě s předem zvolenou strukturou. Strukturální
plasticita patří do samostatného experimentu SONA.

## Úloha a referenční model

Iris je klasifikace tří druhů ze čtyř reálných atributů v centimetrech.
Vstup se standardizuje podle průměru a směrodatné odchylky trénovací
množiny. Cíl má tři složky v one-hot kódování. Převzatý modul `Dataset`
zajišťuje stratifikované rozdělení 90/30/30, stejnou transformaci všech
množin a deterministické pořadí trénovacích vzorků. Výchozí postup
a zdroj dat popisuje
[specifikace experimentu 004](../../004-recursive-nn/spec/specifikace-recursive-nn.md#úloha-a-data).
Obě sítě dostanou totožné rozdělení. Vyhrazená testovací množina
bude sloužit k závěrečnému hodnocení.

Referenční síť přebíráme přímo z `004-recursive-nn`. V její výchozí
konfiguraci má vstup rozměru 4, kodér šířky 16, čtyři samostatně
parametrizované kroky a výstup tří logitů, z nichž softmax vytvoří
pravděpodobnosti. Pro krok $k=0,\ldots,3$ platí

$$
h_0=\tanh(W_e\mathbf{x}+b_e),\qquad
h_{k+1}=\tanh(W_kh_k+U_kh_0+b_k),\qquad
z=W_oh_4+b_o.
$$

$\mathbf{x}$ je standardizovaný vstup, $h_0$ výstup kodéru a $h_k$
stav po $k$ krocích. Matice $W_k$ transformuje předchozí stav,
$U_k$ původní zakódovaný vstup a $b_k$ je posun vrstvy. Dekodér
má matici $W_o$ a posun $b_o$. Referenční optimalizátor používá
kategorickou křížovou entropii a Adam.

## Matematický základ Bézierovy varianty

Bézierova křivka stupně $d$ s řídicími body $P_0,\ldots,P_d$ je
definována pro parametr $t\in[0,1]$.

$$
B(t)=\sum_{j=0}^{d}\binom{d}{j}(1-t)^{d-j}t^j P_j.
$$

V této revizi je rovnice vymezením matematického stavebního prvku.
Stupeň křivky, význam řídicích bodů, zobrazení vstupů neuronu na
$t$, způsob získání výstupu a výpočet gradientů zůstávají otevřené.
Z toho se následně odvodí architektura Bézierovy sítě, její počet
parametrů a podmínky srovnání.

## Architektura programu

| Modul | Stav a odpovědnost |
|---|---|
| `Dataset` | Beze změny převzatý modul Iris v `src/dataset.c` a `include/dataset/dataset.h`. |
| `FF_Network` | Beze změny převzatá referenční síť v `src/ff_network.c` a `include/ff/ff_network.h`. |
| `FF_Optimizer` | Beze změny převzaté trénování reference v `src/ff_optimizer.c` a `include/ff/ff_optimizer.h`. |
| `BFF_Network` | Plánovaný dopředný výpočet Bézierovy sítě. |
| `BFF_Optimizer` | Plánované trénování Bézierovy sítě. |

Převzaté hlavičky v `include/nn/` poskytují rozměry, generátor
a pomocné výpočty potřebné pro referenční síť. Převzatý `Dataset`
vlastní všechny vzorky. Optimalizátor drží model a pracovní
parametry trénování. Přesná rozhraní Bézierových modulů a jejich
vlastnictví dat zůstávají otevřené.

```mermaid
flowchart LR
    D["Dataset · Iris"] --> FO["FF_Optimizer"]
    D --> BO["BFF_Optimizer · plánovaný"]
    FO --> F["FF_Network"]
    BO --> B["BFF_Network · plánovaný"]
    F --> V["Společné vyhodnocení na Iris"]
    B --> V
```

## Plán ověření

Převzatá část musí zachovat význam vstupů, cílových tříd a rozdělení
dat. Po odvození matematického modelu připravíme referenční hodnoty
pro dopředný výpočet Bézierova neuronu a ověření jeho gradientů.
Při srovnání zaznamenáme trénovací podmínky a změříme kvalitu obou
variant na společném rozdělení. U výsledků oddělíme vliv typu
neuronu od rozdílů v počtu trénovatelných parametrů.

## Závěr

Referenční moduly a Iris jsou připravené. Výsledek porovnání bude
možné vyhodnotit po upřesnění matematického modelu Bézierova
neuronu a po schválení jeho implementace.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Bézierova křivka | Parametrická křivka určená řídicími body, z níž bude odvozen nový neuron. |
| Řídicí bod | Parametr definice křivky, jehož roli v neuronu stanoví další návrh. |
| Dopředná síť | Síť, která zpracuje vstup v uspořádaném sledu vrstev. |
| Logit | Výstupní skóre před převodem na pravděpodobnost třídy. |
| One-hot kódování | Vektor s jedinou jedničkou na pozici správného druhu Iris. |
| Standardizace | Úprava atributu pomocí jeho trénovacího průměru a směrodatné odchylky. |
