# 006-RRN · Minimální parametrický rozpočet

| Údaj | Hodnota |
|---|---|
| Projekt | `006-RRN`, navazující dílčí měření |
| Revize | 3 |
| Stav | Dílčí měření uzavřeno, závěr schválen |
| Výchozí revize | `e82fe89` |
| Cílová platforma | `linux_x86_64` |

## Účel, rozsah a jednotky

Určit nejmenší z ověřených parametrických rozpočtů, s nímž
rekurentní model dosáhne cílové přesnosti klasifikace Iris. Zvlášť
vyhodnotit minimum pro pevnou rekurenci a pro model, který využívá
různé tvrdé délky výpočtu. Trénovat každou konfiguraci od
inicializace, aby výsledek měřil schopnost malé architektury
naučit se úlohu.

Rozpočet je počet nezávislých učených skalárů. Zvlášť se počítá
počet pevných nenulových konstant, parametry zapojené na vzorek,
obsazené bajty a počet synaptických MAC. Přesnost se udává
v procentech, rozdíly v procentních bodech. Latence se měří
v mikrosekundách a trénovací čas v sekundách.

Dosavadní [měření 006-RRN](specifikace-rrn.md#pozorovaný-průběh-a-výsledky)
ukázalo 96,67 % průměrné testovací přesnosti pro pevnou RRN se
24 parametry a dvěma nebo čtyřmi kroky a pro adaptivní RRN
s 28 parametry a rozpočtem čtyř kroků. Jednokroková kontrola
zapojila 15 parametrů a dosáhla 88,00 % na validaci a 94,67 %
na testu. Nejmenší dříve změřená FFN s alespoň 90 % průměrné
validační přesnosti měla 19 parametrů.

## Volba způsobu zmenšování

| Postup | Očekávaný dopad na kvalitu | Čas, paměť a náročnost provedení |
|---|---|---|
| Řídká a sdílená rekurentní matice, případně referenční logit | Nejprve zachová všechny vstupní příznaky. Omezení $W_h$ oslabí přenos mezi stavy. Referenční logit omezuje i funkce dostupné routeru. | Statické matice a explicitní skalární kroky mohou ušetřit MAC i bajty. Analytické gradienty se upraví jen pro vynechané nebo svázané složky. |
| Redukce vstupních příznaků | Může rychle najít nízký rozpočet. Pokles kvality může být způsoben ztrátou informace o květu. | Při zmenšení afinní matice klesá počet vah i MAC, rekurentní část zůstává stejná. Výběr ze všech podmnožin přidá trénovací běhy. |
| Prořezání již naučeného hustého modelu a dotrénování | Může zachovat přesnost díky informaci z velkého trénovaného modelu. Výsledek závisí na výchozím seedu a výběru hran. | Dva trénovací režimy a výběr masky zvyšují složitost. Režie indexů může u takto malého modelu převážit úsporu MAC. |

Zvolený postup je strukturální zmenšování se všemi vstupy.
Redukci příznaků jsme měřili v samostatné sérii, aby šlo odlišit
úsporu rekurentních koeficientů od vynechání vstupních příznaků.

## Teorie a kandidáti

Pro stav $s_t\in\mathbb R^m$ a $d$ použitých příznaků zachováme
sdílené afinní parametry $A,B,b$ a nulový počáteční stav.
Pro $m=2$ doplňujeme dva stavy třetím referenčním
logitem pevně rovným nule. Na výstupu tedy zůstanou tři třídy.
Při pevném aktuálním stavu je softmax invariantní vůči
společnému posunu všech tří logitů, avšak odstranění třetího
rekurentního stavu mění prostor trajektorií a je součástí ablace.

$$
s_t=A x+B s_{t-1}+b,\qquad
r_t=w_r s_t+b_r,\qquad
P=md+m+n_B+(m+1),
$$

kde $n_B$ je počet nezávislých učených koeficientů matice $B$.
Dvojice $w_r,b_r$ je router, který je při pevném průchodu
vynechán. U pevných konfigurací je rozpočet o $m+1$ menší.
Pevný počet kroků stále vytváří afinní zobrazení vstupu.

| Adaptivní rozpočet | Stav a vstup | Rekurentní matice |
|---:|---|---|
| 28 | $m=3$, $d=4$ | Hustá |
| 25 | $m=3$, $d=4$ | Diagonála a tři předem dané cyklické vazby |
| 22 | $m=3$, $d=4$ | Učená diagonála |
| 17 | $m=2$, $d=4$ | Hustá |
| 16 | $m=2$, $d=4$ | Učená diagonála a jedna vazba mimo ni, samostatně horní a dolní |
| 15 | $m=2$, $d=4$ | Učená diagonála |
| 14 | $m=2$, $d=4$ | Diagonála $(\alpha,-\alpha)$ s jediným učeným skalárem |
| 13 | $m=2$, $d=4$ | Pevná diagonála $(0,1/4)$, jeden pevný nenulový koeficient |
| 11 | $m=2$, $d=3$ | Stejná pevná diagonála, samostatná série podmnožin vstupů |
| 9 | $m=2$, $d=2$ | Stejná pevná diagonála, samostatná série podmnožin vstupů |
| 7 | $m=2$, $d=1$ | Stejná pevná diagonála, samostatná série podmnožin vstupů |

Obě trojúhelníkové varianty doplnily původní řadu po prvním
validačním průzkumu, v němž rozpočet 15 neprošel a 17 prošel.
Pro sdílenou diagonálu $(\alpha,-\alpha)$ je příspěvek
do gradientu jednoho koeficientu
$\frac{\partial J}{\partial\alpha}
=\frac{\partial J}{\partial B_{11}}-\frac{\partial J}{\partial B_{22}}$.
Pevná diagonála poskytuje předem přiřazený rekurentní efekt
při nižším počtu učených skalárů, a proto ji evidujeme zvlášť.

## Provedení a vyhodnocení

```mermaid
flowchart LR
    M["Plán rozpočtů"] --> B["Benchmark"]
    D["Dataset · stejné rozdělení Iris"] --> B
    B --> F["Referenční FFN"]
    B --> O["RRN_Optimizer · učící průchod"]
    O --> R["RRN_Network · afinní stav a tvrdý router"]
    B --> R
    R -->|Logity a délka cesty| B
    B --> V["Validace · výběr minima"]
    V --> T["Oddělený test vybraných konfigurací"]
```

Hlavní měření používá $K=4$ a $\lambda_C=0$ pro všechny
adaptivní rozpočty. Pevné kontroly používají čtyři kroky a shodný
tvar klasifikační vrstvy. Převzali jsme Adam, FP32, 1 000 epoch,
dávku 16, rychlost učení 0,001, rozdělení Iris 90/30/30 a
seedy 42–46. Počáteční hodnoty převádíme z hustého modelu
stejného seedu podle polohy zachovaných prvků. Svázaná
diagonála používá počáteční hodnotu prvního diagonálního prvku.
Pro pevnou diagonálu jsme změřili všech 15 neprázdných
podmnožin vstupů a vybírali podle validace.

Hlavní kritérium je průměrná validační přesnost po
poslední epoše alespoň 90 % a nejméně čtyři z pěti seedů
na tomto prahu. Vedlejší souhrn uvede hranice 85 % a 93 %.
U každého rozpočtu zaznamenat přesnost, ztrátu, cenu výpočtu,
variabilitu mezi seedy a histogram ukončení. Uvést dvě minima
adaptivní rodiny. První je minimum pro samotnou přesnost.
Druhé vyžaduje, aby router na validačních vstupech využil více
ukončovacích iterací alespoň ve čtyřech z pěti seedů.

Na stejných vahách kandidáta porovnáváme tvrdý router s vynucenými
čtyřmi kroky. Tím lze oddělit změnu výpočetní cesty od změny
predikované třídy. Skript nejprve uloží výsledky validačního
průzkumu, podle nich určí kandidáty a až potom spustí jejich
deterministické přehrání s predikcí na testu. Jedno rozdělení
s už dříve použitými daty umožňuje porovnání s původním
experimentem. První průzkum již vyhodnotil svůj oddělený test,
když jsme doplňovali oba směry vazby u rozpočtu 16. Důvodem
doplnění byla mezera mezi rozpočty 15 a 17 na validaci.

`src/budget.c` ukládá jen učené koeficienty a počítá pouze
existující rekurentní vazby. Pevné koeficienty, indexy příznaků
a tvary vazeb drží popis rozložení `Budget_Layout`. BPTT vede
gradient stavu přes všechny existující vazby a sdílí akumulátor
u svázaných vah. `src/budget_benchmark.c` předává model
společnému benchmarku. `scripts/run-budget.py` exportuje
`runs.csv`, `summary.csv`, `minimum-configurations.csv`,
`selected-test.csv`, průběhy epoch a tvrdé cesty po vzorcích.

Přijímací testy ověřují počty učených koeficientů, masky vstupů,
analytické gradienty kompaktních variant vůči centrálním
diferencím v FP64 a shodu logitů, pravděpodobnostní hmotnosti
a gradientů kompaktní husté varianty s výchozím 006-RRN.

## Pozorovaný průběh a výsledky

Na Intel Core i5-12500H s Linuxem x86-64 a GCC 16.2.1 s `-O2`
doběhlo všech 230 validačních běhů a 40 oddělených testovacích
přehrání. U pevné i adaptivní husté varianty se všech 10 000
epoch shodovalo s původním 006-RRN v přesnosti CSV pro trénovací
ztrátu, validační ztrátu a validační přesnost.

![Změřená přesnost a délka tvrdé cesty podle rozpočtu](graf-rrn-rozpocty.svg)

| Varianta | Vstupy | Učené parametry | Validace (%) | Seedy při alespoň 90 % | Test (%) | Testovací ztráta |
|---|---|---:|---:|---:|---:|---:|
| Pevná, daná diagonála | Šířka korunního lístku | 4 | 90,00 | 5/5 | 94,00 | 0,375 |
| Adaptivní, daná diagonála | Délka korunního lístku | 7 | 90,00 | 5/5 | 96,67 | 0,347 |
| Pevná, učená diagonála | Všechny čtyři | 12 | 90,67 | 4/5 | 96,00 | 0,111 |
| Adaptivní, dolní trojúhelníková matice | Všechny čtyři | 16 | 90,00 | 4/5 | 95,33 | 0,097 |
| Adaptivní, hustá matice | Všechny čtyři | 28 | 90,67 | 4/5 | 96,67 | 0,175 |

Adaptivní model s 16 parametry má osm vstupních vah, dva
klasifikační posuny, tři rekurentní váhy a tři koeficienty
routeru. Obě varianty se 16 parametry mají stejný rozpočet.
Dolní vazba dosáhla 90,00 % a čtyř úspěšných seedů, horní
vazba 89,33 % a tří. Nejbližší menší adaptivní konfigurace
s učenou diagonálou a 15 parametry měla 88,67 % a dva úspěšné
seedy. Žádná konfigurace nesplnila přísnější hranici 93 %
u nejméně čtyř seedů.

![Změřený průběh učení úspěšných minim](graf-rrn-rozpocty-uceni.svg)

U modelu se 7 parametry všech pět seedů zastavilo na validaci
deset vzorků po prvním kroku a zbylých dvacet po čtvrtém.
Po vynucení čtvrtého kroku se nezměnila třída žádného
validačního ani testovacího průchodu. Router tedy v tomto
modelu šetřil kroky při stejné predikci. U modelu s 16
parametry využilo různou délku všech pět seedů a změna z tvrdé
cesty na čtyři kroky změnila 30 ze 150 validačních a 23 ze
150 testovacích predikcí. Na validaci klesla při vynucení čtyř
kroků na stejných vahách přesnost z 90,00 % na 75,33 %.

Kompaktní adaptivní model s 16 parametry měl na validaci
průměrně 37,4 MAC proti 78,6 u kompaktního hustého modelu s 28
parametry. Průměry mediánů latence byly 0,034 a 0,057 µs.
Paměť inference včetně 136 B popisu rozložení, parametrů a
pracovních vektorů byla 236 a 284 B. Snižování počtu učených
skalárů tedy šetří paměť vah. Celkový prostor závisí také na
reprezentaci rozložení.

## Závěr

Nejmenší ověřené rozpočty pro 90% hranici jsou 4 učené parametry
při pevné rekurenci a 7 při adaptivní rekurenci, oba s jedním
příznakem a pevnou rekurentní maticí. Se všemi čtyřmi příznaky
a učenou rekurencí uspěly nejmenší z ověřených modelů s 12
parametry v pevné a 16 v adaptivní síti. U modelu s 16
parametry ovlivňovala délka cesty i predikovanou třídu.

Úspora učených koeficientů neprokázala algoritmickou ani
paměťovou výhodu oproti [referenční dopředné síti](specifikace-rrn.md#závěr).
Model se 7 parametry dosáhl stejné průměrné testovací přesnosti
jako FFN s 19 parametry, 96,67 %. Jeho implementace použila
200 B paměti inference včetně popisu rozložení. Referenční FFN
použila 96 B. Výsledky platí pro testované architektury a jedno
rozdělení Iris. Jeden vzorek představuje 3,33 procentního bodu
v jednotlivém validačním nebo testovacím běhu.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Parametrický rozpočet | Počet nezávislých trénovatelných skalárů před spuštěním běhu. |
| Maska | Předem určené polohy vah, které jsou pevně nulové. |
| Sdílený koeficient | Jediný učený skalár, který určuje více prvků matice $B$. |
| Referenční logit | Pevný nulový výstup pro jednu třídu vedle dvou dynamických logitů. |
| Tvrdé routování | Deterministické rozhodnutí podle skóre, zda vrátit aktuální výstup. |
| Podmnožina příznaků | Předem zvolená část čtyř standardizovaných atributů Iris. |
| MAC | Násobení a přičtení v afinním výpočtu, evidované podle skutečně provedené cesty. |
