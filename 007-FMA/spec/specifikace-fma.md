# 007-FMA · Statická síť z uzlů FMA

| Údaj | Hodnota |
|---|---|
| Projekt | `007-FMA` |
| Revize | 3 |
| Datum | 2026-12-18 |
| Stav | Experiment uzavřen, závěr schválen |
| Referenční revize | `e121fbd`, uzavřený 006-RRN |
| Platforma | `linux_x86_64` |

## Cíl a rozsah

Ověřit, zda statické grafy FMA klasifikují Iris při srovnatelné
nebo lepší kvalitě a nižší ceně než konvenční FFN. Najít nejmenší
ověřený rozpočet s plnými a s omezenými vstupy. Cena zahrnuje
učené parametry, operace, latenci a paměť. Přesnost se zapisuje
v procentech, latence v mikrosekundách na vzorek, objem paměti
v bajtech a špička RSS v MiB. Topologie je předem daná. Směrování,
rekurence a strukturální plasticita jsou mimo rozsah.

## Konceptuální model

Uzel vypočte $y=ab+c$. Operandy jsou standardizované vstupy,
pevné konstanty, nezávislé nebo sdílené parametry a výstupy
předchůdců. Skryté reprezentace i nenulové logity vznikají
pouze těmito uzly, případně přímým odkazem na terminál.
Výstupní softmax, křížová entropie a argmax leží za grafem.
Nelinearita vůči datům vzniká, pokud oba činitelé obsahují
datový signál. Skládání dává polynomy. Rozsah možných stupňů
sám o sobě neurčuje přesnost ani počet operací.

Pro $g=\frac{\partial L}{\partial y}$ se v obráceném topologickém
pořadí přičítají příspěvky

$$
\frac{\partial L}{\partial a}=gb,\qquad
\frac{\partial L}{\partial b}=ga,\qquad
\frac{\partial L}{\partial c}=g.
$$

Při dvou shodných operandech se sečtou oba příspěvky. Stejné
pravidlo platí pro opakovaně použité uzly a sdílené parametry.
Gradient popisuje matematický graf nad reálnými čísly a
diference jej ověřují nezávislým vyhodnocením ve FP64.

## Kandidáti a rozhodnutí o provedení

Referenční $w=2,D=0$ má dva neurony tanh a tři logity, 19
parametrů. V 006-RRN dosáhl 90 % validace a 96,67 % testu
u každého seedu. Původních 20 specializací FFN zůstává
matematicky shodných. Samostatná kontrola bez vnitřních kroků
používá šířky 1–3, dvě nebo tři učené hlavy a všech 15 masek
příznaků. Tři duplicitní konfigurace odkazují na původní FFN,
celkem vznikne 107 referencí. Dvoulogitové hlavy doplňují
třetí logit nulou. Parametrický rozpočet této kontroly je
$w(d+1)+k(w+1)$ pro $d$ vstupů a $k$ učených logitů.

| Rodina FMA | Na každé neprázdné masce příznaků | Počet grafů |
|---|---|---:|
| Malé sdílené grafy | Signál $s$ je průměr použitých příznaků. Výstupy jsou $-s+b_1,0,s+b_2$ se sdíleným posunem nebo se dvěma posuny. Třetí možnost nahradí $s$ hodnotou $s+v s^2$, přidá jeden učený parametr. | 45 |
| Afinní kontrola | Řetězce FMA nad přímými vstupy se dvěma nebo třemi učenými logity. | 30 |
| Pevné kvadratické příznaky | Všechny mocniny, přímé a mocniny, všechny páry, přímé a páry, přímé a jeden kvadratický člen, přímé a všechny kvadratické členy. Pro jednu vstupní souřadnici odpadají duplicity a prázdné kombinace. Měří se dva logity. Tři logity se měří pro mocniny, přímé a mocniny a pro poslední kombinaci, pokud má nejvýše 32 parametrů. | 155 |
| Učené projekce | Hlavy nad $z^2+z$, nad $(z,z^2+z)$, nad $z_1z_2$, nad $(z_1,z_2,z_1z_2)$, nad stejnou trojicí se sdíleným posunem obou projekcí a nad $p^2+p$ pro $p=z_1z_2$. Dva logity ve všech případech, tři také pro $z^2+z$ a pro trojici s nezávislými posuny. | 120 |

Pro $q$ rysů má hlava $k(q+1)$ parametrů. Afinní projekce
má $d+1$ parametrů. Malé sdílené grafy pokrývají rozpočty
1, 2 a 3. Znaménka a pořadí tříd v nich jsou součástí předem
určené architektury. Nepoužívají konstanty fitované na datech.

| Volba | Náklady a rizika | Provedení |
|---|---|---|
| Interpret s plnou stopou | Jednoduchá adresa každé hodnoty, paměť roste s uzly. | Plná stopa pro trénink a kontrolní porovnání inference. |
| Interpret s životností | Dodatečný plán a nepřímé indexy, menší pracovní prostor u úzkých grafů. | Opětovné použití slotů po posledním čtení, měřit spolu s bajty plánu. |
| Přímý C výpočet | Větší text binárky, překladač může držet uzly v registrech. | Generovat ze stejného popisu grafu, změřit shodu i čas při stejných vahách. |
| Inicializace | Plný Glorot může v hlubších součinech zvětšit rozsahy. Příliš malé nebo nulové projekce mohou zeslabit gradient součinu. | Nenulové váhy SplitMix64 a Glorot, u učených projekcí násobek 0,5, nulové běžné posuny. U malé sdílené hlavy posun −0,25 a nulový kvadratický koeficient s přímým signálem. |

## Architektura programu

```mermaid
flowchart LR
    M["Main · pevný plán"] --> B["Benchmark · čas, kvalita a export"]
    D["Dataset · rozdělení a standardizace"] --> B
    B --> F["FF_Optimizer a FF_Network"]
    B --> O["FMA_Optimizer · gradienty a Adam"]
    G["Popis DAG · uzly, konstanty a výstupy"] --> N["FMA_Network"]
    O -->|Parametry a trénovací stopa| N
    N -->|Interpret a přímý výpočet logitů| B
    B --> H["HAL · hodiny a špička RSS"]
```

```mermaid
flowchart LR
    X["Vstupy"] --> Z["Afinní projekce jako řetězec FMA"]
    Z --> Q["FMA(z,z,z)"]
    Z --> L["FMA akumulace logitů"]
    Q --> L
    L --> C["Tři logity, případně jeden pevný"]
```

`Dataset`, původní `FF_Network`, `FF_Optimizer`, pomocný Adam
a linuxový HAL jsou lokální kopie z 006-RRN. Benchmark přebírá
podmínky měření, zjednoduší výsledek inference na logity a vede
oddělené měření jednotlivých způsobů vyhodnocení. Spouštěč je
jeden pro všechny varianty. Topologie jsou neměnné a sdílené,
parametry a pracovní buffery vlastní volající. Validace grafu
odmítá neplatné odkazy a cykly a připraví topologické pořadí
a plán slotů. Rozměry jsou předem omezené a buffery leží na
zásobníku. Výpočetní funkce předpokládají platný inicializovaný
graf, platnou životnost bufferů a normalizovaný konečný vstup.

Výpočet používá `fmaf`. Měření na aktuálním CPU povolí
hardware stejného profilu pro FFN a FMA a prohlédne skutečný
strojový kód. Účty rozliší matematické FMA, knihovní volání,
strojové instrukce a měřenou latenci. Operandy, hloubka,
konstanty, topologie a pracovní prostor se evidují odděleně.

## Metodika

Iris má rozdělení 90/30/30, seed rozdělení 51 a nezávislý
seed promíchání `0xa6c172e34b592d08`. Standardizace používá
jen trénovací průměry a populační odchylky. Každý kandidát
používá pět seedů 42–46, 1 000 epoch, dávku 16 (poslední 10),
křížovou entropii a FP32 Adam s krokem 0,001, korekcí momentů
a nastavením $\beta_1=0{,}9$, $\beta_2=0{,}999$,
$\varepsilon=10^{-8}$. Hledání zahrnuje 457 kandidátů
a 2 285 základních validačních běhů před ablacemi a testem.

Práh je splněn při průměrné konečné validaci alespoň 90 %
a nejméně čtyřech z pěti seedů na prahu. Všech pět musí
dokončit trénování bez zjištěného NaN nebo Inf. Vedlejší minima
použijí 85 a 93 %. Pro každou sérii se zaznamená nedominovaná
množina podle přesnosti, parametrů, operací, paměti a latence.
Shodný parametrický rozpočet se dále řadí podle validační
přesnosti, validační ztráty a deterministického identifikátoru.
U plné masky se ověří strukturální cesta všech příznaků
a pozorovaná citlivost rozdílů logitů na validaci. Nulová
pozorovaná citlivost sama nedokazuje globální nezávislost.

Vybrané konfigurace se po uzamčení na validaci reprodukují
pro test. Doplňková rozdělení se seedy 52 a 53 používají stejné
uzamčené architektury a nové trénování. U vybraných nelineárních
modelů ablace nahrazuje datový součin $ab$ součtem $a+b$ a
zachovává třetí operand uzlu jako další sčítanec. Graf se
vytrénuje znovu a porovná s přímou afinní kontrolou. U obou
provedení se zveřejňuje skutečný počet operací a parametrů.

Benchmark používá stejných 128 předem připravených vstupů
jako 006-RRN, 24 průchodů na sérii, jedno zahřátí a sedm
měřených sérií. Sleduje třídu a softmax odděleně a měří bez
výpisu uvnitř časového intervalu. Trénovací čas zahrnuje
promíchání, dopředný a zpětný výpočet a Adam. Diagnostika
nepatří do čistého času. Paměť inference počítá parametry
a výstupní prostor. U interpreta přidává popis grafu,
konstanty, plán a živé sloty. U přímého výpočtu přidává
logický rozpočet konstant a zásobník funkce hlášený GCC.
Instrukční reprezentace je součástí kódu. Špička RSS se měří
na úrovni samostatného procesu.

`scripts/generate.py` vytváří popis a přímé C funkce ze stejné
definice. `src/fma_network.c` validuje graf a používá
nejnižší volný slot po posledním čtení hodnoty.
`src/fma_optimizer.c` akumuluje gradienty uzlů v obráceném
pořadí. `src/fma_benchmark.c` a `src/ff_control.c` napojují
grafy a kompaktní FFN na společný benchmark. `scripts/run.py`
ukládá jednotlivé běhy a stav, souhrny, uzamčený výběr,
statistiky grafů, ablace, latence, stabilitu, epochy a test.
`scripts/verify-results.py` ověřuje návaznost exportů a
dopočítává životnosti uzlů a páry počtu výstupních logitů.
Grafy a úplný měřený export jsou součástí ZIP v kořeni projektu.

## Přijímací ověření

- Ruční dopředný výpočet grafu a shoda interpretu a přímého C.
- Centrální diference pro sekvenční i sdílené koeficienty,
  opakované operandy a mezivýsledky.
- Topologické pořadí, detekce cyklů, hranice identifikátorů,
  přesné počty uzlů, parametrů, použití, konstant a slotů.
- Opakovatelné rozdělení, standardizace a numerická část učení.
- Ověření úplnosti exportu a oddělení testu od výběru.

## Pozorovaný průběh a výsledky

Na Intel Core i5-12500H, Linuxu x86-64 a GCC 16.2.1 s
`-O2 -march=native` dokončilo běh všech 2 285 validačních
měření, 30 ablací, 155 oddělených testovacích přehrání
a 40 běhů na dalších rozděleních. V žádném běhu se nezjistilo
NaN či Inf. U hlubokých grafů dosáhlo největší pozorované
absolutní mezivýsledné skóre přibližně 4 578 a nejvyšší
norma gradientu 13,53. Prvotní validační průzkum zabral přibližně
93 s včetně diagnostiky a spouštění procesů, čisté trénování
v něm tvořilo přibližně 25,5 s. Plán obsahoval rozpočty FMA
1–4, 6–18, 20–22, 27 a 30. Zbylé počty do 32 nevznikly
v žádné z vyjmenovaných rodin.

Strojový kód obsahuje `vfmadd132ss` v interpretu i fúzované
instrukce v přímé funkci. V primárním vítězi odpovídalo osmi
matematickým uzlům sedm míst se strojovou instrukcí FMA.
Překladač může výpočet se známými konstantami zjednodušit.
Logity a třídy interpretu a přímých funkcí se na všech
porovnaných vstupech shodovaly. Přijímací testy diferenciálně
ověřily i dvojité odkazy na stejnou hodnotu a sdílení
parametrů. Přenosné sestavení bez `-march=native` používá
volání `fmaf` z libm a úspěšně prošlo stejnými jednotkovými
testy. V tomto sestavení se všech 100 000 referenčních
epoch FFN shodovalo s 006-RRN v přesnosti CSV pro trénovací
ztrátu, validační ztrátu a validační přesnost.

![Přesnost, latence a paměť malých modelů](graf-fma-rozpocty.svg)

### Nejmenší konfigurace a cena inference

Tabulka uvádí průměry pěti seedů. Latence je průměr
mediánů pro přímé určení třídy a paměť odpovídá přímému
provedení.

| Model | Použité vstupy | Parametry | Validace (%) | Test (%) | Testovací ztráta | Latence (µs) | Paměť (B) |
|---|---|---:|---:|---:|---:|---:|---:|
| Původní FFN tanh | čtyři | 19 | 90,00 | 96,67 | 0,082 | 0,0146 | 96 |
| Dvoulogitová FFN tanh | čtyři | 16 | 90,00 | 96,00 | 0,098 | 0,0207 | 180 |
| Afinní FMA, tři hlavy | čtyři | 15 | 90,00 | 95,33 | 0,110 | 0,0040 | 80 |
| Pevný kvadratický FMA | čtyři | 12 | 93,33 | 96,67 | 0,107 | 0,0038 | 72 |
| Učený kvadratický FMA | čtyři | **11** | **94,00** | **96,67** | 0,115 | **0,0035** | **68** |
| Sdílený afinní FMA | šířka korunního lístku | **2** | **90,00** | **93,33** | 0,593 | 0,0026 | 40 |

Model s 11 parametry má čtyři vstupní váhy a jeden posun ve
společné projekci $z$. Jediný uzel vypočte $h=z^2+z$.
Každý ze tří logitů je $u_i h+c_i$, dohromady šest
parametrů v hlavě. Graf má osm uzlů, maximální hloubku šest
a tři živé sloty. Citlivost kontrastů logitů na každý ze čtyř
příznaků byla pozorována ve všech pěti seedech. Stejná
architektura s dvěma učenými logity má devět parametrů
a v průměru 88,67 % validace. Původní desetiparametrová
afinní kontrola se dvěma hlavami dosáhla 85,33 %.

```mermaid
flowchart LR
    X["Čtyři standardizované vstupy"] --> Z["Čtyřuzlová afinní projekce z"]
    Z --> H["FMA(z,z,z)"]
    H --> A["První afinní logit"]
    H --> B["Druhý afinní logit"]
    H --> C["Třetí afinní logit"]
```

Dvouparametrový model používá čistě afinní logity
$(-x_4+b_1,0,x_4+b_2)$ se standardizovanou šířkou
korunního lístku. Hranici 90 % splnilo všech pět seedů.
Jednoparametrové varianty hlavní práh nesplnily. Pro 85 %
je minimum s plnými vstupy devět parametrů. Pro 93 % je
minimum s plnými vstupy 11 a s redukovanými vstupy devět
parametrů. Tato minima vycházejí z testované mřížky a její
předem určené parametrizace.

![Změřený vývoj přesnosti a ztráty](graf-fma-uceni.svg)

Proti původní 19parametrové FFN měl přímý jedenáctiparametrový
FMA model při shodné testovací přesnosti přibližně čtvrtinovou
latenci třídy a o 28 B menší evidovanou paměť inference.
Výpočet pravděpodobností trval 0,0187 µs proti 0,0297 µs.
Čisté trénování trvalo 10,9 ms proti 6,8 ms. Interpret
stejného grafu měl přibližně 0,023 µs na vzorek a 208 B
evidované paměti inference. Obě varianty měly špičku RSS
přibližně 3 MiB. Pozorovaný přínos latence a pracovní
paměti proto závisí na přímém vyhodnocení konkrétního grafu.

### Nelinearita a změna rozdělení

Afinní ablace jedenáctiparametrového modelu měla při stejném
počtu učených skalárů 90,67 % validační a 96,67 % testovací
přesnosti. Testovací ztráta klesla z 0,115 na 0,087.
Ablace dvanáctiparametrového modelu s pevnou mocninou
měla 90,67 % validace a opět 96,67 % testu. Výhoda
nelinearity v přesnosti se tedy objevila na primární validaci.
Oddělený test přínos nelinearity v přesnosti nepotvrdil.

Na uzamčených rozděleních 52 a 53 měl jedenáctiparametrový
model testovací přesnosti 94,67 % a 100,00 %. Původní FFN
dosáhla 93,33 % a 100,00 %. U afinního dvouparametrového
modelu klesla testovací přesnost na 86,67 % a 83,33 %.
FFN se stejným jediným příznakem a deseti parametry dosáhla
90,00 % a 100,00 %. Další rozdělení používají stejné vzorky
Iris v jiných rolích. Výsledky tak ukazují citlivost na
rozdělení uvnitř datasetu.

## Závěr

Přístup založený na afinní reprezentaci neuronu pomocí
elementární operace $FMA(a,b,c)=ab+c$ a grafové reprezentaci
neuronové sítě je ověřený a funkční. Skládání uzlů umožňuje
vytvářet afinní i nelineární zobrazení a analytická zpětná
propagace umožňuje učit sdílené parametry celého grafu.
Ověřena byla shoda interpretu a přímého statického výpočtu.

Graf FMA s 11 učenými parametry zachoval všechny čtyři
příznaky a dosáhl stejné průměrné testovací přesnosti
96,67 % jako původní FFN s 19 parametry. Přímý statický výpočet
přinesl nižší latenci a menší evidovanou paměť inference.
Trénoval se déle a na primárním testu měl vyšší křížovou
entropii. Ablace nepotvrdila samostatný přínos nelinearity
k testovací přesnosti. Nejmenší ověřené nastavení s omezenými
vstupy mělo dva parametry a na dalších rozděleních ztratilo
přesnost. Závěr se týká předem definovaných grafů, Iris a
uvedeného hardwarového a překladačového profilu.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| FMA | Výpočet $ab+c$ s jedním zaokrouhlením v použité implementaci. |
| DAG | Výpočetní graf, v němž přes závislosti nelze vrátit výsledek zpět do stejného uzlu. |
| Logit | Skóre třídy před převodem na pravděpodobnosti. |
| Afinní kontrola | Model bez násobení dvou signálů závislých na vstupu. |
| Maska vstupů | Výběr ze čtyř atributů Iris použitých grafem. |
| Životnost | Interval od výpočtu hodnoty po její poslední použití. |
| Slot | Paměťové místo, které lze po skončení životnosti použít pro další hodnotu. |
| Nedominovaná množina | Konfigurace, které v měřených kritériích nepřekonává jiná konfigurace současně. |
| Ablace | Znovu trénovaný graf se stejnou úlohou a potlačenou nelineární operací. |
| RSS | Rezidentní paměť celého procesu včetně režie programu. |
