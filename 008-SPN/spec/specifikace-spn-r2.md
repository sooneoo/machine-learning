# 008-SPN R2 · Funkční vstupy a algebraická komprese

| Údaj | Hodnota |
|---|---|
| Projekt | 008-SPN, budoucí engine ASPN |
| Revize | R2, revize 2 |
| Stav | Implementace a měření ověřeny, závěr k posouzení |
| Reference | SPN baseline e25be42, R1 186836c |
| Platforma | Linux x86-64, FP32 |

## Účel a rozsah

Ověřit bezpečné zjednodušování FMA grafu, funkční závislost na
vstupech a vliv obou změn na automatické nalezení malého
funkčního klasifikátoru. R1 bez stabilizace splnila strukturální
robustní práh na třech splitech. Na splitech 52–53 však měly
nenulovou citlivost ke všem příznakům jen dva a tři seedy z pěti.

R2 zachová DAG, FMA, Adam, stabilní identitu parametrů, snapshoty,
lokální mutace, FP32, Dataset, FFN/FMA reference a generický
interpret. Nezavádí JIT, generování trénovacího kódu, rekurenci,
routování, experty, clipping ani populační hledání. Volitelné
heuristiky se v první etapě neměří.

| Hypotéza | Ověření |
|---|---|
| H1 · Bezpečná komprese | Před/po úklidu stejného grafu s původními vahami, Adam a gradienty. |
| H2 · Funkční kritérium | Samostatná ablace masky, srovnání robustnosti na třech splitech. |
| H3 · Efektivita | Minimální robustní limit a skutečné náklady inference, hledání a paměti. |

## Matematika

FMA uzel počítá $y=ab+c$ a v obráceném topologickém pořadí
akumuluje $\frac{\partial L}{\partial a}=gb$,
$\frac{\partial L}{\partial b}=ga$ a
$\frac{\partial L}{\partial c}=g$.
Původní mechanika zůstává popsána ve
[specifikaci SPN](specifikace-spn.md) a
[specifikaci R1](specifikace-spn-r1.md).

Bezpečné algebraické transformace pro neměnné konstanty jsou

$$
FMA(0,b,c)=FMA(a,0,c)=c,
\qquad FMA(1,b,0)=b,
\qquad FMA(a,1,0)=a.
$$

FMA tří konstant se vyhodnotí jedním `fmaf` a výsledek se uloží
jako konstanta. Dva uzly se stejnou uspořádanou trojicí operandových
ID mohou sdílet výsledek. Nedosažitelné uzly a nepoužívané parametry
se odstraní. Přepisy se neaplikují na okamžitě nulový trénovatelný
parametr nebo na dva nezávislé parametry se stejnou hodnotou.
Zachovávají význam v reálné aritmetice, FP32 může mít odchylku
kvůli zaokrouhlení, znaménku nuly či nefinite. Obecné přeskupování
aritmetiky, rozvoj polynomů a změny parametrizace nejsou povoleny.

Výstupní kontrasty $d_k=l_k-l_3$, $k\in\{1,2\}$, nezávisí
na společném posunu logitů. Pro datasetový díl $D$ definujeme

$$
S_i(D)=\max_{x\in D,k}
\left|\frac{\partial d_k}{\partial x_i}\right|,
\qquad
R_i(D)=\sqrt{\frac{1}{2|D|}\sum_{x\in D}\sum_{k=1}^2
\left(\frac{\partial d_k}{\partial x_i}\right)^2}.
$$

Zaznamená se relativní citlivost $S_i/\max_j S_j$, při nulovém
maximu 0. Primární maska má práh
$\tau=\max(10^{-6},10^{-4}\max_j S_j)$ a bit $i$ je aktivní při
$S_i>\tau$. Zvlášť se počítá train a val, historická maska $S_i>0$
a diagnostické kombinace absolutních prahů $10^{-7},10^{-6},10^{-5}$
s relativními prahy $0,10^{-5},10^{-4},10^{-3}$. Volba prahu se
po měření neupravuje. Perturbační kontrola checkpointů používá

$$
T_i(D)=\max_{x\in D,k}
\frac{|d_k(x+0{,}01e_i)-d_k(x-0{,}01e_i)|}{0{,}02}.
$$

Uvedeme absolutní a relativní odchylku od $S_i$, případy
nulového rozdílu a nefinite. Maska ani konečný počet sond
nedokazuje globální funkční závislost či význam příznaku.
Plná maska je kontrolní podmínka experimentu.

## Provedení

```mermaid
flowchart LR
    R["Runner R2 · benchmark"] --> P["Politika R2 / fáze R1"]
    P --> M["SPN Structure · původní mutace"]
    P --> S["SPN Simplify · transakční přepisy"]
    P --> C["SPN Sensitivity · kontrasty"]
    M --> N["SPN Network · stabilní ID / plán"]
    S --> N
    C --> I["FMA interpret a zpětný průchod"]
    P --> O["SPN Optimizer · Adam"]
    O --> I
    N --> I
    R --> D["Dataset"]
    D --> O
    D --> S
    D --> C
    R --> H["HAL · čas a RSS"]
```

Skutečný `Fma_Graph` už umí až osm hustých konstant.
`Spn_Network` má stabilní reference konstant 0, 1, −1 a
rezervovaný prostor pro tři hodnoty. `spn_compact` zachovává
ID a momenty živých parametrů. `fma_backward` již přijímá
volitelný gradient vstupů a umožňuje seedovat libovolný
výstupní adjoint. Nová diagnostika jej může použít přímo.

| Varianta implementace konstant | Výhody a omezení |
|---|---|
| Doplnění stabilních neměnných konstant do stávajícího SPN a jeho hustého FMA plánu | Doporučený návrh. Až 8 současně živých konstant podle stávající kapacity FMA, bez zásahu do interpretu. Rezervace a nové snapshoty zvětší paměť R2. Oddělená sestavovací cache zachová původní reprezentaci R1. |
| Ponechání pouze 0, 1, −1 | Menší stav a identické staré snapshoty, ale například FMA(1,1,1) by nešlo složit do konstanty. Nesplní všechna pravidla úkolu. |
| Symbolický polynom nebo nový interpret | Složitější, vyšší a méně predikovatelné náklady. Vybočuje z rozsahu R2. |

Navržená implementace použije v R2 stávající typ konstantního
odkazu se sloty pro další nejvýše pět hodnot. Shodné konečné
konstanty se sdílejí, nepoužité sloty lze uvolnit. Pokud
kapacita osmi současně živých konstant nestačí, transakce se
bezpečně odmítne a důvod se zaznamená. Formát snapshotu SPN1
zůstává čitelný. Nové hodnoty budou ve verzi SPN2 se
zachováním všech ostatních polí a stabilních ID. Kód R1 a
jeho běžný build zachovají původní rozložení stavů.

Přepisy se provedou deterministicky v topologickém pořadí,
s nahrazením všech odběrů včetně výstupů, úklidem mrtvých
hodnot a opakováním do pevného bodu. Každý úspěšný přepis
odstraní nejméně jeden živý uzel, proto stačí maximálně 64
úspěšných kroků. Do logu se zapíše typ, původní a výsledná
ID a počty odstraněných uzlů a parametrů. Neplatný plán,
nedostatek konstant nebo numericky nepřípustné zjednodušení
obnoví celý stav. Přeživší parametr se ověří podle ID
včetně vah, inicializačních údajů, Adamova stavu a stáří.

Ekvivalence se ověří na všech 120 train/val řádcích a na
16 deterministických sondách vytvořených samostatným RNG
v rozsahu jednotlivých standardizovaných trénovacích
příznaků. Sondy dostanou cyklické one-hot cíle pouze pro
ověření parametrických gradientů. Pro logity, kontrasty, CE
a gradienty každého zachovaného parametru se použije
$|a-b|\le 10^{-6}+10^{-5}\max(|a|,|b|)$, třídy musí souhlasit.
Kontrolují se i všechny živé mezivýsledky a nefinite.
Odmítnutá skupina přepisů nezmění původní stav.

Diagnostika používá lokální buffery stop, adjointů a gradientů,
původní hodnoty Datasetu a samostatný RNG. Eviduje počet
vyhodnocených vzorků, dopředných a zpětných průchodů a uzlů,
které tyto průchody navštívily. Dopředné uzly jsou FMA,
zpětné návštěvy se účtují zvlášť. Čas a rezervaci pracovních
bufferů měříme odděleně od trénování.

## Politika výběru a rozpočet

Navazuje přímo na R1 bez stabilizace. Pro všechny varianty
zůstane stejný počáteční bias-only graf, RNG evoluce, datové
pořadí a lokální generátor `spn_mutate`. Surový kandidát po
dosavadním povinném úklidu nedosažitelných množin R1 musí
splňovat tvrdé limity a validaci před jakýmkoliv novým
algebraickým přepisem. Růstové mutace nemění starou živou
větev a předem se kontroluje i fyzická kapacita přidaných
parametrů a uzlů. Strukturní limity jsou 32 P, 64 FMA
a hloubka 16; u omezených běhů se zmenší pouze limit P.

```mermaid
flowchart TD
    G["Růst do epochy 600"] --> Q{"Přípustná kotva?"}
    Q -->|Ano| C["Komprese do epochy 1000"]
    Q -->|Ne| L["Růst do 840, potom pevný trénink"]
    C --> M["Stejně dotrénovaná kontrola a kandidáti"]
    M --> A{"Přípustná kopie?"}
    A -->|Ano| C
    A -->|Ne| B["Rollback a konec"]
```

V růstu kandidát musí zlepšit validační CE proti stejně
dotrénované kontrole o více než $10^{-5}$. Plná série
chrání dosud připojené strukturální cesty. U variant s
úklidem se srovnávají očištěné grafy a zaznamená se také
původní maska. Empirická maska před kotvou nerozhoduje.

Pro kompresi platí kvalita alespoň 27/30, pokles vůči
kotvě nejvýše jeden vzorek, validační CE nejvýše o 0,02
vyšší než kotva a pro mutaci přísně nižší

$$
K=0{,}02P/11+0{,}01C/8+0{,}005M/208.
$$

Každá složka $P,C,M$ musí být nanejvýš stejná jako v
kontrole. Logický účet je z baseline, včetně živých konstant.
U variant S a AS navíc kotva a všechny přípustné kompresní
kopie vyžadují plnou strukturální i empirickou masku na
train a val. U variant bez úklidu se pro rozhodnutí použije
původní strukturální maska, očištěná se měří na soukromé kopii.
V redukované variantě se požadavek na plnou masku vypíná.
Není-li přípustná žádná kopie, obnoví se poslední přípustný
checkpoint a běh skončí. Neúspěšná práce se započítá.

| Varianta | Úklid v evoluci | Funkční podmínka |
|---|---|---|
| R1 čistá reference | Ne, původní runner | Ne |
| R1 instrumentovaná | Pouze diagnostická kopie | Ne |
| R2-A | Ano | Ne |
| R2-S | Pouze diagnostická kopie | Ano |
| R2-AS | Ano | Ano |
| R2-AS-reduced | Ano | Ne, bez požadavku plné masky |

V rámci každého checkpointu se trénuje 30 epoch beze změny
a 10 epoch každý kandidát i kontrola, nejvýše čtyři platní
mutanti z 24 pokusů. Při pevném tréninku je celý 40epochový
interval bez návrhů. Maximálně 1000 epoch přijaté linie a
180 000 vzorků/12 000 dávek všech větví. Adam 0,001, batch 16
s poslední 10. U R2 udělá algebraický režim úklid před
lokálním tréninkem každé kopie i po něm, ještě před cenou.
Kopie bez úklidu se vyhodnotí s diagnostickým úklidem,
který se do živého modelu nepřenáší. Porovnáme čistý čas R1
a instrumentovanou kontrolu zvlášť. Kumulativní rozpočet a
shodné pracovní checkpointy se vykážou podle skutečných
aktualizací, a samostatně podle uplynulého času.

## Metodika výběru, uzamčené grafy a výstupy

Iris dělení 90/30/30, standardizace z train, split 51,
seedy 42–46. R2-AS má navíc oddělené limity 4, 8, 10, 12,
16, 24. U všech běhů se nejprve uzamkne validace. Pro
výběr metody a limitu mezi R2-A/S/AS a limity AS rozhodne
robustnost podle R2 (5/5 obě empirické masky a čistá
strukturální maska, 4/5 na prahu, průměr alespoň 90 %,
platná přijatá linie), dále menší medián P, K, CE a jméno.
Pokud žádná konfigurace nesplní podmínky, výběr se označí
za průzkumný, podle počtu plně přípustných seedů a kvality.
Redukovaná varianta se neúčastní volby plného modelu.

R2-AS s výchozím limitem 32 a vybraný postup/limit, pokud se
liší, se zopakují na splitech 52 a 53 spolu s odpovídající
čistou a instrumentovanou R1. Původní FFN19, FFN16, FMA11,
FMA10, plnou SPN baseline a adaptivní R1 znovu změříme
na stejném stroji. Zachováme benchmark 128 vstupů, 24 průchodů,
zahřátí a sedm měřených sérií. Test je otevřen až po volbě
varianty, limitu a konkrétních grafů. Historické testy Iris
již byly publikovány a nejde o nezávislou novou úlohu.

Archiv R1 skutečně obsahuje graf
`cap-12-42-51-validation/final-00.graph`, bajtově shodný s
`compress-25.graph`. Podle graph-statistics má 5 P, 12 uzlů,
masku 15, tři nelineární uzly a pět sdílených uzlů.
Připraví se originál i bezpečně zjednodušená kopie
s původními vahami. Stejnou kontrolu dostanou dva skutečné
dříve uložené dvouparametrové grafy (baseline a R1).
Pro všechny finální grafy vybrané série R1 bez stabilizace
se provede post-hoc úklid s původními vahami a bez učení.
Pro tři jmenované konkrétní grafy a vybraný R2 graf se
provede párové uzamčené trénování 1000 epoch s pěti seedy.
Inicializační hodnoty se vytvoří v pořadí původních
parametrů podle jejich uloženého obecného schématu a
přenesou se podle stabilních ID do zjednodušeného grafu.
Adam se inicializuje nově. Tím se zachovají stejné počáteční
hodnoty odpovídajících parametrů, i pokud jiné odpadly.

Nejmenší konkrétní R2 graf se volí výhradně podle plné
funkční masky a prahu 90 % na validaci, pak P, C, M,
ztráty a deterministického identifikátoru. Bez přípustného
kandidáta se případná další topologie označí za průzkumnou.
Zaznamená se robustnost pro prahy 85, 90 a 93 %, jednotlivá
minima, mediány a rozptyl. Průměr zahrnuje i běhy bez kotvy.

Revidované výstupy budou v
`.cache/linux_x86_64/r2/results-r2/`, včetně všech tabulek
R1 a nových tabulek algebraic-rewrites, equivalence-checks,
input-sensitivity, input-mask-summary, sensitivity-thresholds,
locked-graph-retraining. Architektury a provenance originálů,
zjednodušených grafů, růstu, kotev, komprese a finálních grafů
se uloží odděleně. V kořeni bude `008-SPN-R2-vysledky.zip`.
Starší archivy a exporty se nepřepíší.

## Přejímka a výsledky

Testy R1 a baseline zůstanou zachovány. R2 doplní bezpečné
identity a konst. skládání včetně výsledku mimo 0/1/−1,
sdílení přesných uzlů a pevný bod, nulovou trénovatelnou
váhu a nezávislé rovné váhy, neúčinné a rušící se vstupy,
společný posun logitů (přes obecný Fma_Graph), FP64 numerické
gradienty nelineárního grafu, stabilní ID a Adam po úklidu,
rollback, neproměnný stav diagnostiky, limity a replay
celého R2 běhu. Instrumentovaná R1 musí reprodukovat
numerický výsledek čisté R1. Podrobnost rozhodnutí a práce
se ověří vůči CSV.

### Ověřené výsledky

Na Linux x86-64 prošlo 10 skupin původních testů v čisté sestavě
a 13 skupin v sestavě R2. Na základě CSV byla ověřena konzistence
27 962 záznamů masek, 3 978 checkpointů, 2 441 kandidátských
dávek a 623 přijatých kompresí v instrumentovaných bězích.
Realizováno bylo 310 trénovacích běhů a 79 post-hoc kontrol.
Párová kontrola čisté a instrumentované R1 reprodukovala numerické
výsledky všech 15 běhů na splitech 51–53. Opakování vybraného
R2 běhu reprodukovalo uložené grafy a numerické výstupy.
Starší archivy a zdrojové reference zůstaly zachovány.
Časy nejsou součástí požadavku na numerickou identitu.

#### Hledání na splitu 51

Průměry pěti seedů. Sloupec plná udává počet grafů s plnou
strukturou aj empirickou maskou na train a val. Úspěch vyžaduje
též průměr alespoň 90 %, nejméně čtyři seedy na prahu a platnou
numeriku v rozpočtu.

| Varianta | Val % | Test % | P | FMA | M (B) | Plná | Seedy ≥90 % | Robustní |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R1 | 92,67 | 94,00 | 12,6 | 20,4 | 286,8 | 5 | 4 | ano |
| R2-A | 93,33 | 93,33 | 11,8 | 17,6 | 266,4 | 5 | 4 | ano |
| R2-S | 92,67 | 94,00 | 12,6 | 20,4 | 286,8 | 5 | 4 | ano |
| R2-AS | 93,33 | 93,33 | 11,8 | 17,6 | 266,4 | 5 | 4 | ano |
| R2-reduced | 94,00 | 94,00 | 11,0 | 16,0 | 254,4 | 3 | 4 | redukovaná série |
| AS limit 4 | 73,33 | 70,00 | 4,0 | 2,6 | 146,6 | 0 | 0 | ne |
| AS limit 8 | 88,00 | 92,67 | 6,0 | 8,8 | 193,6 | 4 | 3 | ne |
| AS limit 10 | 91,33 | 93,33 | 7,0 | 9,2 | 201,2 | 5 | 4 | ano |
| AS limit 12 | 92,00 | 90,67 | 8,8 | 13,0 | 228,2 | 5 | 4 | ano |
| AS limit 16 | 92,00 | 94,00 | 9,8 | 14,8 | 244,4 | 5 | 4 | ano |
| AS limit 24 | 93,33 | 93,33 | 11,8 | 17,6 | 266,4 | 5 | 4 | ano |

Výběr podle validace uzamkl AS s limitem 10, medián P byl 5.
Jednotlivý nejmenší přípustný R2 graf pochází z limitu 8,
seed 42, checkpoint 25, s 3 parametry a 7 uzly, val 93,33 %.
Limit 8 jako celek kritérium nesplnil. Podrobné prahy 85, 90
a 93 % jsou v minimum-configurations.csv.

![Měřená konvergence Iris](graf-spn-r2-uceni.svg)

![Vývoj struktury FMA](graf-spn-r2-struktura.svg)

#### Ověření na dalších splitech

| Varianta | Val 52 % | Plná 52 | Test 52 % | Val 53 % | Plná 53 | Test 53 % |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 93,33 | 2/5 | 93,33 | 98,00 | 3/5 | 100,00 |
| R2-A | 93,33 | 5/5 | 92,67 | 99,33 | 4/5 | 98,00 |
| R2-S | 94,00 | 5/5 | 93,33 | 98,00 | 5/5 | 99,33 |
| R2-AS | 93,33 | 5/5 | 92,67 | 99,33 | 5/5 | 98,00 |
| AS limit 10 | 92,00 | 4/5 | 92,67 | 98,67 | 4/5 | 97,33 |

Výchozí AS splnila přísnou robustnost na všech třech splitech.
Sama funkční podmínka S rovněž splnila robustnost, zatímco A
na splitu 53 ponechala jeden graf bez plné empirické masky.
Tvrdý limit 10 ztratil plnou masku u seedu 43 na obou dalších
splitech. Dosud tedy není doložen robustní limit pod 11 napříč
všemi třemi splity. Výsledky pocházejí z téhož datasetu.

#### Algebraické přepisy a uzamčené grafy

V 27 962 skupinách kontrol bylo 2 630 neprázdných přepisů,
481 aplikovaných skupin a žádné zamítnutí ekvivalence.
Maximální rozdíl logitů, kontrastů a CE byl nula, maximální
absolutní odchylka gradientu 0,000244140625 splnila
kombinovanou toleranci. U 75 archivovaných grafů R1 se
32 zjednodušilo, odstranilo se 84 FMA uzlů a žádný parametr.
U 10 grafů se změnila strukturální maska. Neshoda původní
strukturální masky s průnikem train/val empirických masek
klesla z 10/75 na 0/75. Jedná se o výsledek na zkoumaných
grafech a datech, nikoliv obecnou záruku závislosti.

| Graf | P | FMA před → po | M před → po (B) | Val nového trénování % | Test % | Plná |
|---|---:|---:|---:|---:|---:|---:|
| R1 pětiparametrový | 5 | 12 → 10 | 208 → 194 | 96,67 | 93,33 | 5/5 |
| R1 redukovaný | 2 | 6 → 4 | 158 → 148 | 90,00 | 93,33 | 0/5 |
| Baseline dvouparametrový | 2 | 6 → 6 | 158 → 158 | 93,33 | 93,33 | 5/5 |
| R2 vybraný konkrétní | 3 | 7 → 7 | 167 → 167 | 90,00 | 96,67 | 5/5 |

Každá dvojice byla trénována od nové inicializace v pěti seedech
se shodnými hodnotami odpovídajících parametrů, celkem 40 běhů.
U pětiparametrového grafu byla ověřena totožnost archivovaného
final-00 a compress-25. Po úklidu původních vah zůstala
val CE 0,0715277575. Oba tvary po novém trénování reprodukovaly
val CE přibližně 0,04825 a test CE 0,28588. U redukovaného
grafu zůstala val CE 0,198839306 a maska se změnila z 15 na 12.

Příklad původní falešné cesty redukovaného R1 grafu, kde
$u=q x_4$ a $v=0x_1+u$, $w=0x_2+v$:

```mermaid
flowchart LR
    x4 --> u["FMA(q,x4,0)"]
    u --> v["FMA(0,x1,u)"]
    x1 --> v
    v --> w["FMA(0,x2,v)"]
    x2 --> w
    w --> a["FMA(q,x4,w)"]
    w --> b["FMA(x3,w,0)"]
    x3 --> b
    b --> c["FMA(p,b,p)"]
    a --> l1["Logit 1"]
    c --> l2["Logit 2"]
    z["0"] --> l3["Logit 3"]
```

Po úklidu zůstává funkce $(2u,p(x_3u+1),0)$.

```mermaid
flowchart LR
    x4 --> u["FMA(q,x4,0)"]
    u --> a["FMA(q,x4,u)"]
    u --> b["FMA(x3,u,0)"]
    x3 --> b
    b --> c["FMA(p,b,p)"]
    a --> l1["Logit 1"]
    c --> l2["Logit 2"]
    z["0"] --> l3["Logit 3"]
```

Úplné diagramy se stabilními ID jsou rovněž ve výsledcích.

#### Náklady a numerika

Měřeno na Intel Core i7-3537U, GCC 16.2.1, -O2 -march=native.
Hardware nemá nativní instrukci FMA, výpočet používá fmaf
z libm. Benchmark používá zahřátí, sedm sérií, 24 průchodů
a 128 vstupů. Časy níže jsou průměry pěti seedů na splitu 51,
přibližné a ovlivněné variabilitou nanosekundových měření.

| Varianta | Celá práce (ms) | Adam aktualizace | Logická inference (B) | Třída (ns) |
|---|---:|---:|---:|---:|
| R1 čistá | 86,69 | 11 232 | 286,8 | 155 |
| R1 instrumentovaná | 153,41 | 11 232 | 286,8 | 164 |
| R2-AS | 149,95 | 11 808 | 266,4 | 164 |
| AS limit 10 | 86,42 | 9 360 | 201,2 | 87 |
| FMA11 | 60,41 | 6 000 | 208 | 74 |
| FFN19 | 38,48 | 6 000 | 96 | 39 |
| R2 3P uzamčený | 34,12 | 6 000 | 167 | 69 |

Čistá R1 a instrumentovaná R1 vykonaly stejnou trénovací
práci. Diagnostika instrumentované R1 zabrala průměrně
36,36 ms, u AS 28,05 ms a u limitu 10 14,48 ms.
Limit 10 zpracoval průměrně 140 400 trénovacích vzorků
a 1 240 020 FMA v dopředných trénovacích průchodech.
Cena validační a diagnostické práce je oddělená v
search-cost.csv, diagnostic-work.csv a base-training-work.csv.
Srovnání při podobném počtu aktualizací a čase je v
cost-matched.csv. Logická paměť interpretu nezahrnuje
veškerou rezervovanou kapacitu, snapshoty a diagnostiku.
Tyto položky a RSS jsou uvedeny samostatně v runs.csv.
Maximální konečná aktivace R2 byla 819 658,188,
maximální absolutní gradient 54 537,5859 a norma 54 714,8514.
Ve vykonaných bězích nebylo numerické selhání; velké konečné
hodnoty zůstávají relevantním rizikem.

![Naměřené náklady](graf-spn-r2-naklady.svg)

FMA11 má na splitu 51 val 94 % a test 96,67 %, FFN19
val 90 % a test 96,67 %. Limit 10 šetří nezávislé parametry
a logickou paměť proti FMA11, provádí ale průměrně více FMA
a má nižší přesnost a vyšší latenci. Uzamčený graf 3P
má proti FMA11 menší P, C i M; proti FFN19 má stále vyšší
logickou paměť i naměřenou latenci. Obecná převaha celého
hledání ani struktury v praktické výkonnosti doložena není.

Výstupy obsahují kompletní měření jednotlivých seedů, včetně
nepřípustných koncových stavů, diagnostických prahů, perturbací,
rollbacků, skutečných rozpočtů a snapshotů. Reprodukční
příkazy jsou v README. Testovací sada je vyhodnocena až po
uzamčení výběru na validaci. Volitelné zásahy do generátoru,
clipping a změny prahů jako řídicích podmínek nebyly provedeny.

## Závěr

H1 je podpořena: povolené algebraické přepisy odstranily
redundantní uzly a falešné vstupní cesty při ověřené ekvivalenci
a zachované trénovatelnosti párových grafů.

H2 je podpořena: explicitní funkční podmínka S i kombinace AS
dosáhly plné empirické masky u všech seedů na třech splitech.
Samotný úklid A ji nezaručil. Diagnostika má měřitelný časový
náklad a empirická citlivost závisí na datech a zvoleném prahu.

H3 je podpořena částečně: limit 10 byl robustní na splitu 51,
ale nikoli na splitech 52 a 53. Konkrétní graf s 3 parametry
a 7 uzly je znovu trénovatelný a plně citlivý. Jeho existence
neprokazuje, že jej algoritmus nalezne spolehlivě při těsném
rozpočtu. Známý dvouparametrový baseline graf zůstává rovněž
funkční. Automatická optimalizace má stále omezení explorace.

DAG interpret a kontrola komprese jsou funkčním základem pro
další výzkum. Uzavření DAG etapy je obhajitelné jako ověření
mechanismu, zatímco spolehlivé hledání při malém rozpočtu
zůstává otevřeným problémem. Rozhodnutí o pokračování k rekurzi
a schválení závěru náleží vlastníkovi experimentu.

## Slovník pojmů

| Termín | Význam |
|---|---|
| FMA | Fúzovaný součin a součet tří operandů. |
| DAG | Orientovaný acyklický výpočetní graf. |
| Stabilní ID | Identifikátor uzlu nebo parametru nezávislý na poloze v kompaktním poli. |
| Pevný bod | Stav grafu, v němž již žádný povolený přepis nezmění strukturu. |
| Logitový kontrast | Rozdíl logitů, podle něhož se měří citlivost klasifikátoru. |
| Empirická maska | Příznaky s pozorovanou kontrastní derivací nad zvoleným prahem. |
| Kotva | Uložený přípustný stav na konci růstu, od nějž se odvozují limity komprese. |
| Snapshot | Úplný graf, hodnoty a stav optimizeru, potřebné pro obnovu. |
| Sonda | Deterministický konečný vstup pro dodatečnou numerickou kontrolu. |
