# 008-SPN R1 · Fázová strukturální optimalizace

| Údaj | Hodnota |
|---|---|
| Projekt | 008-SPN (budoucí označení engine ASPN) |
| Revize | R1, 2 |
| Stav | Implementace a měření ověřeny, závěr k posouzení |
| Reference | baseline e25be42 |
| Platforma | Linux x86-64, FP32 |

## Účel a rozsah

Ověřit hypotézu, že oddělení růstu, stabilizace a komprese zvýší
spolehlivost nalezení malé funkční architektury. Baseline našel
dvouparametrový se šesti uzly nelineární graf, ale jeho plná
série dosáhla průměrně 78,67 % validační přesnosti a nedosáhla
robustního 90% cíle. Přesná příčina stagnace zůstává otevřená.

R1 mění strategii výběru mutací. Zachovává FMA uzel, generický
interpret, DAG, FP32, Adam, stabilní identitu parametrů, snapshoty
a lokální mutace. JIT, generování trénovacího kódu, rekurence
a směrování podsítí zůstávají mimo rozsah.

## Teorie

Graf vychází z $(l_1,l_2,l_3)=(b_1,b_2,0)$ s dvěma učenými
parametry. Každý uzel vypočítá $y=ab+c$ a v obráceném
topologickém pořadí akumuluje adjointy
$\frac{\partial L}{\partial a}=gb$,
$\frac{\partial L}{\partial b}=ga$,
$\frac{\partial L}{\partial c}=g$.
Neutrální nová větev $y'=\alpha h+y$ s $\alpha=0$
zachová funkci a umožní učení přes
$\frac{\partial L}{\partial\alpha}=gh$.

Strukturální náklad

$$
K=0{,}02P/11+0{,}01C/8+0{,}005M/208
$$

používá počet nezávislých vah $P$, živých FMA $C$ a logickou
paměť interpretu $M$ v bajtech. Normalizace je z ověřené
[baseline](specifikace-spn.md). Trénování vždy minimalizuje
trénovací cross-entropy, výběr struktury používá validaci.

## Architektura a volby

```mermaid
flowchart LR
    R["Runner / benchmark R1"] --> S["Řízení fází R1"]
    S --> M["SPN Structure · lokální návrhy"]
    S --> O["SPN Optimizer · Adam"]
    M --> N["SPN Network · stabilní ID a plán"]
    O --> N
    R --> D["Dataset · stejná data"]
    O --> D
    N --> I["FMA interpret"]
    R --> H["HAL · čas a RSS"]
    R --> X["Oddělené CSV a snapshoty"]
```

Stávající `spn_network.c`, `spn_optimizer.c`, `spn_structure.c`
a `spn_benchmark.c` poskytují kompaktní plán, trénink dávky,
kopii kompletního optimizeru a Datasetu a výběr kontrolního
kandidáta. R1 dostane oddělené řízení fází a vstup do runneru.
Původní běhy a výsledky baseline se zachovají. Nový build a
výstupy budou v samostatné cache. Matematické moduly se nepřepisují.
Řízení fází je v `src/spn_r1_policy.c`, kandidátský cyklus
v `src/spn_r1.c`. Pro příkazy reprodukce viz [README](../README.md).

| Přístup | Dopad a rizika |
|---|---|
| Oddělené fáze s pevným plánem | Primární návrh. Stejná cena každého kandidáta, snadná reprodukce, část rozpočtu vyhrazena stabilizaci. Pomalý růst nemusí dosáhnout prahu včas. |
| Adaptivní přechody | Včasný přechod při stabilní kvalitě může přidat kompresní intervaly. Vyžaduje deterministický automat a explicitní konec. |
| Plynulá penalizace | Menší diskontinuita růstu, ale může znovu předčasně omezit větve. Samostatná ablace. |
| Populace grafů | Více průzkumu, více paměti a výpočtu. Mimo R1. |

Stávající generátor při přidávání vstupu může upřednostnit
dosud nepřipojený příznak. Zachováváme tento postup kvůli
izolaci efektu penalizace v porovnání s růstem baseline.
Nevyhrazujeme pokus pro konkrétní příznak. Přijetí vždy
rozhoduje podle dotrénované validace. V redukované sérii se
vypíná pouze podmínka pokrytí, heuristika generátoru zůstává stejná.

## Automat fází

```mermaid
flowchart TD
    G["Růst"] --> Q{"Kvalita a plné vstupy?"}
    Q -->|Ano| S["160 epoch stabilizace"]
    Q -->|Ne| E["Další růst nejdéle do epochy 840"]
    E --> F["Pevný trénink bez komprese"]
    S --> A{"Přípustný konečný stav?"}
    A -->|Ano| C["Komprese s pevnou kotvou"]
    A -->|Ne| F
    C -->|Kontrola i mutanti nepřípustní| B["Obnov přípustný snapshot a ukonči"]
    C -->|Rozpočet vyčerpán| B
```

V růstu jsou povolené pouze existující ADD_INPUT a ADD_NODE.
Při plné masce musí kandidát zachovat všechny dosud připojené
vstupy. Kandidát se přijme, pokud jeho validační ztráta
(zvolená ablace případně přičte penalizaci) zlepší stejně
dotrénovanou kontrolu o více než $10^{-5}$. Následující
fáze mají vlastní kritéria.

Pevný plán má 15 růstových intervalů do epochy 600. Na
konci růstu se vyžaduje alespoň 27 správných z 30 a plná
maska. Pokud podmínka chybí, pokračuje růst do epochy 840
a pak pevný trénink do 1000 bez komprese i při pozdním
dosažení prahu. Stabilizace při úspěchu růstu má čtyři
neměnné intervaly (160 epoch). Kotva je checkpoint s
nejnižší validační ztrátou mezi přípustnými stabilizačními
checkpointy, s deterministickou předností dřívější epochy.
Komprese začíná pouze při přípustném konci stabilizace.
Jinak následuje pevný trénink bez komprese.

Adaptivní plán vstoupí do stabilizace po dvou po sobě
jdoucích přípustných checkpointových měřeních do epochy 800
(včetně). Nejpozdější přípustný start ponechá nejméně jeden
kompresní interval. Při nedosažení přechodu pokračuje růst do
840 a poté pevný trénink. Stabilizace trvá 160 epoch.
Varianta bez stabilizace použije kotvu na konci růstu
v epoše 600, zbylých 400 epoch přidělí kompresi.

Komprese povolí REWIRE, REMOVE_NODE, REMOVE_PARAMETER,
SHARE_NODE, SHARE_PARAMETER a CLEAN. Kandidát musí mít
nejméně 27 správných předpovědí a nesmí ztratit plnou masku
(v redukované sérii se maska nevyžaduje). Počet správných
výsledků musí být alespoň počet správných v kotvě minus jedna.
Ztráta nesmí překročit ztrátu kotvy o $\varepsilon_L$.
Vůči kontrolnímu grafu musí být $K$ přísně menší a žádná
ze složek $P,C,M$ větší. Z přípustných redukcí rozhoduje
nižší $K$, poté ztráta a pořadí návrhu. Kontrola musí rovněž
vyhovět kvalitativním limitům kotvy. Pokud nevyhovuje žádná
kopie, obnoví se poslední přípustný kompletní snapshot (nebo
kotva) a běh skončí. Spotřebované kroky se neztrácejí.
Při numerické chybě přijaté linie se obnoví předchozí
platný checkpoint a běh se označí jako numericky neúspěšný.

Pareto výběr zahrne přípustné checkpointy komprese a kotvu,
dominance rozhoduje podle $P,C,M$, validační ztráty a přesnosti.
Vedle konečného grafu se archivuje minimum parametrů při
prahu 90 % a jeho provenance. Přípustné checkpointy před
kompresí se vykážou samostatně.

## Metodika

Iris dělení 90/30/30, split seed 51, další splity 52–53.
Seedy 42–46, dávka 16 s poslední 10, FP32 Adam 0,001.
Maximálně 1000 epoch přijaté linie, 180 000 vzorků
a 12 000 aktualizací všech větví, 32 parametrů, 64 uzlů,
hloubka 16. Jeden interval má 40 epoch. Při mutaci
30 epoch běžného tréninku a 10 epoch pro stejně
dotrénovanou kontrolu a až čtyři platné mutanty,
nejvýše 24 návrhů. Při stabilizaci a pevném tréninku
je všech 40 epoch bez mutace. Účet kontroluje
předem horní mez dalších kroků. Při standardním pevném
plánu je cena nejvýše 1840 ekvivalentních epoch všech
větví, v adaptivním plánu nejvýše 2000.

| Série | Odlišnost |
|---|---|
| baseline, growth | Nové referenční běhy původního algoritmu |
| growth-free | Celých 1000 epoch pouze růst bez penalizace |
| no-stabilize | 600 růst, 400 komprese nebo fallback |
| fixed | 600 růst, 160 stabilizace, 240 komprese |
| adaptive | Kvalitativní přechody, nejméně 160 epoch stabilizace |
| gradual | Jako fixed, v růstu do 400 epoch bez penalizace, pak lineární náběh z 0 do 1 v pěti intervalech |
| tolerance-0, tolerance-005 | Jako fixed, tolerance ztráty 0 a 0,05 |
| reduced | Jako fixed bez požadavku plné masky |
| cap-4/8/12/16/24 | Nejúspěšnější plná varianta vybraná jen z validace. Pokud žádná robustně neuspěje, zkoumá se varianta s nejvyšším počtem přípustných seedů a následně průměrnou přesností, bez označení robustního minima. |

Volitelný gradient clipping se v této etapě neprovádí.
Při výběru konfigurace rozhodují robustní kritérium, počet
přípustných seedů, průměr přesnosti, menší medián parametrů
a stabilní jméno. Výběr se zaznamená před splity 52–53
a testem. Na dalších splitech se přeměří vybraný postup a
reference bez ladění. Nově se trénují uzamčené konkrétní
grafy vybrané validací a známý dvouparametrový baseline.
Pro srovnání stejného počtu aktualizací se využijí checkpointy
při odpovídajícím kumulativním úsilí, případně nové pevné
reference s přesným počtem aktualizací na hranici epochy.

Měření zachovává HAL a původní benchmark (128 vstupů,
24 průchodů, zahřátí a sedm sérií). U kandidáta se eviduje
fáze, typ mutace, důvod, validační metriky, $P,C,M$,
počet spotřebovaných aktualizací a vzorků, maxima a norma
gradientů. Na každém checkpointu se evidují citlivosti
logitových kontrastů podle příznaků. Čas a paměť se měří
na skutečném stroji včetně režie snapshotů a návrhů.
Testovací část se otevře až po uzamčení všech výběrů.

## Přejímka a výsledky

Původní testy zůstanou v platnosti. Nové ověření pokryje
automat fází, povolené operace, neproměnnou stabilizaci,
kotvu a jednotlivé podmínky komprese, rollback, globální
rozpočet, numerickou chybu a reprodukovatelnost průběhu.
Není třeba provádět export nového SPN do statického C.

Výsledky R1 budou v `.cache/linux_x86_64/r1/results-r1/`
včetně exportů runs, summary, training-trace, structure-trace,
phase-trace, mutation-candidates, search-cost, compression-results,
minimum-configurations, numerical-stability, inference-latency,
ablation-results, selection, selected-test, additional-splits
a grafů. Po měření vznikne `008-SPN-R1-vysledky.zip` v kořeni
projektu. Baseline zůstane ve vlastním adresáři a archivu.


### Ověření implementace

Na Linuxu x86-64 prošlo deset skupin testů, včetně původních
kontrol FP64 gradientů, nového automatu fází, všech kompresních
podmínek, rozpočtu a vstříknutí NaN do soukromé kopie kandidáta.
Výpočetní zdrojové moduly a původní hledání jsou bajtově shodné
s baseline. Nové měření reprodukovalo číselné průběhy všech
deseti referenčních běhů plné a růstové baseline. SHA-256
původního souboru runs.csv i archivu baseline zůstaly shodné.

Skript ověřil 1 793 checkpointů R1, 1 632 skupin kandidátů
a každou z 318 přijatých kompresních změn vůči stejně
dotrénované kontrole a pevné kotvě. Ověřil také shodu
topologie po celou stabilizaci a přesný součet práce.
Přehrání jednoho úplného běhu a jednoho běhu s rollbackem
reprodukovalo číselné výsledky, rozhodnutí i soubory grafů
bajtově. Testovací data se vyhodnotila po uzamčení výběru
konfigurace a konkrétního grafu.

### Strukturní hledání na splitu 51

Celkem proběhlo 275 trénovacích běhů včetně referencí,
dodatečných rozdělení, shodných rozpočtů a uzamčených grafů.
Z 75 hledání R1 skončilo 60 po plánovaném rozpočtu a 15
obnovením posledního přípustného checkpointu při absenci
přípustné kompresní kopie. Všechna dokončila vyhodnocení.
Nebyla zjištěna numerická chyba kandidáta. Generátor evidoval
5 857 neplatných návrhů, 5 675 dokončených nevítězných kopií
a 1 617 vybraných pokračování včetně kontrol.

Tabulka uvádí průměry pěti seedů a počty seedů s dosaženou
validační přesností 90 % a strukturálně plnými vstupy.
Sloupec citlivosti počítá grafy s nenulovým maximem absolutní
derivace každého ze čtyř příznaků na validačních datech.

| Varianta | Validace | Parametry | FMA | Na prahu / 5 | Plná maska / 5 | Citlivost / 5 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline plná | 78,67 % | 3,4 | 6,6 | 1 | 4 | 4 |
| Baseline pouze růst | 89,33 % | 12,0 | 15,0 | 3 | 5 | 5 |
| Růst bez penalizace | 92,00 % | 23,8 | 32,4 | 4 | 5 | 5 |
| Pevný fázový plán | 90,67 % | 15,0 | 22,0 | 4 | 5 | 5 |
| Bez stabilizace | **92,67 %** | 12,6 | 20,4 | 4 | 5 | 5 |
| Adaptivní přechody | 92,00 % | 9,4 | 15,2 | 4 | 5 | 3 |
| Pozvolná penalizace | 92,00 % | 10,8 | 17,4 | 4 | 5 | 5 |
| Tolerance ztráty 0 | 91,33 % | 16,0 | 23,0 | 4 | 5 | 5 |
| Tolerance ztráty 0,05 | 90,67 % | 13,0 | 20,4 | 4 | 5 | 5 |

Redukovaná varianta se stejnou prioritou generátoru měla
91,33 % validace, průměrně 14,8 parametru a čtyři grafy s
plnou strukturální maskou. Posuzuje se samostatně.

Růst bez penalizace při shodných lokálních operacích splnil
robustní práh, oproti 89,33 % v růstové baseline. Zároveň
zvýšil průměrnou velikost grafu. Komprese tento nárůst
částečně odstranila.

![Průběh validační přesnosti a ztráty podle epoch, aktualizací a času](graf-spn-r1-uceni.svg)

![Vývoj parametrů, uzlů a logické paměti](graf-spn-r1-struktura.svg)

Křivky jsou mediány z pěti seedů a končí v okamžiku,
kdy už pro daný checkpoint chybí některý seed v důsledku
bezpečného předčasného ukončení. Časy zahrnují všechny větve.

### Přínos stabilizace a komprese

| Série | Seedy s kotvou | Průměr kotev P | Průměr konečných P | FMA před → po | Paměť B před → po |
|---|---:|---:|---:|---:|---:|
| Pevný plán | 4 | 16,75 | 13,00 | 22 → 19,25 | 315 → 282,25 |
| Bez stabilizace | 4 | 16,75 | 10,00 | 22 → 17,25 | 315 → 257,25 |
| Adaptivní | 4 | 11,75 | 7,00 | 15 → 12,50 | 253 → 218,50 |

![Komprese vzhledem k původní kotvě](graf-spn-r1-komprese.svg)

U pevných a nestabilizovaných sérií nedosáhl seed 45
růstového prahu včas a dostal náhradní pevný trénink.
Při stejném posledním společném checkpointovém počtu
aktualizací na každém seedu (průměrně 10 464) vyšel pevný
plán na 90,67 % a plán bez stabilizace na 93,33 % validace.
Růstová fáze je shodná. Varianta bez stabilizace realizuje
více příležitostí ke kompresi. Samostatný přínos
160epochové stabilizace se v tomto srovnání neprokázal.
Pevný plán měl na oddělené testovací množině 96,00 %
a plán bez stabilizace 94,00 %. Výběr se opíral výlučně
o validaci.

### Omezené rozpočty a konkrétní grafy

Pro další rozpočty byla podle pravidla předem zvoleného ve
specifikaci vybrána varianta bez stabilizace. Dosáhla
nejvyšší průměrné validace mezi robustními plnými sériemi.

| Maximální P | Průměrná validace | Medián P | Maximum P | Seedy na prahu s plnou maskou | Robustní 90 % |
|---|---:|---:|---:|---:|---|
| 4 | 73,33 % | 4 | 4 | 0/5 | Ne |
| 8 | 87,33 % | 8 | 8 | 2/5 | Ne |
| 12 | 92,00 % | 9 | 12 | 4/5 | Ano |
| 16 | 92,67 % | 12 | 16 | 4/5 | Ano |
| 24 | 92,67 % | 10 | 23 | 4/5 | Ano |

Limit 12 je nejmenší testovaný robustní limit pro prahy
85 a 90 %. Průměrný konečný počet parametrů je 8,8 a všech
pět grafů má nenulovou empirickou citlivost na všechny
příznaky. Žádný z omezených rozpočtů nesplnil robustní
práh 93 %. Tvrdý limit pod 11 tedy zatím ověřen nebyl.

Nejmenší konkrétní graf podle zvoleného strukturálního
kritéria vznikl při limitu 8 a seedu 42. Má dva parametry
a šest FMA uzlů. Jeho struktura je zde:

```mermaid
flowchart LR
    v0["Vstup x1"]
    v1["Vstup x2"]
    v2["Vstup x3"]
    v3["Vstup x4"]
    v1073741836["Parametr p12 = 2.406"]
    v1073741838["Parametr p14 = -2.515"]
    v2147483654["FMA 6"]
    v2147483656["FMA 8"]
    v2147483658["FMA 10"]
    v2147483659["FMA 11"]
    v2147483661["FMA 13"]
    v2147483663["FMA 15"]
    v3221225472["Konstanta 0"]
    v1073741838 -->|a| v2147483654
    v3 -->|b| v2147483654
    v3221225472 -->|c| v2147483654
    v3221225472 -->|a| v2147483656
    v0 -->|b| v2147483656
    v2147483654 -->|c| v2147483656
    v3221225472 -->|a| v2147483658
    v1 -->|b| v2147483658
    v2147483656 -->|c| v2147483658
    v2 -->|a| v2147483659
    v2147483658 -->|b| v2147483659
    v3221225472 -->|c| v2147483659
    v1073741836 -->|a| v2147483661
    v2147483659 -->|b| v2147483661
    v1073741836 -->|c| v2147483661
    v1073741838 -->|a| v2147483663
    v3 -->|b| v2147483663
    v2147483658 -->|c| v2147483663
    v2147483663 --> o0["Logit 1"]
    v2147483661 --> o1["Logit 2"]
    v3221225472 --> o2["Logit 3"]
```


Při označení p12 jako $p$ a p14 jako $q$ lze z grafu odvodit
v přesné aritmetice

$$
u=q x_4,\qquad
(l_1,l_2,l_3)=(2u,p(x_3u+1),0).
$$

Cesty ze vstupů $x_1$ a $x_2$ vedou přes násobení nulou.
Graf proto může splňovat strukturální masku, a přitom
skutečně využívá pouze $x_3$ a $x_4$. Naměřená maxima
citlivostí jsou 0, 0, 8,73 a 10,21. Při uzamčení a novém
trénování všech pěti seedů má tento graf 90,00 % validace
a 93,33 % testovací přesnosti. Je to parametricky malý
redukovaný klasifikátor, jehož výsledek nelze přičíst k
empiricky plnému využití vstupů.

Nejmenší pozorovaný checkpoint s validační přesností
alespoň 90 % a nenulovou citlivostí všech čtyř vstupů měl
pět parametrů a 12 FMA uzlů (limit 12, seed 42).
Dosáhl 96,67 % validace a 93,33 % testovací přesnosti.
Jeho struktura je uvedena níže. Toto je dodatečná
popisná analýza předem změřených průběhů a testů jednotlivých
konečných grafů. Robustní opětovné trénování této konkrétní
pětiparametrové struktury nebylo samostatně provedeno.

```mermaid
flowchart LR
    v0["Vstup x1"]
    v1["Vstup x2"]
    v2["Vstup x3"]
    v3["Vstup x4"]
    v1073741829["Parametr p5 = -1.907"]
    v1073741836["Parametr p12 = 0.6942"]
    v1073741840["Parametr p16 = 1.451"]
    v1073741843["Parametr p19 = -0.7065"]
    v1073741845["Parametr p21 = -0.5334"]
    v2147483652["FMA 4"]
    v2147483654["FMA 6"]
    v2147483656["FMA 8"]
    v2147483658["FMA 10"]
    v2147483659["FMA 11"]
    v2147483661["FMA 13"]
    v2147483665["FMA 17"]
    v2147483666["FMA 18"]
    v2147483668["FMA 20"]
    v2147483670["FMA 22"]
    v2147483671["FMA 23"]
    v2147483673["FMA 25"]
    v3221225472["Konstanta 0"]
    v1073741829 -->|a| v2147483652
    v2 -->|b| v2147483652
    v1073741829 -->|c| v2147483652
    v1073741829 -->|a| v2147483654
    v3 -->|b| v2147483654
    v2147483652 -->|c| v2147483654
    v1073741836 -->|a| v2147483656
    v0 -->|b| v2147483656
    v2147483654 -->|c| v2147483656
    v1073741836 -->|a| v2147483658
    v1 -->|b| v2147483658
    v2147483656 -->|c| v2147483658
    v2 -->|a| v2147483659
    v2147483658 -->|b| v2147483659
    v3221225472 -->|c| v2147483659
    v1073741836 -->|a| v2147483661
    v2147483659 -->|b| v2147483661
    v1073741840 -->|c| v2147483661
    v1073741840 -->|a| v2147483665
    v2147483654 -->|b| v2147483665
    v2147483654 -->|c| v2147483665
    v2147483659 -->|a| v2147483666
    v2147483659 -->|b| v2147483666
    v3221225472 -->|c| v2147483666
    v1073741843 -->|a| v2147483668
    v2147483666 -->|b| v2147483668
    v2147483661 -->|c| v2147483668
    v1073741845 -->|a| v2147483670
    v2147483665 -->|b| v2147483670
    v2147483668 -->|c| v2147483670
    v2147483668 -->|a| v2147483671
    v2147483658 -->|b| v2147483671
    v2147483668 -->|c| v2147483671
    v3221225472 -->|a| v2147483673
    v2147483671 -->|b| v2147483673
    v2147483670 -->|c| v2147483673
    v2147483665 --> o0["Logit 1"]
    v2147483673 --> o1["Logit 2"]
    v3221225472 --> o2["Logit 3"]
```


### Celková cena a stabilita

Měřeno na Intel Core i7-3537U, GCC 16.2.1 s
`-O2 -march=native`. Ve strojovém kódu jsou volání
`fmaf` z libm a žádná nativní FMA instrukce. Nové
referenční časy proto patří výhradně k tomuto stroji.
Latence udává průměr mediánů pěti seedů.

| Model nebo hledání | Průměrné P | Aktualizace | Čas hledání / tréninku (ms) | Logická paměť inference (B) | Latence třídy (µs) | Test |
|---|---:|---:|---:|---:|---:|---:|
| FFN 19 | 19 | 6 000 | 45,1 | 96 | 0,046 | 96,67 % |
| FFN 16 | 16 | 6 000 | 54,5 | 180 | 0,063 | 96,00 % |
| FMA 11, interpret | 11 | 6 000 | 67,4 | 208 | 0,099 | 96,67 % |
| Pevný plán R1 | 15,0 | 10 752 | 105,2 | 306,8 | 0,221 | 96,00 % |
| R1 bez stabilizace | 12,6 | 11 232 | 106,5 | 286,8 | 0,165 | 94,00 % |
| R1 adaptivní | 9,4 | 9 312 | 65,3 | 245,6 | 0,143 | 92,00 % |
| R1 limit 12 | 8,8 | 9 264 | 61,4 | 233,0 | 0,120 | 93,33 % |
| Uzamčený R1 2 | 2 | 6 000 | 31,1 | 158 | 0,080 | 93,33 % |

Čas tabulky obsahuje uplynulý čas tréninku a hledání.
Čisté výpočty a přesné časy při shodném počtu aktualizací
jsou samostatně v CSV. Přímý C benchmark FMA 11 měl
0,037 µs na klasifikační třídu. Předalokovaný
SPN Network zabírá 1 976 B a Optimizer 2 488 B
bez ohledu na počet živých parametrů. Rezerva
kandidátských kopií a špička RSS jsou oddělené metriky.
Výkonnost při srovnatelné kvalitě zatím nepřinesla
jednoznačnou výhodu vůči pevným referencím.

V růstové baseline bylo největší pozorované absolutní
aktivované číslo 18 125 970 a norma gradientu 1 132 875.
V R1 byly nejvyšší hodnoty napříč sériemi 823 672 a 53 768.
V pevném plánu R1 bylo maximum 27 814 a norma 405,46.
Nejde o záruku numerické stability. Clipping nebyl použit.

### Uzamčená konfigurace na dalších splitech

Na splitu 51 se podle validace vybral plán bez stabilizace.
Stejný algoritmus se zopakoval bez ladění na splitech 52 a 53.

| Split | Validace | Seedy na prahu | Plná maska | Nenulová citlivost všech čtyř | Test |
|---|---:|---:|---:|---:|---:|
| 51 | 92,67 % | 4/5 | 5/5 | 5/5 | 94,00 % |
| 52 | 93,33 % | 5/5 | 5/5 | 2/5 | 93,33 % |
| 53 | 98,00 % | 5/5 | 5/5 | 3/5 | 100,00 % |

Primární strukturální kritérium je splněno na všech třech
děleních. Z hlediska empirického využití příznaků přetrvává
problém nulových cest. Splity vycházejí ze stejného Iris.

## Závěr

*Stav závěru je návrh k odsouhlasení.*

R1 podporuje hypotézu oddělení růstu a komprese. Algoritmus
z bias-only grafu poprvé splnil primární robustní kritérium
90 % a plnou strukturální masku na všech pěti seedech.
Samostatná 160epochová stabilizace nebyla podmínkou úspěchu.
Nejmenší robustní testovaný limit 12 umožnil v průměru
8,8 parametru. Tvrdý rozpočet pod 11 zůstává neověřený.

Kritérium strukturální masky umožňuje, aby komprese
zachovala cesty, jež jsou identicky nulové. Rozšíření
kritéria příští revize o pozorovanou citlivost, případně
algebraickou závislost logitů, může tento nedostatek
izolovaně prověřit. Je třeba měřit přitom efektivitu
a zachovat oddělené výsledky se skutečnou redukcí příznaků.
Rozšíření směrem k rekurenci nebo adaptivnímu routování
má smysl po vyjasnění tohoto kritéria.

## Slovník pojmů

| Termín | Význam |
|---|---|
| FMA | Uzel s fúzovaným součinem a součtem tří operandů. |
| DAG | Orientovaný graf bez cyklů používaný interpretem. |
| Kotva | Přípustný stabilizovaný snapshot určující meze poklesu kvality. |
| Pareto hranice | Přípustné grafy, které jiný graf nepřekonává ve všech sledovaných kritériích. |
| Rollback | Obnovení úplného grafu, parametrů, Adam a datového pořadí. |
| Strukturální maska | Množina vstupů, které mají cestu do logitového kontrastu. |
| Aktualizace | Jeden dávkový krok Adam včetně účtování práce kandidátů. |
| Checkpoint | Uložený stav na hranici 40epochového intervalu. |
