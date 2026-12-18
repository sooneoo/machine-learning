# 009-RSPN – Rekurentní strukturální plasticita

Stav: implementace a měření dokončeny; závěr schválen vlastníkem projektu.
Referencí je 008-SPN R2-AS.

## Cíl a teorie

Cílem je ověřit, zda evoluce vytvoří funkční rekurentní smyčku z bias-only
grafu a zda opakované využití uzlů přináší úsporu parametrů při srovnatelné
klasifikační kvalitě a výpočetním rozpočtu. H1 se týká samotného vzniku
aktivních cyklů, H2 parametrické a strukturální efektivity, H3 skutečných
nákladů. Referenční architektury pocházejí z 008-SPN R2-AS.

Každý FMA uzel počítá

$$
h_i^{(t)}=a_i^{(t)}b_i^{(t)}+c_i^{(t)},\qquad
h_i^{(0)}=0,\qquad t=1,\ldots,T.
$$

Každý operand může číst vstup, parametr, konstantu nebo uzel v aktuálním
kroku. Zpožděný operand smí číst pouze uzel z předchozího kroku.
Okamžitý graf musí být DAG. Vstupy i parametry jsou společné pro všechny
kroky, stav je nulový před každým vzorkem. Ztráta je výhradně z posledního
kroku. Pro pravděpodobnost $s_k$ a one-hot cílový vektor $y$ platí

$$
s_k=\frac{\exp(\ell_k^{(T)})}{\sum_j\exp(\ell_j^{(T)})},
\qquad L=-\sum_k y_k\log s_k,\qquad
\frac{\partial L}{\partial \ell_k^{(T)}}=s_k-y_k.
$$

Při zpětném průchodu seedujeme adjointy výstupů pouze v čase $T$,
v obráceném topologickém pořadí a sestupně přes čas. Pro
$g_i^{(t)}=\frac{\partial L}{\partial h_i^{(t)}}$ jsou příspěvky

$$
\bar a_i^{(t)}\mathrel{+}=g_i^{(t)}b_i^{(t)},\qquad
\bar b_i^{(t)}\mathrel{+}=g_i^{(t)}a_i^{(t)},\qquad
\bar c_i^{(t)}\mathrel{+}=g_i^{(t)}.
$$

Příspěvky se podle příznaku delay akumulují do předchozího kroku nebo do
aktuálního kroku. Adjointy vstupů a parametrů se sčítají přes všechny
jejich časové výskyty. Adam použije gradient průměrovaný skutečnou
velikostí dávky, jednou za dávku. Konečný počet kroků odpovídá rozvinutému
DAG se sdílenými parametry.

Pro kontrolní syntetický self-loop $h_t=ph_{t-1}+x$ platí
$h_T=x\sum_{k=0}^{T-1}p^k$. Pro $p=1$ je
$\frac{\partial h_T}{\partial p}=xT(T-1)/2$.
Příklad není počáteční graf evoluce.

```mermaid
flowchart LR
 x["Vstup x"] --> Y["FMA"]
 Y -. "delay 1" .-> Y
 p["Parametr p"] --> Y
 Y --> L["Logit"]
```

```mermaid
flowchart LR
 H0["h0 = 0"] --> H1["FMA t=1"]
 H1 --> H2["FMA t=2"]
 H2 --> H3["FMA t=3"]
 H3 --> H4["FMA t=4"]
 P["Sdílený parametr"] --> H1
 P --> H2
 P --> H3
 P --> H4
 X["Stejný vstup"] --> H1
 X --> H2
 X --> H3
 X --> H4
 H4 --> O["CE"]
```

## Provedení

Stabilní ID zůstávají 32bitové. Zpoždění reference využije bit 29,
vyhrazený v novém experimentu; validátor kontroluje rozsah ID.
Hustý plán používá samostatné příznaky zpoždění. DAG využije původní
rychlou cestu. Stateful inference používá dva buffery, backward tape
uchovává všechny kroky. Snapshot SPN3 zapisuje T a delay reference.
Staré SPN1/SPN2 jsou čitelné.

```mermaid
flowchart LR
 Dataset --> Runner --> Structure --> Network
 Network --> Plan --> Interpreter
 Interpreter --> Tape --> BPTT --> Adam --> Network
 Runner --> Diagnostics --> Interpreter
 Runner --> HAL
```

## Metodika

Iris 90/30/30, split 51–53, seed 42–46, FP32, batch 16, Adam 0,001.
Standardizace využívá pouze statistiky train. Růst R2-AS do 600 epoch,
následná komprese nebo fallback do 840 a pevný trénink do 1000.
Každý checkpoint má 30 běžných a 10 lokálních epoch, nejvýše čtyři
platné mutace, 24 pokusů a stejně dotrénovanou kontrolu.
Limit všech větví je 180000 vzorků a 12000 aktualizací.

Limity 32 parametrů, 64 uzlů, 16 okamžitá hloubka, 4 delay hrany.
$T=1,2,4,8$. Mutace delay má pravděpodobnost 1/3 a nulovou novou váhu,
vkládá člen $y'^{(t)}=\alpha v^{(t-1)}+y^{(t)}$ do zvoleného logitu.
Zdrojem může být existující uzel nebo nový uzel s vlastní smyčkou.
R2 růstové operace zůstávají dostupné. Komprese může odstranit nebo
změnit delay na okamžitý odkaz, pokud projde validátorem a kvalitou.
Nové parametry dostávají nové momenty, přeživší stabilní ID zachovávají
svůj stav. Kopie kandidátů mají vlastní graf, data, Adam a RNG data.

Po přípustné kotvě se komprimuje pouze při validaci ≥90 %, poklesu
nejvýše jednoho vzorku, CE nejvýše kotva +0,02 a plné funkční masce.
Náklad $K=0.02P/11+0.01C_{exec}/8+0.005M/208$ klesá a každá z jeho
složek smí pouze klesnout nebo zůstat stejná. Při nepřípustné kontrole
a absenci přípustného kandidáta nastane rollback.

Pro kontrasty $d_k=\ell_k-\ell_3$ se měří maximum absolutní citlivosti
$S_i(D)=\max_{x\in D,k}|\frac{\partial d_k}{\partial x_i}|$.
Práh je $\max(10^{-6},10^{-4}\max_i S_i)$ na train i val. Strukturální
maska vychází z dosažitelných časových závislostí ve finálním kroku.
Citlivost, RMS i perturbace se exportují. Pro SCC s cyklem měříme
$R(D)=\max_{x,k}|d_k(x)-d_k^{\rm bez\ cyklu}(x)|$. Aktivní rekurence
vyžaduje $R(D)>\max(10^{-6},10^{-4}\max_{x,k}|d_k(x)|)$ na obou
množinách. Vypínáme cyklické delay hrany, všechny delay hrany a T=1.

Časové přepisy chrání zdroje delay před eliminací a testují konečné
logity, gradienty, Adam a průběžné logity a minulé stavy zachovaných
zdrojů kombinovanou R2 tolerancí $10^{-6}+10^{-5}\max(|a|,|b|)$.
Výběr je pouze podle validace. Po uzamčení se vyhodnotí test.
Robustnost vyžaduje průměr nejméně 90 %, 4/5 na prahu a 5/5 plných
masek. Hledání je celé interpretované. Na i7-3537U s GCC 16.2.1
a -O2 -march=native se měří reference stejným HAL a metodikou R2
(7 sérií, 24 průchodů po 128 vzorcích a zahřátí). CPU nemá HW FMA.

## Rozhraní a vlastnictví

| Soubor | Odpovědnost |
|---|---|
| `spn_network.c` | Stabilní ID, hustý plán, časové masky, paměť. |
| `fma_network.c` | Okamžitá a časová interpretace, plán a dva buffery inference. |
| `fma_optimizer.c` | Časový BPTT, sdílený gradient parametrů a vstupů. |
| `spn_optimizer.c` | Adam, kompakce, rozpočet dávky a snapshot SPN3. |
| `spn_structure.c` | Lokální mutace na soukromých kopiích. |
| `spn_r1.c`, `spn_r2.c` | R2-AS výběr, kontrolní kandidáti, rollback a benchmark. |
| `spn_simplify.c`, `spn_sensitivity.c` | Časově korektní úklid a diagnostika. |
| `tests/main.c` | Analytická rekurence, rozvinutý DAG, FP64 a regresní testy R2. |

Volající vlastní síť, dataset a předem ohraničené pracovní buffery.
Připravený graf se při vyhodnocování nemění. Snapshoty serializují
stabilní identitu, parametry, inicializátory, Adam a T. Neplatné okamžité
cykly, typy odkazů, rozpočty a nefinite trénovací stavy se odmítají.
CSV a grafy ukládá runner pod `.cache/linux_x86_64/results/`.

## Naměřené výsledky

Průměry pěti seedů na splitu 51. Čas zahrnuje hledání včetně diagnostiky. P je počet parametrů, N fyzických FMA uzlů, C počet skutečných FMA na vzorek, M logické bajty inference.

| Varianta | Val % | Test % | P | N | C | M B | Čas ms | Latence ns | Aktivní cykly | Robustní |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ff-2-0 | 90,00 | 96,67 | 19,0 | — | — | 96,0 | 62,43 | 84,9 | — | — |
| learned-single-3-15 | 94,00 | 96,67 | 11,0 | 8,0 | 8,0 | 208,0 | 140,00 | 159,6 | — | — |
| R2-clean | 93,33 | 93,33 | 11,8 | 17,6 | 17,6 | 266,4 | 158,84 | 206,0 | — | ano |
| DAG | 93,33 | 93,33 | 11,8 | 17,6 | 17,6 | 266,4 | 228,15 | 157,0 | — | ano |
| T1 | 88,00 | 94,67 | 16,6 | 23,0 | 23,0 | 321,4 | 225,32 | 295,6 | 0/5 | ne |
| T2 | 91,33 | 94,67 | 12,4 | 16,0 | 32,0 | 385,6 | 470,78 | 1021,3 | 5/5 | ano |
| T4 | 88,67 | 93,33 | 16,4 | 20,2 | 80,8 | 460,4 | 607,86 | 1382,4 | 4/5 | ne |
| T8 | 91,33 | 95,33 | 14,6 | 18,8 | 150,4 | 433,6 | 1348,88 | 4425,0 | 4/5 | ano |
| DAG-8 | 88,00 | 92,67 | 6,0 | 8,8 | 8,8 | 193,6 | 124,73 | 192,1 | — | ne |
| T4-8 | 88,00 | 94,67 | 8,0 | 7,6 | 30,4 | 250,4 | 287,29 | 671,5 | 5/5 | ne |
| DAG-10 | 91,33 | 93,33 | 7,0 | 9,2 | 9,2 | 201,2 | 144,74 | 91,9 | — | ano |
| T4-10 | 88,67 | 93,33 | 9,4 | 10,2 | 40,8 | 292,4 | 468,53 | 914,9 | 5/5 | ne |
| DAG-12 | 92,00 | 90,67 | 8,8 | 13,0 | 13,0 | 228,2 | 155,40 | 161,3 | — | ano |
| T4-12 | 89,33 | 93,33 | 9,0 | 11,8 | 42,4 | 301,2 | 657,29 | 1078,0 | 4/5 | ne |
| DAG-16 | 92,00 | 94,00 | 9,8 | 14,8 | 14,8 | 244,4 | 208,44 | 286,4 | — | ano |
| T4-16 | 90,00 | 94,00 | 14,0 | 17,2 | 68,8 | 408,8 | 754,11 | 1446,1 | 5/5 | ano |
| DAG-24 | 93,33 | 93,33 | 11,8 | 17,6 | 17,6 | 266,4 | 290,63 | 218,9 | — | ano |
| T4-24 | 88,67 | 93,33 | 16,4 | 20,2 | 80,8 | 460,4 | 575,44 | 1371,3 | 4/5 | ne |
| T4-work | 87,33 | 94,00 | 13,8 | 16,0 | 64,0 | 391,2 | 182,65 | 1317,7 | 5/5 | ne |

### Další splity

| Varianta | Split | Val % | Test % | Aktivní cykly | Robustní |
|---|---:|---:|---:|---:|---|
| DAG | 52 | 93,33 | 92,67 | 0/5 | ano |
| T4 | 52 | 96,67 | 92,67 | 4/5 | ano |
| DAG-16 | 52 | 96,00 | 94,00 | 0/5 | ano |
| T4-16 | 52 | 94,67 | 93,33 | 5/5 | ano |
| DAG | 53 | 99,33 | 98,00 | 0/5 | ano |
| T4 | 53 | 97,33 | 96,00 | 4/5 | ano |
| DAG-16 | 53 | 96,67 | 96,67 | 0/5 | ano |
| T4-16 | 53 | 97,33 | 97,33 | 4/5 | ano |

### Opakované učení vybraných topologií

| Graf | Běhy | Val % | Test % | Val CE | Test CE |
|---|---:|---:|---:|---:|---:|
| known-baseline | 5/5 | 93,33 | 93,33 | 0,14685 | 0,12840 |
| known-r1-five | 5/5 | 96,67 | 93,33 | 0,04825 | 0,28588 |
| locked-cycle | 5/5 | 90,00 | 96,67 | 0,18957 | 0,09083 |
| locked-muted | 5/5 | 90,00 | 96,67 | 0,25212 | 0,10361 |
| locked-unrolled | 5/5 | 90,00 | 96,67 | 0,18957 | 0,09083 |
| selected-r2 | 5/5 | 90,00 | 96,67 | 0,18559 | 0,13254 |

Nejmenší přípustný aktivní graf mezi finálními grafy na splitu 51 byl T4-12, seed 45, 4 parametry a 9 uzlů, 36 FMA na vzorek. Je znovu trénovatelný. Pár s vypnutými cyklickými hranami má stejnou klasifikační přesnost a vyšší CE. Rozvinutý DAG používá stejné stabilní parametry. Pokud překročí kapacitu plánu, jeho stav je explicitně evidován.

```mermaid
flowchart LR
    n2147483652["FMA 4"]
    n1073741829["p 5"]
    n1073741829 -->|a| n2147483652
    n2["x 2"]
    n2 -->|b| n2147483652
    n3221225472["c 0"]
    n3221225472 -->|c| n2147483652
    n2147483654["FMA 6"]
    n1073741829["p 5"]
    n1073741829 -->|a| n2147483654
    n3["x 3"]
    n3 -->|b| n2147483654
    n2147483652["FMA 4"]
    n2147483652 -->|c| n2147483654
    n2147483656["FMA 8"]
    n1073741846["p 22"]
    n1073741846 -->|a| n2147483656
    n0["x 0"]
    n0 -->|b| n2147483656
    n2147483654["FMA 6"]
    n2147483654 -->|c| n2147483656
    n2147483658["FMA 10"]
    n1073741848["p 24"]
    n1073741848 -->|a| n2147483658
    n2147483658["FMA 10"]
    n2147483658 -.->|delay| n2147483658
    n2147483656["FMA 8"]
    n2147483656 -->|c| n2147483658
    n2147483659["FMA 11"]
    n2147483656["FMA 8"]
    n2147483656 -->|a| n2147483659
    n2147483658["FMA 10"]
    n2147483658 -->|b| n2147483659
    n2147483656["FMA 8"]
    n2147483656 -->|c| n2147483659
    n2147483667["FMA 19"]
    n1073741842["p 18"]
    n1073741842 -->|a| n2147483667
    n2147483659["FMA 11"]
    n2147483659 -->|b| n2147483667
    n1073741848["p 24"]
    n1073741848 -->|c| n2147483667
    n2147483669["FMA 21"]
    n1073741846["p 22"]
    n1073741846 -->|a| n2147483669
    n2147483659["FMA 11"]
    n2147483659 -.->|delay| n2147483669
    n2147483658["FMA 10"]
    n2147483658 -->|c| n2147483669
    n2147483671["FMA 23"]
    n1073741846["p 22"]
    n1073741846 -->|a| n2147483671
    n2147483656["FMA 8"]
    n2147483656 -.->|delay| n2147483671
    n2147483669["FMA 21"]
    n2147483669 -->|c| n2147483671
    n2147483673["FMA 25"]
    n1073741848["p 24"]
    n1073741848 -->|a| n2147483673
    n1["x 1"]
    n1 -->|b| n2147483673
    n2147483671["FMA 23"]
    n2147483671 -->|c| n2147483673
    n2147483673 --> l0["Logit 1"]
    n2147483667 --> l1["Logit 2"]
    n3221225472 --> l2["Logit 3"]
```

### Práce a ověření

| Varianta | Forward FMA všech větví | Backward návštěvy | Čistý trénink ms |
|---|---:|---:|---:|
| DAG | 2525940 | 2525940 | 134,42 |
| T2 | 4039380 | 4039380 | 303,50 |
| T4 | 6675660 | 6675660 | 411,23 |
| T8 | 15268140 | 15268140 | 929,58 |
| T4-16 | 5826780 | 5826780 | 508,65 |
| T4-work | 2525438 | 2525438 | 116,85 |

Přísný rozpočet T4-work je kalibrován po seedech z R2. Kontrola se provádí před dávkou a nedokončené větve se vracejí. Párové checkpointy dle aktualizací, práce a času jsou v cost-matched.csv.

Sweep vyprodukoval 205 záznamů běhů včetně párových testovacích měření. Pro jednotlivé trajektorie a rozhodnutí slouží CSV a serializované checkpointy.

Prošly všechny původní testy R2 a tři nové testovací skupiny pokrývající self-loop, BPTT proti výslovnému rozvinutí a FP64, dědičnost a rozpočet dávky. Produkční testy 16/16, ASan/UBSan 16/16 s vypnutým LeakSanitizerem, který v tomto prostředí selhává pod ptrace. Replay reprodukoval uložené checkpointy.

![Průběh validační přesnosti](graf-rspn-validation_accuracy.svg)
![Průběh počtu parametrů](graf-rspn-parameters.svg)
![Průběh fyzických uzlů](graf-rspn-physical_nodes.svg)
![Průběh počtu FMA](graf-rspn-nodes.svg)
![Průběh zpožděných hran](graf-rspn-delayed_edges.svg)
![Pareto hranice](graf-rspn-pareto.svg)

## Závěr

Experiment prokázal praktickou funkčnost rekurentního FMA grafu. Evoluce vytvořila a zachovala empiricky aktivní cykly; výchozí T2 i T4 s limitem 16 splnily kritérium na splitu 51 s pěti aktivními cykly. Tím se do architektury přidala nová flexibilita: výpočetní uzly mohou číst stav z předchozího kroku a znovu jej využívat při konečném počtu iterací.

Experiment neprokázal převahu nad referenčním FFN. Rekurentní běhy měly vyšší cenu inference a hledání, zejména protože nové grafy se vyhodnocují v interpretu přes opakované kroky. Tato implementace dává přednost flexibilní interpretaci měnitelné topologie; naměřené výsledky proto neprokazují, že rekurentní architektura sama o sobě musí být pomalejší při jiné implementaci. Nejmenší robustní tvrdý limit T4 byl 16, zatímco DAG dosáhl robustnosti při limitu 10. Konkrétní rekurentní graf má 4 parametry, 9 uzlů a 36 FMA na vzorek. Dříve nalezené uzamčené DAG s 2 a 3 parametry zůstávají menší.

Zpomalení při přechodu k větší hloubce bylo v tomto měření pozorováno spolu s růstem počtu vykonaných operací, paměti stavů a nákladů BPTT. Vlastník projektu připisuje část negativního výsledku nedokonalému evolučnímu procesu. Jde o věrohodnou, ale tímto experimentem neověřenou interpretaci: předchozí SPN experiment skutečně našel dvouuzlovou architekturu s požadovanou přesností, avšak to samo nedokazuje, že se k ní současná politika evoluce měla dobrat. Závěr proto není, že rekurence nemá přínos; závěr je, že tato evoluční metoda její převahu neprokázala.

H1 je podpořena. H2 zůstává otevřená, protože robustní rekurentní limit byl větší než u DAG a nejmenší konkrétní uzamčené grafy zůstaly acyklické. H3 je podpořena pro tuto interpretovanou implementaci a naměřené nastavení: při shodném výpočetním stropu měla T4 nižší průměrnou validační přesnost než DAG. Praktická efektivita jiné specializované realizace nebyla testována.

Další práce by měla nejprve zlepšit nebo systematicky porovnat proces evoluce tak, aby mohl nalézt malé funkční struktury již doložené předchozím SPN, při stejném rozpočtu a bez vložení těchto grafů jako počátečního řešení. Teprve poté lze přesvědčivě oddělit omezení vyhledávání od vlastností rekurentní reprezentace. Sekvenční úloha s časově proměnným vstupem zůstává vhodným navazujícím testem.

### Omezení provedení

Logický plán rekurence rezervuje celý minulý vektor; skutečná rezervace tape je vykázána odděleně. Časová kontrola cleanup je konzervativní. Diagnostika SCC používá konečnou tranzitivní uzávěru. Počty operací během tréninku jsou skutečné návštěvy uzlů. Část doplňkových R2 diagnostických čítačů používá původní metodiku a nepokrývá všechny dílčí průchody. State trace obsahuje agregované finální grafy, nikoli všechny jednotlivé checkpointy a vzorky. Explicitní rozvinutý graf se vešel do kapacity stávajícího DAG plánu. Časování na úrovni nanosekund podléhá variabilitě jednotlivých sérií.

## Slovník pojmů

- DAG: orientovaný acyklický graf okamžitých výpočtů.
- BPTT: zpětná propagace přes časové kroky.
- Delay: reference výsledku z předchozího kroku.
- Tape: uložené aktivace pro gradient.
- SCC: silně souvislá komponenta grafu.
