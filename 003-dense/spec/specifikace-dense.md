# Specifikace experimentu 003-dense

- **Projekt:** `003-dense`
- **Revize:** 26
- **Stav:** implementováno, vyhodnoceno párové srovnání ReLU a Leaky ReLU

## Cíl

Navázat na afinní model z `001-LinearRegression` a na neuron z
`002-perceptron`. Cílem je pochopit a ověřit výpočet více spolupracujících
neuronů, později jejich trénování a vhodnou architekturu programu v C bez
frameworku. Výkon a spotřebu paměti vyhodnotíme měřením za srovnatelných
podmínek; zatím o nich netvrdíme žádnou výhodu.

Ověřovací úlohou je XOR, protože jeden neuron s afinním vstupem
a rozhodovacím prahem neumí správně rozlišit všechny čtyři kombinace.
AND může sloužit jako kontrolní úloha navazující na experiment 002.
Zkouška na pravdivostní tabulce ověří naučení těchto čtyř vstupů, ne
zobecnění na neviděná data.

Pro XOR použijeme dva vstupy, dva neurony ve skryté vrstvě a jeden
výstupní neuron. Obě vrstvy používají ReLU. Ztráta pro jeden vzorek je
polovina čtverce chyby. Jejím průměrem přes dávku získáme polovinu střední
kvadratické chyby (MSE). První běh použije dávkový gradientní sestup (BGD).

## Teorie dopředného vyhodnocení

### Jedna hustá vrstva

Pro vstup $\mathbf{x}\in\mathbb R^n$ a vrstvu s $m$ neurony má matice
vah $A\in\mathbb R^{m\times n}$ jeden řádek pro každý neuron. Součin
$A\mathbf{x}$ vypočte všechny skalární součiny. Poté přičteme vektor biasů
$\mathbf b\in\mathbb R^m$ a použijeme ReLU po složkách.

$$
\mathbf z=A\mathbf{x}+\mathbf b,\qquad
\mathbf a=\rho(\mathbf z),\qquad \rho(t)=\max(0,t).
$$

Vektor $\mathbf z$ obsahuje hodnoty před aktivací a $\mathbf a$ výstupy
vrstvy. Výstup poslední vrstvy je predikce modelu.

### Síť pro XOR

Dva vstupy $x_1$ a $x_2$ tvoří sloupcový vektor $\mathbf{x}$. Skrytá
vrstva používá $V\in\mathbb R^{2\times2}$ a $\mathbf b_1\in\mathbb R^2$.
Její aktivované výstupy tvoří vektor $\mathbf h\in\mathbb R^2$.
Výstupní neuron používá řádkovou matici $W\in\mathbb R^{1\times2}$
a skalární bias $b_2$. Stejně jako skryté neurony používá ReLU.

$$
\mathbf h=\rho(V\mathbf{x}+\mathbf b_1),\qquad
\hat y=\rho(W\mathbf h+b_2)
     =\rho\bigl(W\,\rho(V\mathbf{x}+\mathbf b_1)+b_2\bigr).
$$

![Architektura sítě XOR se dvěma vstupy, dvěma skrytými neurony a jedním výstupním neuronem](architektura-site-xor.svg)

Každá šipka odpovídá jedné váze. Každý neuron má také vlastní bias.
ReLU ve skryté vrstvě umožňuje řešit XOR. Bez této aktivace by se obě
afinní operace složily do jediné afinní funkce. Její výstup po ReLU
a rozhodovacím prahu by nedokázal oddělit kladné případy XOR.

U sítě s $L$ vrstvami postup opakujeme. Položíme
$\mathbf a^{(0)}=\mathbf{x}$ a pro každou vrstvu spočítáme

$$
\mathbf a^{(\ell)}=
\rho\bigl(W^{(\ell)}\mathbf a^{(\ell-1)}+\mathbf b^{(\ell)}\bigr),
\qquad \ell=1,\ldots,L,
$$

kde $W^{(\ell)}$ a $\mathbf b^{(\ell)}$ jsou váhy a biasy dané vrstvy.
Predikci čteme z $\mathbf a^{(L)}$.

## Teorie zpětného vyhodnocení

Pro jeden vzorek s cílem $y$ a predikcí $\hat y$ použijeme ztrátu

$$
L=\frac{1}{2}(\hat y-y)^2,\qquad
\frac{\partial L}{\partial\hat y}=\hat y-y.
$$

Faktor $\frac12$ se při derivování vyruší s dvojkou. Pro dávku o $N$
vzorcích je průměr ztrát $J$ roven polovině MSE. Gradient $J$ získáme
zprůměrováním gradientů jednotlivých vzorků.

$$
J=\frac{1}{N}\sum_{k=1}^{N}L_k
 =\frac{1}{2N}\sum_{k=1}^{N}(\hat y_k-y_k)^2.
$$

### Řetězcové pravidlo pro váhy

Označme $\mathbf z_1=V\mathbf x+\mathbf b_1$ a
$z_2=W\mathbf h+b_2$ hodnoty před aktivací. Index $j$ označuje skrytý
neuron a index $i$ jeden ze vstupů. Pro obecné aktivace $f_1$ a $f_2$
platí $h_j=f_1(z_{1,j})$ a $\hat y=f_2(z_2)$.

Změna váhy $V_{ji}$ ve skryté vrstvě ovlivní nejprve $z_{1,j}$,
poté $h_j$, $z_2$ a nakonec predikci. Řetězcové pravidlo dává

$$
\begin{aligned}
\frac{\partial L}{\partial V_{ji}}
&=\frac{\partial L}{\partial\hat y}
  \frac{\partial\hat y}{\partial z_2}
  \frac{\partial z_2}{\partial h_j}
  \frac{\partial h_j}{\partial z_{1,j}}
  \frac{\partial z_{1,j}}{\partial V_{ji}}\\
&=(\hat y-y)f_2'(z_2)W_{1j}f_1'(z_{1,j})x_i.
\end{aligned}
$$

Pro váhu $W_{1j}$ ve výstupní vrstvě je řetězec kratší. Protože
$z_2=W_{11}h_1+W_{12}h_2+b_2$, platí
$\frac{\partial z_2}{\partial W_{1j}}=h_j$, tedy

$$
\frac{\partial L}{\partial W_{1j}}
=(\hat y-y)f_2'(z_2)h_j.
$$

### Výsledný gradient pro ReLU

Pro obě vrstvy dosadíme $f_1=f_2=\rho$. ReLU má derivaci $1$ pro
kladný vstup a $0$ pro záporný vstup. V nule derivace neexistuje.
Pro zpětný výpočet v tomto bodě používáme hodnotu $0$ stejně jako
v experimentu 002.

$$
\begin{aligned}
\frac{\partial L}{\partial V_{ji}}
&=\begin{cases}
(\hat y-y)W_{1j}x_i, & z_2>0 \text{ a } z_{1,j}>0,\\
0, & \text{jinak},
\end{cases}\\[0.6em]
\frac{\partial L}{\partial W_{1j}}
&=\begin{cases}
(\hat y-y)h_j, & z_2>0,\\
0, & \text{jinak}.
\end{cases}
\end{aligned}
$$

Pokud je $z_2\leq0$, vzorek nepřispěje ke gradientu žádné váhy.
Pokud je $z_2>0$ a $z_{1,j}\leq0$, je příspěvek k vahám
spojeným s neuronem $j$ nulový. Druhý skrytý neuron může stále
přispět ke gradientu.

### Gradienty biasů

Každý bias se přičítá přímo k váženému součtu svého neuronu. Proto
$\frac{\partial z_2}{\partial b_2}=1$ a
$\frac{\partial z_{1,j}}{\partial b_{1,j}}=1$. Pro jeden vzorek označme
$\delta_2=\frac{\partial L}{\partial z_2}$ a
$\delta_{1,j}=\frac{\partial L}{\partial z_{1,j}}$. Se zvolenou
konvencí ReLU v nule platí

$$
\delta_2=(\hat y-y)\rho'(z_2),\qquad
\delta_{1,j}=\delta_2 W_{1j}\rho'(z_{1,j}).
$$

Podle řetězcového pravidla získáme gradienty biasů v obou vrstvách.

$$
\begin{aligned}
\frac{\partial L}{\partial b_2}
&=\frac{\partial L}{\partial z_2}\frac{\partial z_2}{\partial b_2}
 =\delta_2,\\
\frac{\partial L}{\partial b_{1,j}}
&=\frac{\partial L}{\partial z_{1,j}}
  \frac{\partial z_{1,j}}{\partial b_{1,j}}
 =\delta_{1,j}.
\end{aligned}
$$

Stejné hodnoty $\delta_2$ a $\delta_{1,j}$ použijeme pro gradienty
vah jako $\frac{\partial L}{\partial W_{1j}}=\delta_2h_j$ a
$\frac{\partial L}{\partial V_{ji}}=\delta_{1,j}x_i$.

### Aktualizace parametrů po dávce

Pro každý parametr $p$ spočítá `optimizer_backward()` průměr jeho
gradientů z $N$ vzorků. Všechny příspěvky se počítají ze stejné sady
parametrů před aktualizací.

$$
g_p=\frac{\partial J}{\partial p}
   =\frac{1}{N}\sum_{k=1}^{N}\frac{\partial L_k}{\partial p}.
$$

`optimizer_update(Optimizer *self, float lr)` odečte od každého parametru
vloženého modelu jeho uložený průměrný gradient vynásobený rychlostí
učení $\eta$, kterou dostane v argumentu `lr`.

$$
\begin{aligned}
V_{ji}  &\gets V_{ji}  - \eta g_{V_{ji}},&
b_{1,j} &\gets b_{1,j} - \eta g_{b_{1,j}},\\
W_{1j}  &\gets W_{1j}  - \eta g_{W_{1j}},&
b_2     &\gets b_2     - \eta g_{b_2}.
\end{aligned}
$$

Při aktualizaci se použijí již zprůměrované hodnoty. Například gradient
skryté vrstvy byl vypočtený z původního $W_{1j}$ a zůstává stejný,
i když se výstupní váha během aktualizace změní.


## Architektura programu

Z experimentu 002 přebíráme rozdělení na Runner, model a Optimizer,
samostatný výpočet gradientů a následnou aktualizaci parametrů.
Runner vytvoří optimalizátor na zásobníku. `Optimizer` obsahuje
model hodnotou jako člen `DenseModel model` a vlastní pole gradientů.
Konstruktor `Optimizer optimizer(DenseModel model)` převezme počáteční
model hodnotou. Aktualizace při trénování mění přímo vložený model.

~~~mermaid
classDiagram
    direction LR
    class Runner {
        +main()
    }
    class DenseModel {
        +float hidden_weights[2][2]
        +float hidden_biases[2]
        +float output_weights[1][2]
        +float output_biases[1]
        +dense_model() DenseModel
        +dense_model_forward() float
    }
    class Optimizer {
        +DenseModel model
        +optimizer(DenseModel model) Optimizer
        +optimizer_backward() float
        +optimizer_update(float lr) void
        -dense_model_forward_training() DenseTrainingForward
    }
    class DenseTrainingForward {
        +float h[2]
        +float prediction
    }
    Runner ..> DenseModel : vytváří a vyhodnocuje
    Runner ..> Optimizer : řídí trénování
    Optimizer "1" *-- "1" DenseModel : vlastní hodnotou
    Optimizer ..> DenseTrainingForward : používá pro jeden vzorek
~~~

### DenseModel

V C budou parametry uloženy jako pevná pole typu `float`. Jeden řádek
matice vah patří jednomu neuronu a každý sloupec odpovídá jednomu vstupu
do dané vrstvy.

| Parametr | Pole v C | Význam |
|---|---|---|
| $V$ | `hidden_weights[2][2]` | Dvě vstupní váhy pro každý skrytý neuron |
| $\mathbf b_1$ | `hidden_biases[2]` | Jeden bias na skrytý neuron |
| $W$ | `output_weights[1][2]` | Dvě váhy pro výstupní neuron |
| $b_2$ | `output_biases[1]` | Bias jediného výstupního neuronu |

Veřejné rozhraní modelu má dvě funkce.

~~~c
DenseModel dense_model(void);
float dense_model_forward(const DenseModel *self, const float x[2]);
~~~

Konstruktor vrací strukturu hodnotou. `DenseModel` obsahuje pouze váhy
a biasy. `dense_model_forward` přijímá dvojici vstupů, čte parametry
a vrací jedinou predikci po ReLU. Při inferenci průběžně sčítá příspěvky
skrytých neuronů do vstupu výstupní ReLU.

### Počáteční hodnoty parametrů

Před voláním konstruktoru Runner nastaví `srand(42)`. Konstruktor
použije samostatné volání `rand()` pro každou váhu a každý bias v obou
vrstvách. Každou vylosovanou hodnotu převede do intervalu $[0,1]$.
Stejný seed může v různých knihovnách C dát odlišnou posloupnost.

Vstupy XOR jsou nezáporné, takže kladné počáteční váhy pomáhají udržet
ReLU aktivní pro vzorky $(1,0)$ a $(0,1)$ s cílem $1$, pokud začneme
s nezápornými biasy. Interval patří pouze k inicializaci. Při učení se
váhy mohou stát zápornými. Síť s výhradně nezápornými vahami by byla
neklesající v každém vstupu, ale XOR při přechodu z $(1,0)$ na $(1,1)$
klesá z $1$ na $0$.

Jsou-li všechny počáteční biasy kladné, ReLU začíná v aktivní oblasti
i pro $(0,0)$ a síť pro tento vzorek vrací kladnou predikci při cíli $0$.
Dokud zůstávají všechny neurony aktivní pro celou tabulku XOR, síť se
na těchto vstupech chová jako jediná afinní funkce.

### Optimizer a Runner

Runner volá `optimizer_backward()` přímo. Funkce spočítá a vrátí
ztrátu $J$ a uloží průměrné gradienty dávky do optimalizátoru.
`optimizer_update()` použije uložené gradienty k aktualizaci členu
`model`.

V `optimizer.c` bude interní funkce `dense_model_forward_training()`.
Přijímá model a vstup jednoho vzorku. Hodnotou vrací strukturu
`DenseTrainingForward`, která obsahuje dva výstupy skryté vrstvy
po ReLU v poli `h[2]` a predikci `prediction`. Stejné pomocné výpočty
neuronu pro vážený součet, bias a ReLU použije i veřejný
`dense_model_forward()`.

`optimizer_backward()` si vrácenou strukturu ponechá lokálně po dobu
zpracování vzorku. Z kladnosti `h[j]` a `prediction` určí, zda
skrytá a výstupní ReLU propustí gradient. Do dalšího vzorku přenese
součty gradientů a ztráty.

Runner v `main.c` sestaví trénovací data, řídí učení a vyhodnotí
predikce XOR. Po trénování může převzít člen `model` z optimalizátoru
jako samostatnou hodnotu `DenseModel` a použít ho k inferenci.

`optimizer_backward()` očekává platný ukazatel na optimalizátor,
neprázdnou dávku a odpovídající pole konečných vstupů a cílů. Inference
očekává platný model a dvě vstupní hodnoty.

## Podmínky trénování

Celou trénovací dávku tvoří čtyři kombinace XOR. V každé epoše je
Runner předá do `optimizer_backward()` v pořadí uvedeném v tabulce.

| $x_1$ | $x_2$ | Cíl $y$ |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Během průchodu dávkou se všechny gradienty počítají ze stejných vah
a biasů. `optimizer_backward()` jejich příspěvky zprůměruje přes čtyři
vzorky a uloží je. Na konci epochy zavolá Runner jednou
`optimizer_update()`.

První běh má $10$ epoch a po celou dobu používá rychlost učení
$\eta=0{,}1$ (`lr = 0.1f`). Provede tedy celkem $10$ aktualizací
vah a biasů. Kontrolní běh používá stejné nastavení a prodlužuje
trénování na $100$ epoch. Bod v epoše $0$ je ztráta před prvním krokem.
Závěrečné vyhodnocení vypíše spojité predikce na trénovací tabulce.

## Průběh a výsledky

![Naměřený vývoj ztráty při trénování XOR na Linuxu a Windows](graf-ztraty-xor.svg)

| Platforma | Počáteční $J$ | $J$ po 10 epochách | $J$ po 100 epochách |
|---|---:|---:|---:|
| Linux x86_64 | $0{,}519048$ | $0{,}131859$ | $0{,}125444$ |
| Windows x86_64 | $0{,}202441$ | $0{,}125550$ | $0{,}125031$ |

Ztráta klesala v obou bězích. Po deseti epochách však vstup $(1,1)$
s cílem $0$ stále dostal nejvyšší predikci, přibližně $0{,}6761$
na Linuxu a $0{,}5536$ na Windows.

Před prvním krokem a po každé ze 100 aktualizací jsme pro všechny čtyři
vstupy kontrolovali hodnotu před ReLU. To dává 404 měření na neuron
a platformu. Všechna měření byla kladná.

| Platforma | Minimum $z_{1,1}$ | Minimum $z_{1,2}$ | Minimum $z_2$ |
|---|---:|---:|---:|
| Linux x86_64 | $0{,}441946$ | $0{,}050554$ | $0{,}342690$ |
| Windows x86_64 | $0{,}491232$ | $0{,}371681$ | $0{,}462678$ |

V kladné oblasti jsou obě vrstvy afinní. Nejmenší ztráty afinního
modelu na celé tabulce XOR dosahuje konstantní predikce $\hat y=0{,}5$,
pro kterou $J=0{,}125$. Tuto hodnotu znázorňuje přerušovaná čára.
Odlišné průběhy na Linuxu a Windows odpovídají rozdílným počátečním
parametrům z `rand()` při stejném seedu.

### Srovnávací běh se sigmoidou na výstupu

Měníme výstupní aktivaci a odpovídající člen řetězcového pravidla.
Skrytá vrstva používá ReLU. Ztráta zůstává $J=\frac12\operatorname{MSE}$,
stejně jako celá dávka XOR, seed 42, rychlost učení $0{,}1$ a 100 epoch.
Na každé platformě začínají obě varianty ze stejných vah a biasů.

$$
\hat y=\sigma(z_2)=\frac{1}{1+\mathrm{e}^{-z_2}},\qquad
\delta_2=(\hat y-y)\hat y(1-\hat y).
$$

Všechny gradienty se dál počítají z $\delta_2$ a ze skrytých výstupů
podle řetězcového pravidla výše. Kontrola konečnými diferencemi ověřila všech
devět gradientů mimo body zlomu ReLU.

![Srovnání výstupní ReLU a sigmoidy při stejné ztrátě](graf-xor-vystupni-aktivace.svg)

| Platforma | Sigmoida, počáteční $J$ | Sigmoida, $J$ po 100 epochách | ReLU, $J$ po 100 epochách |
|---|---:|---:|---:|
| Linux x86_64 | $0{,}166187$ | $0{,}128682$ | $0{,}125444$ |
| Windows x86_64 | $0{,}146053$ | $0{,}126430$ | $0{,}125031$ |

Na Linuxu byl druhý skrytý neuron neaktivní devětkrát, vždy pro
vstup $(0,0)$ v části běhu od 86. do 99. dokončené epochy.
Na Windows zůstaly oba skryté neurony aktivní pro všechny vzorky.

### Srovnávací běh se ztrátou BCE

Skrytá vrstva používá ReLU a výstupní vrstva sigmoidu ve všech
porovnávaných bězích. Zachováváme celou dávku XOR, seed 42, rychlost
učení $0{,}1$ a 100 epoch. Na každé platformě mají obě varianty shodnou
inicializaci. Pro cíle $y\in\{0,1\}$ ztrátu BCE počítáme pomocí hodnoty
$z_2$ před sigmoidou.

$$
\begin{aligned}
L_{\mathrm{BCE}}
 &= -y\log(\hat y)-(1-y)\log(1-\hat y)\\
 &= \max(z_2,0)-y z_2+\log\!\bigl(1+\mathrm{e}^{-|z_2|}\bigr),\\
\frac{\partial L_{\mathrm{BCE}}}{\partial z_2}
 &= \hat y-y.
\end{aligned}
$$

Výpočet z $z_2$ se vyhne logaritmu zaokrouhlené pravděpodobnosti.
Při polovině MSE gradient v témže místě obsahuje další faktor
$\hat y(1-\hat y)$. Stejná rychlost učení proto u obou ztrát znamená
různě velké kroky. V obou bězích měříme průměrnou BCE i polovinu MSE
pro stejné predikce. Konečné diference ověřily gradienty varianty BCE
na obou platformách.

![Společná metrika pro trénování pomocí poloviny MSE a BCE](graf-xor-mse-bce.svg)

| Platforma | Trénovací ztráta | Polovina MSE po 100 epochách | BCE po 100 epochách |
|---|---|---:|---:|
| Linux x86_64 | Polovina MSE | $0{,}128682$ | $0{,}708812$ |
| Linux x86_64 | BCE | $0{,}116943$ | $0{,}660859$ |
| Windows x86_64 | Polovina MSE | $0{,}126430$ | $0{,}698918$ |
| Windows x86_64 | BCE | $0{,}125115$ | $0{,}693612$ |

Při trénování s BCE na Linuxu byly závěrečné predikce v pořadí
$(0,0)$, $(0,1)$, $(1,0)$, $(1,1)$ přibližně
$0{,}4861$, $0{,}5010$, $0{,}5453$, $0{,}4935$.
Při prahu $0{,}5$ vyšly správně všechny čtyři kombinace.
Druhý skrytý neuron se začal dostávat do neaktivní oblasti
po 19 aktualizacích a celkem měl 118 nekladných vstupů do ReLU
z 404 měření. Na Windows zůstaly oba skryté neurony aktivní.
Tam dostal nejvyšší predikci $0{,}5238$ vstup $(0,0)$ s cílem $0$.

### Srovnávací běh se sigmoidou ve skryté vrstvě

Obě varianty používají výstupní sigmoidu, BCE, celou dávku XOR, seed 42,
rychlost učení $0{,}1$ a 100 epoch. Mění se pouze aktivace skryté vrstvy.
Se sigmoidou je $h_j=\sigma(z_{1,j})$ a zpětný výpočet používá

$$
\delta_{1,j}=(\hat y-y)\,W_{1j}\,h_j(1-h_j).
$$

Gradienty sigmoidální varianty jsme ověřili konečnými diferencemi
na obou platformách.

![Srovnání skryté ReLU a sigmoidy při trénování pomocí BCE](graf-xor-skryta-aktivace.svg)

| Platforma | Skrytá aktivace | Polovina MSE po 100 epochách | BCE po 100 epochách | Správně při prahu $0{,}5$ |
|---|---|---:|---:|---:|
| Linux x86_64 | ReLU | $0{,}116943$ | $0{,}660859$ | 4 ze 4 |
| Linux x86_64 | Sigmoida | $0{,}124978$ | $0{,}693060$ | 3 ze 4 |
| Windows x86_64 | ReLU | $0{,}125115$ | $0{,}693612$ | 2 ze 4 |
| Windows x86_64 | Sigmoida | $0{,}125046$ | $0{,}693333$ | 2 ze 4 |

Na Linuxu se sigmoidou ve skryté vrstvě dostal nejvyšší predikci
$0{,}5115$ vstup $(1,1)$ s cílem $0$. Na Windows ležely všechny
čtyři predikce těsně nad prahem $0{,}5$. V obou případech se výstupy
držely blízko konstantní predikce $0{,}5$.

## Srovnání se dvěma skrytými vrstvami

Na poslední běh navazuje varianta $2\to2\to2\to1$. Mezi první skrytou
vrstvu a výstupní neuron vložíme druhou hustou vrstvu se dvěma neurony.
Obě skryté vrstvy i výstup používají sigmoidu. Každý neuron přijímá
všechny výstupy předchozí vrstvy.

~~~mermaid
flowchart LR
    X["2 vstupy XOR"] --> H1["Skrytá vrstva 1<br/>2 neurony · sigmoida"]
    H1 --> H2["Skrytá vrstva 2<br/>2 neurony · sigmoida"]
    H2 --> Y["Výstupní vrstva<br/>1 neuron · sigmoida"]
~~~

Označme $\mathbf h^{(1)}$ a $\mathbf h^{(2)}$ výstupy skrytých vrstev.
Druhá skrytá vrstva přidává matici vah $U\in\mathbb R^{2\times2}$
a dva biasy $\mathbf b^{(2)}$. Výstupní řádek vah $W$ zůstává
o rozměru $1\times2$.

$$
\begin{aligned}
\mathbf h^{(1)} &= \sigma(V\mathbf x+\mathbf b^{(1)}),\\
\mathbf h^{(2)} &= \sigma(U\mathbf h^{(1)}+\mathbf b^{(2)}),\\
\hat y &= \sigma(W\mathbf h^{(2)}+b^{(3)}).
\end{aligned}
$$

Srovnávací běh používá BCE, všechna čtyři data XOR, seed 42,
rychlost učení $0{,}1$ a 100 epoch dávkového gradientního sestupu.
Obě varianty mají stejné počáteční parametry první skryté a výstupní
vrstvy. Šest parametrů vložené vrstvy bereme z dalších hodnot téže
posloupnosti `rand()` převedených do intervalu $[0,1]$.

Zpětný výpočet přenese gradient z druhé skryté vrstvy do první
přes $U^{\mathsf T}$. Konečné diference ověřily gradienty všech
parametrů i krok aktualizace u obou variant.

![Naměřený vývoj BCE u sítí s jednou a dvěma skrytými vrstvami](graf-xor-hloubka.svg)

| Platforma | Skryté vrstvy | BCE po 100 epochách | Polovina MSE po 100 epochách | Správně při prahu $0{,}5$ |
|---|---:|---:|---:|---:|
| Linux x86_64 | 1 | $0{,}693060$ | $0{,}124978$ | 3 ze 4 |
| Linux x86_64 | 2 | $0{,}693148$ | $0{,}125000$ | 2 ze 4 |
| Windows x86_64 | 1 | $0{,}693333$ | $0{,}125046$ | 2 ze 4 |
| Windows x86_64 | 2 | $0{,}693223$ | $0{,}125019$ | 2 ze 4 |

Se dvěma skrytými vrstvami ležely na obou platformách všechny čtyři
predikce těsně nad $0{,}5$. Vložená vrstva zvýšila počet parametrů
z 9 na 15 a přidala dvě vyhodnocení sigmoidy na vzorek.

## Srovnání Adamu s dávkovým gradientním sestupem

Srovnání používá síť $2\to2\to1$ se sigmoidou ve skryté i výstupní
vrstvě. Obě varianty používají BCE, celou dávku XOR, stejné počáteční
parametry ze seedu 42 na dané platformě, $100$ epoch a rychlost učení
$\eta=0{,}1$. Každá epocha poskytne jeden průměrný gradient dávky a
jednu aktualizaci parametrů.

### Pravidlo aktualizace

Pro parametr $p$ a jeho průměrný gradient $g_{p,t}$ v kroku $t$
počítáme Adam podle [algoritmu 1 Kingmy a Baa](https://arxiv.org/pdf/1412.6980#page=2).

$$
\begin{aligned}
m_{p,t} &= \beta_1m_{p,t-1}+(1-\beta_1)g_{p,t},\\
v_{p,t} &= \beta_2v_{p,t-1}+(1-\beta_2)g_{p,t}^2,\\
\hat m_{p,t} &= \frac{m_{p,t}}{1-\beta_1^t},\qquad
\hat v_{p,t} = \frac{v_{p,t}}{1-\beta_2^t},\\
p_t &= p_{t-1}-\eta\,
      \frac{\hat m_{p,t}}{\sqrt{\hat v_{p,t}}+\varepsilon}.
\end{aligned}
$$

Používáme $\beta_1=0{,}9$, $\beta_2=0{,}999$ a $\varepsilon=10^{-8}$.
Oba momenty začínají na nule a $t$ roste jednou za dávku. Do druhého
momentu vstupuje čtverec průměrného gradientu dávky.

### Provedení a ověření

Srovnávací běhy v `main.c` používají stejný výpočet BCE a gradientu
pro obě metody. Samostatný `AdamState` obsahuje první a druhý moment pro šest
vah a tři biasy a průběžné mocniny $\beta_1^t$ a $\beta_2^t$.
Adam při aktualizaci navíc počítá odmocninu a dělení pro každý parametr.

Jednotkové testy ověřují první dva kroky proti ručnímu výpočtu a
chování při nulovém počátečním gradientu. Obě metody používají
stejné $\eta$, ze kterého odvozují různě velké kroky.

### Výsledky

![Průběh BCE při použití Adamu a dávkového gradientního sestupu](graf-xor-adam.svg)

| Platforma | Aktualizace | BCE po 100 epochách | Polovina MSE po 100 epochách | Správně při prahu $0{,}5$ |
|---|---|---:|---:|---:|
| Linux x86_64 | BGD | $0{,}693060$ | $0{,}124978$ | 3 ze 4 |
| Linux x86_64 | Adam | $0{,}442174$ | $0{,}073406$ | 3 ze 4 |
| Windows x86_64 | BGD | $0{,}693333$ | $0{,}125046$ | 2 ze 4 |
| Windows x86_64 | Adam | $0{,}481614$ | $0{,}083782$ | 3 ze 4 |

Po 100 epochách s Adamem dostal vstup $(1,1)$ s cílem $0$ predikci
$0{,}6123$ na Linuxu a $0{,}6637$ na Windows. Ostatní tři vzorky
byly při prahu $0{,}5$ klasifikovány správně.

### Adam po 1000 epochách

Delší běh používá stejnou architekturu $2\to2\to1$ se sigmoidami, BCE,
celou dávku XOR, seed 42 a rychlost učení $0{,}1$. Graf ukazuje
polovinu MSE z hodnot vypsaných programem. Přerušované čáry značí
odvozené hodnoty pro skupiny vstupů s téměř shodnou predikcí.

![Průběh poloviny MSE s Adamem během 1000 epoch](graf-xor-adam-1000.svg)

| Platforma | BCE po 1000 epochách | Polovina MSE po 1000 epochách |
|---|---:|---:|
| Windows x86_64 | $0{,}477500$ | $0{,}083346$ |
| Linux x86_64 | $0{,}346908$ | $0{,}062516$ |

| Vstup | Cíl | Predikce na Windows | Predikce na Linuxu |
|---|---:|---:|---:|
| $(0,0)$ | 0 | $0{,}000230$ | $0{,}000537$ |
| $(0,1)$ | 1 | $0{,}666569$ | $0{,}499942$ |
| $(1,0)$ | 1 | $0{,}666560$ | $0{,}999452$ |
| $(1,1)$ | 0 | $0{,}666641$ | $0{,}500068$ |

Pokud skrytá vrstva předá pro několik vzorků téměř shodné hodnoty,
výstupní neuron jim přiřadí téměř stejnou pravděpodobnost $q$.
Pro přesně shodnou predikci je minimum BCE dané průměrem cílů skupiny.
Při výpočtu poloviny MSE se součet čtverců chyb stále dělí osmi,
protože dávka obsahuje čtyři vzorky.

Na Windows měly oba skryté výstupy pro $(0,1)$, $(1,0)$ a $(1,1)$
hodnotu menší než $4\cdot10^{-5}$. Skupina má cíle $1,1,0$, takže
společná predikce se blíží $q=2/3$. Při zanedbání malé chyby
zbývajícího vzorku vychází

$$
\frac{(1-2/3)^2+(1-2/3)^2+(0-2/3)^2}{8}
=\frac{1}{12}\approx 0{,}08333.
$$

Na Linuxu se podobně slily vstupy $(0,1)$ a $(1,1)$. Oba skryté
výstupy byly pro tyto dva vzorky menší než $4\cdot10^{-5}$.
Jejich cíle $1,0$ dávají společnou predikci blízkou $q=0{,}5$.
Zbývající dva vzorky mají predikce blízké svým cílům, takže vychází

$$
\frac{(1-1/2)^2+(0-1/2)^2}{8}=\frac{1}{16}=0{,}0625.
$$

Pro skupiny s téměř nulovými skrytými výstupy je malá i derivace
sigmoidy $h_j(1-h_j)$. Gradient první vrstvy je u těchto vzorků slabý,
takže se jejich skryté výstupy v tomto běhu oddělují pomalu.

### Adam se skrytou ReLU a sigmoidou

Obě varianty používají síť $2\to2\to1$, výstupní sigmoidu, BCE,
celou dávku XOR, seed 42, $\eta=0{,}1$ a 1000 epoch.
Mění se aktivace skryté vrstvy. Na každé platformě začínají obě
varianty ze stejných vah a biasů. Ve zpětném výpočtu se pro skrytou
sigmoidu používá faktor $h_j(1-h_j)$. U ReLU je faktor $1$ v kladné
oblasti a $0$ při nekladném vstupu do aktivace.

![Naměřený vývoj BCE při použití skryté ReLU a sigmoidy v Adamovi](graf-xor-adam-skryta-aktivace.svg)

Svislá osa grafu je logaritmická. Tabulka uvádí výsledek po
1000 epochách a klasifikaci trénovacích vzorků při prahu $0{,}5$.

| Platforma | Skrytá aktivace | BCE | Polovina MSE | Správně |
|---|---|---:|---:|---:|
| Linux x86_64 | Sigmoida | $0{,}346908$ | $0{,}062516$ | 2 ze 4 |
| Linux x86_64 | ReLU | $0{,}477396$ | $0{,}083333$ | 3 ze 4 |
| Windows x86_64 | Sigmoida | $0{,}477500$ | $0{,}083346$ | 3 ze 4 |
| Windows x86_64 | ReLU | $0{,}000245$ | $4{,}67\cdot 10^{-8}$ | 4 ze 4 |

Ve Windows první skrytá ReLU po trénování propouštěla pouze vstup
$(0,0)$ a druhá pouze $(1,1)$. Oba vstupy s cílem $1$ měly skryté
výstupy $(0,0)$ a predikci $0{,}99957$. Pro vstupy s cílem $0$ klesla
predikce pod $0{,}00007$.

V Linuxu propouštěla první skrytá ReLU pouze vstup $(0,0)$, druhá měla
nulový výstup pro všechny čtyři vstupy. Zbývající tři vzorky se shodnými
skrytými výstupy dostaly predikci přibližně $2/3$. Polovina MSE proto
odpovídá hodnotě $1/12$ odvozené pro skupinu s cíli $1,1,0$.

### ReLU a Leaky ReLU se shodnými inicializacemi

Leaky ReLU propouští část gradientu i v záporné oblasti. Se sklonem
$\alpha=0{,}01$ má tvar

$$
f_\alpha(z)=
\begin{cases}
z,& z>0,\\
\alpha z,& z\leq 0.
\end{cases}
$$

Derivace je $1$ pro $z>0$ a $\alpha$ pro $z<0$. V bodě $z=0$
derivace neexistuje a zpětný výpočet používá levou hodnotu $\alpha$.
V řetězcovém pravidle se mění pouze faktor skryté aktivace.

Každá aktivace trénovala síť $2\to2\to1$ ze stejných 16 sad vah a biasů
na Linuxu i Windows. Pro shodu parametrů používá Runner jen pro toto
srovnání 32bitový lineární kongruenční generátor se seedem 42.
Z horních 24 bitů vznikají hodnoty v $[0,1)$, devět na sadu.
Každý běh začal s prázdným stavem Adamu. Zachoval výstupní sigmoidu,
BCE, $\eta=0{,}1$ a jednu aktualizaci nad celou tabulkou XOR v každé
z 1000 epoch. Za úspěch se počítá správná klasifikace všech čtyř
vstupů, přičemž predikce alespoň $0{,}5$ znamená třídu $1$.

![Průměrná BCE z 16 běhů s ReLU a Leaky ReLU na obou platformách](graf-xor-adam-leaky-relu.svg)

| Platforma | ReLU: úspěšné běhy | ReLU: průměrná BCE | Leaky ReLU: úspěšné běhy | Leaky ReLU: průměrná BCE |
|---|---:|---:|---:|---:|
| Linux x86_64 | 4/16 | $0{,}41208$ | 12/16 | $0{,}18033$ |
| Windows x86_64 | 4/16 | $0{,}41208$ | 12/16 | $0{,}18030$ |

Úspěšné byly na obou platformách stejné sady. Ve čtyřech případech
uspěly obě aktivace, v osmi pouze Leaky ReLU a ve čtyřech selhaly
obě. V těchto čtyřech případech obě varianty dávaly predikce blízko
$0{,}5$ a BCE zůstala u $\ln 2\approx 0{,}69315$. U všech úspěšných
běhů s Leaky ReLU byla každá predikce od klasifikačního prahu vzdálená
alespoň $0{,}446$.

#### Proč se čtyři běhy s Leaky ReLU zastavily

Měření po každé epoše ukázalo stejný průběh na obou platformách.
Od uvedené epochy dávaly oba skryté neurony záporný výstup pro všechny
čtyři vstupy až do konce trénování. Tabulka uvádí po 1000 epochách
největší absolutní složku gradientu skrytých vah a biasů napříč
jednotlivými vzorky a v průměru celé dávky.

| Inicializace | Záporná větev pro všechny vstupy od epochy | Gradient jednoho vzorku | Gradient celé dávky |
|---|---:|---:|---:|
| 3 | 18 | $7{,}00\cdot 10^{-4}$ | $6{,}76\cdot 10^{-8}$ |
| 4 | 15 | $1{,}72\cdot 10^{-3}$ | $8{,}96\cdot 10^{-7}$ |
| 13 | 10 | $2{,}00\cdot 10^{-3}$ | $1{,}23\cdot 10^{-6}$ |
| 14 | 8 | $4{,}60\cdot 10^{-4}$ | $6{,}08\cdot 10^{-8}$ |

![Výstupy skrytých neuronů a gradienty při inicializaci č. 13](graf-xor-leaky-relu-gradienty.svg)

Když všechny vzorky používají zápornou větev $f_\alpha(z)=\alpha z$,
je vstup do výstupní sigmoidy afinní funkcí vstupů sítě. Takový model
XOR při prahu $0{,}5$ nerozliší. Minimum BCE v této třídě modelů dává
konstantní predikce $0{,}5$. V tomto bodě se rezidua $+0{,}5$ a $-0{,}5$
vyruší v součtech pro bias i obě vstupní váhy a BCE je konvexní funkcí
afinních koeficientů. Faktor $\alpha=0{,}01$ gradienty jednotlivých
vzorků zeslabuje a jejich opačná znaménka se při průměrování dávky
téměř vyruší.

V úspěšném běhu č. 1 měl po 100 epochách druhý neuron kladný výstup
pouze pro $(1,1)$, zatímco první byl pro všechny vstupy v záporné
větvi. Po 500 epochách už oba neurony měly smíšená znaménka a BCE
klesla na $0{,}00155$.

## Závěr

S výstupní ReLU se ztráta za 100 epoch přiblížila k minimu afinního
modelu $J=0{,}125$. Všechny neurony po celý sledovaný běh pracovaly
v kladné oblasti ReLU. Samostatný test s ručně zvolenými parametry
získal přesné výstupy XOR se stejnou architekturou.

Samotná výměna výstupní aktivace za sigmoidu při polovině MSE
k naučení XOR za 100 epoch nevedla. S výstupní sigmoidou dala BCE
po stejném počtu epoch nižší hodnoty obou měřených ztrát na obou
platformách. Linuxový běh správně klasifikoval všechny čtyři
trénovací vzorky při prahu $0{,}5$, jeden kladný vzorek však ležel
jen těsně nad prahem. Windowsový běh správné rozlišení nedosáhl.
Se sigmoidou v obou vrstvách a BCE dosáhl model po 100 epochách
nejvýše tří správných odpovědí ze čtyř. Přidání druhé sigmoidální
skryté vrstvy vedlo k výsledku dvě ze čtyř na obou platformách.
U sítě s jednou skrytou vrstvou Adam snížil BCE i polovinu MSE
na obou platformách. Po 100 epochách rozlišil tři vzorky ze čtyř při
prahu $0{,}5$. Po prodloužení na 1000 epoch se polovina MSE přiblížila
k hodnotě odpovídající skupinám vstupů s téměř shodnými skrytými
výstupy. S výstupní sigmoidou, skrytou ReLU a Adamem rozlišil Windows
po 1000 epochách celé XOR. Linuxový běh správně klasifikoval tři
vzorky ze čtyř. Zjištění platí pro zvolené inicializace, rychlost
učení a počet epoch.

Při shodných 16 inicializacích se s Leaky ReLU a Adamem podařilo
naučit XOR ve třech čtvrtinách běhů, s ReLU v jedné čtvrtině.
Rozdíl se projevil na obou platformách. U čtyř společných neúspěchů
skončily oba skryté neurony v záporné větvi pro celou dávku. Síť se
pak pro čtyři vstupy XOR chovala jako afinní model se sigmoidou
a gradienty vzorků se v dávce téměř vyrušily. Výsledek platí pro tento
výběr inicializací a rozpočet 1000 epoch.

Závěr čeká na odsouhlasení.

## Vazba na zdrojový kód

- `src/dense_model.c` obsahuje konstruktor a inferenci.
- `src/optimizer.c` obsahuje trénovací dopředný výpočet, gradienty
  dávky a aktualizaci modelu.
- `src/main.c` volá z `main()` jedinou trénovací funkci podle volby
  `experiment`. Párové srovnání spouštějí volby `RELU_ADAM_STUDY`
  a `LEAKY_RELU_ADAM_STUDY` přes `make exec`.
- `src/depth_trial.c` počítá predikce, BCE a gradienty pro obě hloubky
  a používá zvolenou skrytou aktivaci.
- `src/adam.c` obsahuje aktualizaci parametrů podle Adamu.
- `tests/main.c` ověřuje inicializaci, přesný model XOR, gradienty
  numerickou derivací, chování ReLU a Leaky ReLU v záporné oblasti
  a v nule a aktualizaci parametrů.

## Slovník

- **Neuron:** Výpočetní jednotka s vlastními vahami a biasem, která
  předává svůj afinní výsledek aktivační funkci.
- **Hustá vrstva:** Skupina neuronů, z nichž každý používá všechny
  hodnoty stejného vstupního vektoru.
- **Skrytá vrstva:** Vrstva mezi vstupem a výstupem. Její dva výsledky
  po ReLU vstupují do jediného výstupního neuronu.
- **Bias:** Vlastní přičítaná hodnota neuronu před aktivací.
- **ReLU:** Aktivace, která záporné a nulové hodnoty převádí na nulu.
- **Leaky ReLU:** Varianta ReLU, která v záporné oblasti propouští
  vstup i gradient v poměru $\alpha=0{,}01$.
- **Sigmoida:** Aktivace, která převádí $z_2$ na hodnotu mezi $0$ a $1$.
  Ve srovnávacích bězích se používá na výstupu i ve skryté vrstvě.
- **MSE:** Průměr čtverců rozdílů mezi predikcí a cílem. Polovinu MSE
  používáme jako výchozí ztrátu a společnou metriku pro srovnání.
- **BCE:** Binární křížová entropie. Měří ztrátu sigmoidální
  predikce vzhledem k binárnímu cíli.
- **Gradient:** Vektor parciálních derivací ztráty podle parametrů sítě.
  Pro dávku vznikne zprůměrováním příspěvků jednotlivých vzorků.
- **Epocha:** Jeden průchod všemi čtyřmi trénovacími vzorky XOR.
- **BGD:** Dávkový gradientní sestup, který aktualizuje parametry jednou
  na konci epochy podle průměrného gradientu celé trénovací množiny.
- **Adam:** Metoda aktualizace parametrů, která pro každou váhu a bias
  používá průběžný průměr gradientů a průběžný průměr jejich čtverců.
