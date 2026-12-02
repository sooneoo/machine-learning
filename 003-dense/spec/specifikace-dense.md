# Specifikace experimentu 003-dense

- **Projekt:** `003-dense`
- **Revize:** pracovní návrh 4
- **Stav:** rozpracováno; matematické vztahy a architektura se budou odvozovat společně

## Cíl

Navázat na afinní model z `001-LinearRegression` a na neuron z
`002-perceptron`. Cílem je pochopit a ověřit výpočet více spolupracujících
neuronů, později jejich trénování a vhodnou architekturu programu v C bez
frameworku. Výkon a spotřebu paměti vyhodnotíme měřením za srovnatelných
podmínek; zatím o nich netvrdíme žádnou výhodu.

Zamýšlenou ověřovací úlohou je XOR, protože jeden neuron s afinním vstupem
a rozhodovacím prahem neumí správně rozlišit všechny čtyři kombinace.
AND může sloužit jako kontrolní úloha navazující na experiment 002.
Zkouška na pravdivostní tabulce ověří naučení těchto čtyř vstupů, ne
zobecnění na neviděná data.

Pro XOR použijeme dva vstupy, dva neurony ve skryté vrstvě a jeden
výstupní neuron. Obě vrstvy používají ReLU. Ztrátovou funkcí je střední
kvadratická chyba (MSE) jako v experimentu 002. Způsob trénování
a podmínky experimentu ještě společně určíme.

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

~~~mermaid
flowchart LR
    subgraph Inputs["Vstupy"]
        x1["x₁"]
        x2["x₂"]
    end
    subgraph Hidden["Skrytá vrstva"]
        h1["Neuron 1 · ReLU · h₁"]
        h2["Neuron 2 · ReLU · h₂"]
    end
    subgraph Output["Výstupní vrstva"]
        y["Neuron · ReLU · ŷ"]
    end
    x1 --> h1
    x1 --> h2
    x2 --> h1
    x2 --> h2
    h1 --> y
    h2 --> y
~~~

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

## Postup dalšího odvozování

1. Projít dopředný výpočet sítě $2\to2\to1$ na konkrétních číslech.
   Zkontrolovat rozměry a hodnoty před ReLU i po ní v obou vrstvách.
2. Odvodit MSE a změnu její hodnoty při změně jediné váhy. Následně
   odvodit gradienty skryté vrstvy a jejich použití při aktualizaci.
3. Po odsouhlasení matematiky rozhodnout o reprezentaci dat, vlastnictví
   paměti a rozhraních programu. Poté stanovit testy a měřitelné
   kritérium úspěchu.

Vzorce pro gradienty a rozhodnutí o konkrétní implementaci doplníme až
po jejich odvození s vlastníkem projektu. Numerická kontrola gradientů
může později ověřit správnost odvozených vztahů.

## Architektura k dopracování

Z experimentu 002 známe oddělení Runneru, modelu a optimalizátoru.
Ještě není rozhodnuto, jak budou reprezentované vrstvy, kdo bude
vlastnit mezivýsledky a zda budou rozměry určené při překladu nebo běhu.
Tyto volby mají dopad na složitost programu, výpočetní čas i paměť.

```mermaid
classDiagram
    direction LR
    class Runner
    class DenseModel
    class Optimizer
    Runner ..> DenseModel : vytváří a vyhodnocuje
    Runner ..> Optimizer : řídí trénování
    Optimizer ..> DenseModel : používá parametry
```

## Závěr

Experiment zatím nemá naměřené výsledky. Dopředný výpočet příště
projdeme na malém číselném příkladu.

## Slovník

- **Neuron:** Výpočetní jednotka s vlastními vahami a biasem, která
  předává svůj afinní výsledek aktivační funkci.
- **Hustá vrstva:** Skupina neuronů, z nichž každý používá všechny
  hodnoty stejného vstupního vektoru.
- **Skrytá vrstva:** Vrstva mezi vstupem a výstupem. Její dva výsledky
  po ReLU vstupují do jediného výstupního neuronu.
- **Bias:** Vlastní přičítaná hodnota neuronu před aktivací.
- **ReLU:** Aktivace, která záporné a nulové hodnoty převádí na nulu.
- **MSE:** Průměr druhých mocnin rozdílů mezi výstupem a požadovanou
  hodnotou.
