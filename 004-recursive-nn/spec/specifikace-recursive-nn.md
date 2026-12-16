# Specifikace experimentu 004-recursive-nn

| Údaj | Hodnota |
|---|---|
| Projekt | `004-recursive-nn` |
| Revize | 1 |
| Stav | Počáteční návrh cíle |
| Datum | 2026-12-16 |

## Cíl a rozsah

Experiment porovná reprezentační schopnost dopředné sítě a sítě
s rekurzivní smyčkou na úloze *pointer chasing*. Výzkumná otázka zní,
jak se s rostoucím počtem kroků mění nároky na hloubku výpočtu a počet
parametrů, které obě sítě potřebují k přesnému vyjádření téže úlohy.
Rozdíl mezi modely má spočívat v tom, že dopředná síť má pevný sled
vrstev, zatímco síť se smyčkou může opakovaně použít tentýž přechod se
sdílenými parametry.

Hloubku výpočtu posuzujeme jako počet závislých výpočetních kroků
a velikost modelu vyjadřujeme počtem parametrů. Tato revize vymezuje
výzkumnou otázku a matematickou úlohu. Návrh trénování, měření doby běhu
a spotřeby paměti zůstává otevřený.

## Matematická úloha

Nechť $N$ je počet položek, $I=\{0,\ldots,N-1\}$ je množina jejich
indexů a $p\colon I\to I$ přiřazuje každé položce index další položky.
Pro počáteční index $s\in I$ a nezáporný celý počet kroků $k$ se hledá
koncový index $y$.

$$
i_0=s,\qquad i_{t+1}=p(i_t)\quad (0\leq t<k),\qquad y=i_k.
$$

Výsledek každého kroku určuje, na kterou položku se podíváme v dalším
kroku. Pro tabulku $p=(2,0,1)$, počáteční index $s=0$ a $k=2$ vede
posloupnost $0\to2\to1$ k výsledku $y=1$.

## Náčrt srovnání

```mermaid
flowchart LR
    U["Úloha pointer chasing"] --> D["Dopředná síť"]
    U --> R["Síť s rekurzivní smyčkou"]
    R -->|Další krok| R
    D --> S["Srovnání reprezentační schopnosti"]
    R --> S
```

Schéma zachycuje obě srovnávané varianty na úrovni výpočtu. Členění
programu, rozhraní a vlastnictví dat zůstávají otevřené. Před návrhem
experimentu je třeba dohodnout zejména kódování tabulky, počátečního
indexu a počtu kroků, rozsahy $N$ a $k$ a pravidla srovnání modelů.

Při vyhodnocení bude důležité odlišit schopnost architektury úlohu
vyjádřit od úspěchu konkrétního trénování. Přesná konstrukce vah by
prokázala, že daná síť dokáže úlohu v určeném rozsahu vyjádřit.
Případný výsledek trénování vypovídá o tom, zda se model řešení naučil
za zvolených podmínek.

## Závěr

Cílem je zjistit, jakou roli při řešení úlohy hraje opakované použití
stejného přechodu. Výsledek srovnání zatím není znám.

## Slovník pojmů

| Pojem | Význam v experimentu |
|---|---|
| Pointer chasing | Opakovaný přechod na index uložený v právě navštívené položce tabulky. |
| Reprezentační schopnost | Schopnost architektury s vhodnými parametry vracet správný koncový index pro všechny vstupy ve zkoumaném rozsahu. |
| Dopředná síť | Síť, která zpracuje vstup v pevném sledu vrstev. |
| Rekurzivní smyčka | Opakované použití téhož přechodu se sdílenými parametry, při němž stav z předchozího kroku vstupuje do dalšího. |
| Hloubka výpočtu | Počet na sebe navazujících výpočetních kroků, přičemž opakování přechodu ve smyčce se také započítává. |
