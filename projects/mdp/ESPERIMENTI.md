# CatWorld: report degli esperimenti

Stato al 25 dicembre 2026. Sono prove preliminari: servono a verificare gli agenti e a scegliere mappa e difficoltà. Gli esperimenti sui parametri del README sono ancora da fare.

## Risultati in breve

- Il Q-learning funziona: con barre corte (L = 2) e 3 milioni di passi raggiunge uno **score di 87.4 su 100**.
- Con barre lunghe (L = 5) 500 mila passi non bastano: circa una visita per ogni coppia stato-azione.
- Scambiare ciotola e giochi fa usare al gatto anche la parte sinistra della casa.
- Con un calo delle barre di 0.05 il mondo è troppo facile; con **0.1** il gatto deve scegliere.
- Per finestra e giochi la **posizione conta più del costo**: chi sta in alto al centro è usato circa il 12% del tempo.
- Il terrazzo resta quasi inutilizzato in tutte le configurazioni con la ciotola a sinistra.

## Metodo

| Aspetto | Scelta |
|---|---|
| Discount | $\gamma = 0.95$ |
| Policy per le prove sulla mappa | ottima, da value iteration, L = 5 (57.024 stati) |
| Misura | una simulazione di 20.000 passi, seed 0: % di tempo in ogni luogo, reward medio, barre piene e vuote |
| Verifica del Q-learning | L = 2 (3.564 stati), $\varepsilon = 0.1$, seed 0, policy evaluation sul modello vero |

Il reward massimo è 12 a passo, con tutte le barre piene. Lo score vale 0 per un gatto che agisce a caso e 100 per la policy ottima.

## 1. Il Q-learning impara?

**Primo tentativo, singoli episodi da 200 passi**

| Agente | L | Reward totale | Media a passo |
|---|---|---|---|
| Value iteration | 5 | 2220 | +11.1 |
| Q-learning, 500 mila passi | 5 | -28894 | -144.5 |
| Value iteration | 2 | -6740 | -33.7 |
| Q-learning, 3 milioni di passi | 2 | -5464 | -27.3 |

I valori con L diverso non si confrontano, perché cambia anche la tabella dei reward. A L = 2 il Q-learning sembra battere la policy ottima, ma sono due episodi singoli con eventi casuali diversi: in media non può farlo.

A L = 5 le coppie stato-azione sono 456.192, quindi 500 mila passi danno in media 1.1 visite ciascuna. L'addestramento insufficiente è la spiegazione più probabile del pessimo risultato.

**Verifica con lo score, L = 2, 3 milioni di passi**

| Misura | Valore |
|---|---|
| Visite medie per coppia | circa 105 |
| Stati mai visitati | 0.0% |
| **Score** | **87.4** |

L'algoritmo impara e colma l'87% del divario fra gatto casuale e ottimo.

## 2. Dove mettere la ciotola?

**Problema osservato:** il gatto ignorava la parte sinistra della casa.

**Ipotesi:** ciotola e termosifone, gli unici posti che ricaricano sazietà e calore, erano entrambi a destra. Spostando la ciotola a sinistra il gatto deve attraversare la casa.

```
originale      scambiata
C . W . R      C . W . R
. # . . #      . # . . #
. . # . T      . . # . T
D . . . T      D . . . T
G . . . F      F . . . G
```

| Luogo (calo 0.05) | Originale | Scambiata |
|---|---|---|
| corridoio | 44.7% | 34.1% |
| termosifone | 36.5% | 27.0% |
| ciotola | 8.4% | 8.3% |
| finestra | 7.0% | 9.7% |
| terrazzo | 3.3% | **0.2%** |
| cuccia | 0.1% | **10.7%** |
| divano | 0.1% | **10.0%** |
| giochi | 0.0% | 0.0% |
| Reward medio | 10.20 | 10.18 |
| Barre tutte a 4-5 | 74% | 74% |

**Ipotesi confermata**, con un effetto collaterale: il terrazzo, prima accanto alla ciotola, ora è fuori dal percorso. La difficoltà non cambia.

## 3. Quanto devono calare le barre?

Mappa scambiata.

| Misura | Calo 0.05 | Calo 0.1 |
|---|---|---|
| Reward medio | 10.10 | **3.08** |
| Barre tutte a 4-5 | 74% | **29%** |
| Almeno una barra a 0 | 0.2% | **4.0%** |
| ciotola | 8.3% | 12.9% |
| termosifone | 27.2% | 18.8% |
| terrazzo | 0.2% | 0.2% |
| giochi | 0.0% | 0.1% |

Con 0.1 il gatto è sotto pressione ma quasi sempre evita le barre vuote, quindi le sue decisioni contano. **Valore scelto: 0.1.**

L'attesa che un calo più rapido facesse usare anche terrazzo e giochi **non è stata confermata**.

## 4. Conta di più il luogo o la sua posizione?

**Ipotesi:** scambiando finestra e giochi, i giochi verrebbero usati perché vicini a cuccia e termosifone, e il terrazzo perderebbe un concorrente comodo. Calo 0.1.

| Luogo | Finestra in alto al centro (attuale) | Giochi in alto al centro |
|---|---|---|
| finestra | **11.9%** | 0.2% |
| giochi | 0.1% | **11.8%** |
| terrazzo | 0.2% | 0.1% |
| termosifone | 18.8% | 18.0% |
| ciotola | 12.9% | 12.9% |
| cuccia | 9.3% | 10.8% |
| divano | 9.0% | 9.3% |
| corridoio | 37.9% | 36.9% |
| Reward medio | **3.08** | 2.52 |
| Almeno una barra a 0 | 4.0% | 4.3% |

**Ipotesi confermata a metà.** I giochi vengono usati, il terrazzo no. Finestra e giochi danno lo stesso divertimento (+2) con costi diversi, eppure la cella in alto al centro è usata circa il 12% del tempo in entrambi i casi: decide la posizione.

## Configurazione scelta

Mappa scambiata con la finestra in alto al centro, calo delle barre 0.1, L = 5. Ha il reward medio più alto fra le due provate con calo 0.1.

## Limiti

- Ogni configurazione è stata misurata con **un solo seed**: le differenze piccole possono essere rumore. Serve ripetere con più seed e mostrare l'intervallo.
- La mappa scambiata con calo 0.05 ha dato 10.18 e poi 10.10. Con lo stesso codice e lo stesso seed dovevano essere **identici**: fra le due prove qualcosa in `environment.py` è probabilmente cambiato. Le tabelle 2 e 3 vanno rifatte con il codice definitivo.
- "Corridoio" comprende sia gli spostamenti sia il tempo in cui il gatto sta fermo.
- Il Q-learning è stato verificato solo a L = 2.

## Prossimi passi

- [ ] Provare il terrazzo con `p_cold_terrace = 0.1`, per capire se a frenarlo è il freddo o la distanza


- [ ] Rifare le tabelle 2-4 con il codice definitivo e almeno 5 seed
- [ ] Esperimenti sui parametri: terrazzo, penalità a barra vuota, presenza di Nicolas, $\gamma$
- [ ] Curva di apprendimento del Q-learning con $\varepsilon$ = 0, 0.1 e 0.3