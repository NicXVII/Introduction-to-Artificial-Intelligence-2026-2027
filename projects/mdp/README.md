# CatWorld

Un gatto vive in una casa 5×5 e deve gestire fame, sonno, noia e freddo. Il terrazzo è il posto più divertente fra quelli sempre disponibili, ma fa prendere freddo; le coccole valgono ancora di più, ma solo quando Nicolas è in casa.

Il problema è modellato come Markov Decision Process e risolto in due modi:

- **value iteration**, che conosce il modello e calcola la policy ottima
- **Q-learning**, che non conosce il modello e impara provando

Progetto 4 di Introduction to Artificial Intelligence, Università di Trieste, 2026/2027.

## Il modello

### Stato

$$s = (\text{cella}, \text{sazietà}, \text{energia}, \text{divertimento}, \text{calore}, \text{Nicolas in casa})$$

Le quattro barre vanno da 0 (vuota, male) a 5 (piena, bene). Con 22 celle libere gli stati sono $22 \cdot 6^4 \cdot 2 = 57.024$.

### Mappa

```
C . W . R      C cuccia     R termosifone
. # . . #      W finestra   T terrazzo
. . # . T      D divano     G giochi
D . . . T      F ciotola    # muro
G . . . F
```

### Azioni

Un'azione nel posto sbagliato non ha effetto: il gatto perde solo un passo.

| Azione | Dove | Effetto |
|---|---|---|
| SU, GIÙ, SINISTRA, DESTRA | ovunque | 80% direzione scelta, 10% + 10% ai lati; contro un muro resta fermo |
| MANGIA | ciotola | sazietà +1 |
| DORMI | cuccia | energia +2 |
| DORMI | termosifone | energia +1, calore +1 |
| GIOCA | terrazzo | divertimento +3 |
| GIOCA | finestra | divertimento +2 |
| GIOCA | giochi | divertimento +2, energia -1; nessun effetto con energia 0 |
| COCCOLE | divano, con Nicolas in casa | divertimento +4 |

Le barre restano sempre fra 0 e 5.

### Eventi casuali

| Evento | Probabilità a ogni passo |
|---|---|
| sazietà, energia e divertimento calano di 1 (ognuna per conto suo, se l'azione non l'ha modificata) | 0.05 |
| calore -1 sul terrazzo | 0.4 |
| calore -1 alla finestra | 0.15 |
| calore -1 nel resto della casa (se l'azione non l'ha modificato) | 0.05 |
| Nicolas esce, se è in casa | 0.1 |
| Nicolas rientra, se è fuori | 0.1 |

### Reward

Il reward dipende dallo stato di arrivo $s'$ e somma un valore per ogni barra:

$$R(s,a,s') = \sum_{i=1}^{4} f(b'_i)$$

| Livello $b$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| $f(b)$ | -100 | -10 | -1 | +1 | +2 | +3 |

Peggiora gradualmente, così il gatto si accorge del pericolo prima che una barra sia vuota.

### Orizzonte

Il compito è continuo: non ci sono goal state né stati terminali. Il discount è $\gamma = 0.95$. Nelle simulazioni gli episodi vengono troncati dopo 200 passi.

## Installazione e uso

Serve Python 3.12 o successivo.

```bash
pip install gymnasium==1.3.0 numpy==2.5.3 pygame==2.6.1 matplotlib==3.11.2

python run.py            # animazione del gatto che segue la policy
python experiments.py    # esegue gli esperimenti e salva i grafici
```

## Struttura

| File | Contenuto |
|---|---|
| `environment.py` | `CatWorld`, ambiente Gymnasium con il modello e il disegno |
| `agents.py` | value iteration e Q-learning |
| `run.py` | demo animata |
| `experiments.py` | esperimenti e grafici |
| `test_model.py` | controlli sul modello |

## Esperimenti

| Domanda | Parametro | Previsione | Risultato |
|---|---|---|---|
| Quanto deve essere freddo il terrazzo perché smetta di uscire? | prob. di perdere calore | _da compilare_ | _da compilare_ |
| Con una penalità più alta diventa più prudente? | $f(0)$ | _da compilare_ | _da compilare_ |
| Aspetta Nicolas o si arrangia da solo? | prob. di rientro | _da compilare_ | _da compilare_ |
| Come si comporta un gatto miope? | $\gamma$ | _da compilare_ | _da compilare_ |
| Quanta esperienza serve al Q-learning per avvicinarsi all'ottimo? | $\varepsilon$, numero di passi | _da compilare_ | _da compilare_ |

## Conclusioni

_Da compilare._

## Riferimenti

- S. Russell, P. Norvig, *Artificial Intelligence: A Modern Approach*, 4ª ed.: Fig. 17.6 (value iteration), Fig. 22.8 (Q-learning)
- UC Berkeley CS 188, Fall 2026, Lecture 11: Reinforcement Learning II