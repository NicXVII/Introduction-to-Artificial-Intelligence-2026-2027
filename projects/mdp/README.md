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
F . . . G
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
| sazietà, energia e divertimento calano di 1 (ognuna per conto suo, se l'azione non l'ha modificata) | 0.1 |
| calore -1 sul terrazzo | 0.4 |
| calore -1 alla finestra | 0.15 |
| calore -1 nel resto della casa (se l'azione non l'ha modificato) | 0.1 |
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

Il compito è continuo: non ci sono goal state né stati terminali. Il discount è $\gamma = 0.95$. Nelle demo gli episodi vengono troncati dopo 200 passi, nelle misure degli esperimenti dopo 20.000.

## Installazione e uso

Serve Python 3.12 o successivo.

```bash
pip install gymnasium==1.3.0 numpy==2.5.3 pygame==2.6.1

python test_model.py     # controlli sul modello
python run.py            # animazione del gatto che segue la policy
python run.py --small    # barre corte (L = 2), parte quasi subito
python run.py --agent q  # policy imparata con Q-learning
python experiments.py    # misure per gli esperimenti
```

## Struttura

| File | Contenuto |
|---|---|
| `environment.py` | `CatWorld`, ambiente Gymnasium con il modello e il disegno |
| `agents.py` | value iteration e Q-learning |
| `run.py` | demo animata |
| `experiments.py` | misure per gli esperimenti |
| `test_model.py` | controlli sul modello |

## Esperimenti

Per ogni esperimento riportiamo la previsione fatta **prima** di lanciare il codice, poi quello che è successo davvero.

Salvo dove indicato: policy ottima da value iteration, $\gamma = 0.95$, media su 5 seed da 20.000 passi ciascuno.

| Domanda | Parametro | Previsione | Risultato |
|---|---|---|---|
| Quando smette di uscire sul terrazzo? | `p_cold_terrace`, `fun_terrace` | _non registrata_ | sempre sotto l'1% |
| Con una penalità più alta diventa più prudente? | $f(0)$ | _da compilare_ | _da compilare_ |
| Aspetta Nicolas o si arrangia da solo? | `p_return` | diminuisce | cresce: da 6.3% a 10.1% con Nicolas fuori |
| Come si comporta un gatto miope? | $\gamma$ | meno finestra e termosifone, reward più basso | finestra e reward sì; termosifone il contrario |
| Quanta esperienza serve al Q-learning? | $\varepsilon$, numero di passi | 0.1 il migliore | contano i passi; 0.3 di poco meglio a 1.000.000 |

### Terrazzo

**Previsione:** non registrata.

**Cosa è successo:**

In questa mappa il terrazzo resta sotto l'1% in tutte le prove. A parità di freddo, aumentare `fun_terrace` da 3 a 5 non cambia l'utilizzo. A parità di premio, ridurre `p_cold_terrace` da 0.4 a 0.1 lo porta da 0.2% a 0.9%. Non abbiamo prove per distinguere l'effetto della distanza da quello della finestra.

| `p_cold_terrace` | `fun_terrace` = 3 | 4 | 5 |
|---|---|---|---|
| 0.4 | 0.2% | 0.2% | 0.2% |
| 0.1 | 0.9% | 0.9% | 0.9% |

### Presenza di Nicolas

**Previsione:** «se il gatto aspetta e Nicolas torna più spesso, la percentuale con Nicolas fuori diminuirà». Fatta dopo una prima misura che non separava i due casi.

**Cosa è successo:** smentita, la percentuale aumenta. Aspettare conviene di più quando Nicolas torna presto.

Percentuale di passi sul divano, separando Nicolas fuori e in casa (20 seed da 20.000 passi, media ± 2 errori standard).

| `p_return` | Nicolas fuori | Nicolas in casa |
|---|---|---|
| 0.0 | 6.32% ± 0.08 | - |
| 0.02 | 6.84% ± 0.08 | 10.33% ± 0.25 |
| 0.1 | 7.63% ± 0.12 | 10.83% ± 0.16 |
| 0.3 | 9.41% ± 0.24 | 10.92% ± 0.11 |
| 0.5 | 10.08% ± 0.21 | 10.92% ± 0.12 |

Con `p_return` = 0 Nicolas non rientra, quindi il 6.32% è il solo passaggio verso la ciotola. Con Nicolas fuori la percentuale cresce fino al 10.08%: il gatto lo aspetta di più quando torna prima. Con Nicolas in casa, da `p_return` = 0.1 la percentuale resta quasi invariata (da 10.83% a 10.92%).

La prima misura contava insieme passaggio, attesa e coccole: per distinguerli è servito separare i due casi e aggiungere il controllo con `p_return` = 0.

### Il gatto miope

**Previsione:** prima idea, «userà i posti più vicini al punto di partenza, oppure quelli con più reward compatibili vicini fra loro». Poi precisata: meno tempo a finestra e termosifone, difficilmente andrà in alto a destra, reward medio più basso.

**Cosa è successo** ($\gamma$ da 0.95 a 0.5):

| Previsione | Dati | Esito |
|---|---|---|
| Meno tempo alla finestra | 12.04% → 8.06% | confermata |
| Meno tempo al termosifone | 17.88% → 38.65% | smentita |
| Difficilmente in alto a destra | lì c'è il termosifone | smentita |
| Reward medio più basso | 3.38 → -20.37 | confermata |

Il punto di partenza non conta: $\gamma$ sconta a partire dallo stato in cui il gatto si trova a ogni passo.

Variando $\gamma$ (10 seed da 20.000 passi, media ± 2 errori standard). Le prime quattro colonne sono percentuali di passi; il reward è la media per passo, non scontata.

| $\gamma$ | Termosifone | Ciotola | Finestra | Sazietà a 0 | Reward |
|---|---|---|---|---|---|
| 0.5 | 38.65 ± 0.78 | 16.28 ± 0.45 | 8.06 ± 0.08 | 17.75 ± 0.69 | -20.37 ± 0.68 |
| 0.8 | 21.27 ± 0.41 | 13.09 ± 0.14 | 11.18 ± 0.12 | 2.27 ± 0.28 | 2.04 ± 0.50 |
| 0.95 | 17.88 ± 0.37 | 12.88 ± 0.16 | 12.04 ± 0.09 | 1.75 ± 0.16 | 3.38 ± 0.30 |
| 0.99 | 16.96 ± 0.22 | 13.09 ± 0.07 | 11.87 ± 0.13 | 1.91 ± 0.27 | 3.23 ± 0.26 |

Con $\gamma = 0.5$ il gatto passa il 38.65% del tempo al termosifone, contro il 17.88% con $\gamma = 0.95$: lì una sola azione ricarica due barre, energia e calore, ed è l'unica fonte di calore. Dal termosifone la ciotola dista 8 passi, e una penalità di $-100$ vista da lì pesa circa $0.39$ con $\gamma = 0.5$ e $66$ con $\gamma = 0.95$. La sazietà resta a 0 per il 17.75% del tempo (contro l'1.75%) e il reward medio scende da 3.38 a -20.37.

Il tempo alla ciotola però non diminuisce (16.28% contro 12.88%), quindi il gatto miope ci va ancora. Un'interpretazione possibile è che ci vada troppo tardi; non l'abbiamo verificato.

Il reward con $\gamma = 0.8$ è più basso che con 0.95. Fra 0.95 e 0.99 gli intervalli si sovrappongono, quindi non possiamo dire quale sia migliore.

### Q-learning ed esplorazione

**Previsione:** $\varepsilon = 0.1$ dovrebbe essere il migliore, 0.3 forse è troppo alto; con $\varepsilon = 0$ il gatto seguirebbe solo ciò che già conosce, senza deviare.

**Cosa è successo:** score con barre corte ($L = 2$, 3.564 stati), media ± 2 errori standard su 5 seed. 0 = azioni a caso, 100 = policy ottima.

| Passi | $\varepsilon = 0$ | $\varepsilon = 0.1$ | $\varepsilon = 0.3$ |
|---|---|---|---|
| 100.000 | 23.7 ± 1.6 | 24.1 ± 2.3 | 25.3 ± 1.2 |
| 300.000 | 39.2 ± 2.7 | 41.0 ± 1.3 | 40.7 ± 1.9 |
| 1.000.000 | 57.7 ± 2.6 | 59.0 ± 1.0 | 61.2 ± 1.0 |

Il numero di passi conta molto più di $\varepsilon$. La previsione su $\varepsilon = 0.1$ non è confermata: fino a 300.000 passi i tre valori sono indistinguibili, e a 1.000.000 il valore 0.3 ha solo un piccolo vantaggio. A 1.000.000 di passi lo score è ancora lontano da 100.

Anche con $\varepsilon = 0$ il gatto impara. Una spiegazione coerente con i dati è l'*optimistic initialization*: la Q-table parte da 0 e il reward è spesso negativo, quindi le azioni mai provate sembrano migliori di quelle deludenti. Aiutano anche le partenze da stati casuali. Non abbiamo verificato quanto pesi ciascuna delle due cose.

## Conclusioni

Conclusioni provvisorie, basate sui quattro esperimenti svolti.

- Il terrazzo resta marginale: un premio più alto non ne cambia l'uso e un freddo meno probabile lo aumenta di poco, restando sotto l'1%.
- Il gatto tiene conto di quanto spesso torna Nicolas: più il rientro è probabile, più resta sul divano mentre lui è fuori.
- Un gatto miope ($\gamma = 0.5$) si concentra sul termosifone, resta molto più spesso a stomaco vuoto e ottiene un reward molto più basso.
- Per il Q-learning, in questo ambiente, la quantità di esperienza conta molto più di $\varepsilon$.

Limiti: i risultati valgono per questa mappa e questi parametri; l'attesa è dedotta dall'eccesso rispetto al solo passaggio, non osservata direttamente.

## Riferimenti

- S. Russell, P. Norvig, *Artificial Intelligence: A Modern Approach*, 4ª ed.: Fig. 17.6 (value iteration), Fig. 22.8 (Q-learning)
- UC Berkeley CS 188, Fall 2026, Lecture 11: Reinforcement Learning II