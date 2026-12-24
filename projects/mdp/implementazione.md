# CatWorld: guida all'implementazione

Le regole del gioco sono nel `README.md`. Qui c'è come costruirlo, in che ordine e come accorgersi degli errori.

## 1. Decisioni da confermare

Questi valori non li abbiamo ancora discussi, o sono solo proposte. Confermali o cambiali prima di scrivere codice.

| Punto | Proposta | Perché |
|---|---|---|
| Mappa | quella del README | terrazzo vicino alla ciotola, termosifone lontano: scaldarsi costa passi |
| DORMI in cuccia o al termosifone | energia +2 / energia +1 e calore +1 | con lo stesso +1 di energia, il termosifone batterebbe sempre la cuccia |
| Calo delle barre a ogni passo | 0.05 | troppo alto: il gatto vive incollato alla ciotola; troppo basso: barre sempre piene e gatto fermo |
| Calore nel resto della casa | cala con `p_decay`, come le altre barre | altrimenti, se il gatto non esce, resta sempre pieno; si recupera solo al termosifone |
| Quando si perde calore | conta la cella in cui il gatto si trova **dopo** l'azione | vale anche se sul terrazzo cammina o sta fermo |
| Nicolas entra / esce | 0.1 / 0.1 | in media sta 10 passi in casa e 10 fuori |
| Finestra | calore -1 con prob. 0.15 | meno fredda del terrazzo, altrimenti sarebbe inutile |
| Livelli intermedi di $f$ | -10, -1, +1, +2, +3 | rispettano l'ordine che hai scelto |

## 2. Parametri, non numeri sparsi

Metti tutto nel costruttore di `CatWorld`, perché ogni esperimento cambia uno di questi valori.

| Parametro | Default |
|---|---|
| `level_reward` | `[-100, -10, -1, 1, 2, 3]` |
| `slip` | 0.2 |
| `p_decay` | 0.05 |
| `p_cold_terrace`, `p_cold_window` | 0.4, 0.15 |
| `p_return`, `p_leave` | 0.1, 0.1 |
| `max_steps` | 200 |

Il livello massimo si ricava da solo: `L = len(level_reward) - 1`. Per sviluppare in fretta usa `[-100, -10, 3]`, cioè `L = 2` e 3.564 stati. Serve **solo a trovare i bug**: con barre così corte +2, +3 e +4 diventano quasi uguali, quindi il comportamento del gatto non è significativo.

## 3. `environment.py`

### Stati come numeri interi

Gymnasium e la Q-table vogliono un indice. Con $n = L + 1$ livelli:

$$i = ((((\text{cella} \cdot n + \text{saz}) \cdot n + \text{en}) \cdot n + \text{div}) \cdot n + \text{cal}) \cdot 2 + \text{nicolas}$$

Scrivi `encode(tupla)` e `decode(indice)`: ti serviranno ovunque.

### Metodi

| Metodo | Cosa fa |
|---|---|
| `transitions(s, a)` | restituisce **tutti** gli $s'$ possibili con la loro probabilità |
| `reward(s2)` | somma $f(b)$ sulle quattro barre |
| `reset(seed, options)` | stato iniziale; con `options={"random_start": True}` parte da uno stato a caso |
| `step(a)` | estrae un esito da `transitions` e restituisce `obs, reward, terminated, truncated, info` |
| `render()` | disegno pygame |

`step()` deve **campionare da `transitions()`**, non riscrivere le regole. Se le regole esistono in due posti, prima o poi divergono, e value iteration e Q-learning risolvono due problemi diversi.

### Ordine dentro `transitions`

1. Effetto dell'azione. Per i movimenti sono fino a 3 esiti.
2. Calore, in base alla cella di arrivo: una sola probabilità (0.4 terrazzo, 0.15 finestra, `p_decay` altrove), non si sommano.
3. Calo casuale di sazietà, energia e divertimento, se l'azione non le ha modificate.
4. Nicolas entra o esce.
5. Taglio dei valori fra 0 e $L$.

Gli eventi sono **indipendenti**: le probabilità si moltiplicano. Se due combinazioni portano allo stesso $s'$, si sommano (un dizionario `{s2: prob}` lo fa in modo naturale). Per COCCOLE conta se Nicolas è in casa **prima** dell'azione.

## 4. `test_model.py`: prima degli agenti

Un errore qui si vede solo come "il gatto fa cose strane" molto più avanti.

1. Per ogni $(s,a)$ le probabilità sommano a 1.
2. `decode(encode(x)) == x` per tutti gli stati.
3. `check_env` di Gymnasium non segnala errori.
4. **Il caso calcolato a mano.** Gatto sul terrazzo, sazietà 3, energia 3, divertimento 1, calore 1, azione GIOCA. Metti a zero `p_decay`, `p_return` e `p_leave`: devono restare esattamente due $s'$. Confronta probabilità, reward e reward atteso con i tuoi conti.
5. Bordi: GIOCA ai giochi con energia 0; COCCOLE con Nicolas fuori; MANGIA lontano dalla ciotola.
6. Ripeti `step()` molte volte dallo stesso stato: le frequenze devono avvicinarsi a `transitions()`.

## 5. `agents.py`

### Value iteration (AIMA Fig. 17.6)

$$U_{k+1}(s) = \max_a \sum_{s'} T(s,a,s')\,[R(s,a,s') + \gamma\, U_k(s')]$$

- Fermati quando $\delta \le \epsilon(1-\gamma)/\gamma$, come nello pseudocodice. Le slide chiamano $V$ ciò che AIMA chiama $U$.
- Costruisci $T$ **una volta sola**, prima del ciclo.
- Con `L = 5` i cicli `for` in Python puro sono troppo lenti: usa array numpy.
- Non creare la matrice completa stati × azioni × stati: con 57.024 stati non entra in memoria. Per ogni $(s,a)$ salva solo i successori possibili, che sono al massimo 96. Usa `float32` e `int32`: circa 350 MB in totale.

### Q-learning (AIMA Fig. 22.8, con esplorazione ε-greedy)

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,[r + \gamma \max_{a'} Q(s',a') - Q(s,a)]$$

- Può usare **solo** `reset()` e `step()`. Se legge `transitions()`, non è più Q-learning.
- $\alpha$ deve calare con le visite: conta $N(s,a)$ e usa per esempio $\alpha = N(s,a)^{-0.55}$.
- Durante l'addestramento parti da stati casuali, altrimenti molti stati non vengono mai visitati.
- Domanda da risolvere prima di scriverlo: quando un episodio si ferma per `truncated`, il termine $\gamma \max Q(s',a')$ va tenuto o azzerato? E per `terminated`?

### Confrontare le policy

Valuta ogni policy nel modello vero (policy evaluation) e usa un punteggio che si legge da solo:

$$\text{punteggio} = 100 \cdot \frac{U^{\pi}(s_0) - U^{\text{caso}}(s_0)}{U^{*}(s_0) - U^{\text{caso}}(s_0)}$$

0 significa come un gatto che agisce a caso, 100 significa ottimo.

## 6. `experiments.py`

Per ogni esperimento cambia **un solo parametro** e scrivi la previsione **prima** di lanciarlo.

| Esperimento | Valori da provare | Cosa misurare |
|---|---|---|
| Terrazzo | `p_cold_terrace` da 0 a 0.9 | % di tempo sul terrazzo |
| Prudenza | $f(0)$ da -10 a -200 | % di passi con almeno una barra a 0 |
| Presenza | `p_return` da 0.02 a 0.5 | % di tempo sul divano, anche con Nicolas fuori |
| Miopia | $\gamma$ = 0.5, 0.8, 0.95, 0.99 | % di tempo in ogni luogo |
| Q-learning | $\varepsilon$ = 0, 0.1, 0.3 | punteggio rispetto ai passi di addestramento |

- Per il Q-learning usa almeno 5 seed e mostra media e intervallo: un solo seed può ingannare.
- Se con `L = 5` è troppo lento, fai il confronto a `L = 2` e scrivilo nella relazione.
- **Prima di tutto**, controlla che il gatto ottimo visiti davvero i vari luoghi. Se ne ignora uno, il grafico relativo sarà piatto: in quel caso cambia la mappa o i valori.

## 7. Ordine di lavoro

- [ ] Confermare le decisioni della sezione 1
- [ ] `encode`, `decode`, `transitions`, `reward`
- [ ] Test 1-5 con `L = 2`
- [ ] `reset` e `step`, poi test 6
- [ ] Value iteration con `L = 2`; controllare che la policy abbia senso
- [ ] Passare a `L = 5` e verificare che tutti i luoghi vengano usati
- [ ] Grafica pygame e `run.py`
- [ ] Q-learning, prima con `L = 2`
- [ ] Previsioni, esperimenti, grafici
- [ ] Completare risultati e conclusioni nel README