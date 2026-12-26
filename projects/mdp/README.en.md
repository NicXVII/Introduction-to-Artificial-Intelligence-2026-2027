# CatWorld

I took my cat and put it in a 5×5 house. It has to manage hunger, sleep, boredom and cold. The terrace is the most fun of the places that are always available, but the cat gets cold there. Cuddles are worth even more, but they need me at home: I am Nicolas.

I modelled the problem as a Markov Decision Process and solved it in two ways:

- with **value iteration**, which knows the model and computes the optimal policy
- with **Q-learning**, which does not know the model and learns by trying

Project 4 of Introduction to Artificial Intelligence, University of Trieste, 2026/2027.

Nicolas Diminich

## The model

### State

$$s = (\text{cell}, \text{satiety}, \text{energy}, \text{fun}, \text{warmth}, \text{Nicolas at home})$$

The four bars go from 0 (empty, bad) to 5 (full, good). With 22 free cells there are $22 \cdot 6^4 \cdot 2 = 57{,}024$ states.

### Map

The letters are the ones used in the code; the Italian names shown in the animation are in parentheses.

```
C . W . R      C bed (cuccia)       R radiator (termosifone)
. # . . #      W window (finestra)  T terrace (terrazzo)
. . # . T      D sofa (divano)      G toys (giochi)
D . . . T      F bowl (ciotola)     # wall
F . . . G
```

In the first version the bowl and the toys were swapped, and the cat hardly ever used the left side of the house. I switched them and raised the decay of the bars from 0.05 to 0.1.

### Actions

An action in the wrong place has no effect: the cat just wastes a step. The names used in the animation are in parentheses.

| Action | Where | Effect |
|---|---|---|
| UP, DOWN, LEFT, RIGHT (SU, GIÙ, SINISTRA, DESTRA) | anywhere | 80% chosen direction, 10% + 10% to the sides; stays put against a wall |
| EAT (MANGIA) | bowl | satiety +1 |
| SLEEP (DORMI) | bed | energy +2 |
| SLEEP (DORMI) | radiator | energy +1, warmth +1 |
| PLAY (GIOCA) | terrace | fun +3 |
| PLAY (GIOCA) | window | fun +2 |
| PLAY (GIOCA) | toys | fun +2, energy -1; no effect with energy 0 |
| CUDDLE (COCCOLE) | sofa, with Nicolas at home | fun +4 |

The bars always stay between 0 and 5.

### Random events

Without these events the bars would always stay full and the cat would have nothing to do.

| Event | Probability at each step |
|---|---|
| satiety, energy and fun drop by 1 (each independently, if the action did not change it) | 0.1 |
| warmth -1 on the terrace | 0.4 |
| warmth -1 at the window | 0.15 |
| warmth -1 in the rest of the house (if the action did not change it) | 0.1 |
| Nicolas leaves, if at home | 0.1 |
| Nicolas comes back, if out | 0.1 |

### Reward

The reward depends on the arrival state $s'$ and adds up one value per bar:

$$R(s,a,s') = \sum_{i=1}^{4} f(b'_i)$$

| Level $b$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| $f(b)$ | -100 | -10 | -1 | +1 | +2 | +3 |

I chose values that get worse gradually, so the cat notices the danger before a bar is empty.

### Horizon

The task is continuing: there are no goal states or terminal states, the cat just has to keep feeling well. I use $\gamma = 0.95$. I truncate episodes after 200 steps in the demos, and after 20,000 in the experiment measurements.

## Installation and usage

Requires Python 3.12 or later.

```bash
pip install gymnasium==1.3.0 numpy==2.5.3 pygame==2.6.1

python test_model.py     # checks on the model
python run.py            # animation of the cat following the policy
python run.py --small    # short bars (L = 2), starts almost immediately
python run.py --agent q  # policy learned with Q-learning
python experiments.py    # measurements for the experiments
```

## Structure

| File | Contents |
|---|---|
| `environment.py` | `CatWorld`, Gymnasium environment with the model and the drawing |
| `agents.py` | value iteration and Q-learning |
| `run.py` | animated demo |
| `experiments.py` | measurements for the experiments |
| `test_model.py` | checks on the model |

## Experiments

For every experiment except the terrace, I wrote down what I expected **before** running the code. Below it is what actually happened, even when I was wrong.

Unless stated otherwise: optimal policy from value iteration, $\gamma = 0.95$, mean over 5 seeds of 20,000 steps each.

| Question | Parameter | Prediction | Result |
|---|---|---|---|
| When does it stop going out on the terrace? | `p_cold_terrace`, `fun_terrace` | none | always below 1% |
| Does it wait for Nicolas or manage on its own? | `p_return` | decreases | increases: from 6.3% to 10.1% with Nicolas out |
| How does a myopic cat behave? | $\gamma$ | less window and radiator, lower reward | window and reward yes; radiator the opposite |
| How much experience does Q-learning need? | $\varepsilon$, number of steps | 0.1 the best | steps matter; 0.3 slightly better at 1,000,000 |

### Terrace

**What I expected:** I had not written a prediction here.

**What happened:**

The cat snubs the terrace: it stays below 1% of the time in every run. I tried raising the fun from 3 to 5 and nothing changed. Lowering the probability of getting cold from 0.4 to 0.1 takes it from 0.2% to 0.9%, which is still very little. It may be the distance, or the fact that the window is already fun enough: with these runs I cannot tell the two apart.

| `p_cold_terrace` | `fun_terrace` = 3 | 4 | 5 |
|---|---|---|---|
| 0.4 | 0.2% | 0.2% | 0.2% |
| 0.1 | 0.9% | 0.9% | 0.9% |

### Nicolas's presence

**What I expected:** if the cat waits for me and I come back more often, the time on the sofa while I am out decreases. I wrote this after a first measurement that did not separate the two cases.

**What happened:** the opposite, the percentage increases. If I come back soon, waiting for me pays off more.

Percentage of steps on the sofa, separating Nicolas out and at home (20 seeds of 20,000 steps, mean ± 2 standard errors).

| `p_return` | Nicolas out | Nicolas at home |
|---|---|---|
| 0.0 | 6.32% ± 0.08 | - |
| 0.02 | 6.84% ± 0.08 | 10.33% ± 0.25 |
| 0.1 | 7.63% ± 0.12 | 10.83% ± 0.16 |
| 0.3 | 9.41% ± 0.24 | 10.92% ± 0.11 |
| 0.5 | 10.08% ± 0.21 | 10.92% ± 0.12 |

With `p_return` = 0 I never come back, so waiting for me is pointless: that 6.32% is the cat crossing the sofa on its way to the bowl. I interpret everything above it as waiting, and it reaches 10.08%. When I am at home, instead, from `p_return` = 0.1 onwards the percentage stays almost the same (from 10.83% to 10.92%).

At first I was counting passing through, waiting and cuddles together, and the result made no sense. I had to separate the two cases and add the run with `p_return` = 0.

### The myopic cat

**What I expected:** my first idea was that it would use the places closest to the starting point, or the ones with the most compatible rewards close to each other. Then I made it more precise: less time at the window and radiator, rarely in the top right, lower mean reward.

**What happened** ($\gamma$ from 0.95 to 0.5):

| Prediction | Data | Outcome |
|---|---|---|
| Less time at the window | 12.04% → 8.06% | confirmed |
| Less time at the radiator | 17.88% → 38.65% | refuted |
| Rarely in the top right | the radiator is there | refuted |
| Lower mean reward | 3.38 → -20.37 | confirmed |

Two out of four. I was also wrong about the starting point, which does not matter: $\gamma$ discounts from wherever the cat is at that moment.

Results as $\gamma$ varies (10 seeds of 20,000 steps, mean ± 2 standard errors). The first four columns are percentages of steps; the reward is the mean per step, undiscounted.

| $\gamma$ | Radiator | Bowl | Window | Satiety at 0 | Reward |
|---|---|---|---|---|---|
| 0.5 | 38.65 ± 0.78 | 16.28 ± 0.45 | 8.06 ± 0.08 | 17.75 ± 0.69 | -20.37 ± 0.68 |
| 0.8 | 21.27 ± 0.41 | 13.09 ± 0.14 | 11.18 ± 0.12 | 2.27 ± 0.28 | 2.04 ± 0.50 |
| 0.95 | 17.88 ± 0.37 | 12.88 ± 0.16 | 12.04 ± 0.09 | 1.75 ± 0.16 | 3.38 ± 0.30 |
| 0.99 | 16.96 ± 0.22 | 13.09 ± 0.07 | 11.87 ± 0.13 | 1.91 ± 0.27 | 3.23 ± 0.26 |

I got the radiator wrong because I was only looking at the distance. There, a single action refills two bars, energy and warmth, and it is the only place where the cat warms up. With $\gamma = 0.5$ it spends 38.65% of the time there, against 17.88% with $\gamma = 0.95$.

Future hunger, on the other hand, matters little to it. The bowl is 8 steps from the radiator, and a penalty of $-100$ seen from there weighs about $0.39$ with $\gamma = 0.5$ and $66$ with $\gamma = 0.95$. The result: satiety at 0 for 17.75% of the time (against 1.75%) and mean reward from 3.38 down to -20.37.

Yet it spends more time at the bowl, not less (16.28% against 12.88%). Maybe it goes there too late, but I have not verified this.

With $\gamma = 0.8$ the reward is lower than with 0.95. Between 0.95 and 0.99 the intervals overlap, so I cannot say which is better.

### Q-learning and exploration

**What I expected:** $\varepsilon = 0.1$ the best, 0.3 perhaps too high. With $\varepsilon = 0$ I thought the cat would follow only what it already knows, without ever deviating.

**What happened:** I used short bars ($L = 2$, 3,564 states) to keep running times reasonable. The table shows the score, mean ± 2 standard errors over 5 seeds. 0 = random actions, 100 = optimal policy.

| Steps | $\varepsilon = 0$ | $\varepsilon = 0.1$ | $\varepsilon = 0.3$ |
|---|---|---|---|
| 100,000 | 23.7 ± 1.6 | 24.1 ± 2.3 | 25.3 ± 1.2 |
| 300,000 | 39.2 ± 2.7 | 41.0 ± 1.3 | 40.7 ± 1.9 |
| 1,000,000 | 57.7 ± 2.6 | 59.0 ± 1.0 | 61.2 ± 1.0 |

The number of steps matters much more than $\varepsilon$. My prediction about 0.1 is not confirmed: up to 300,000 steps the three values are indistinguishable, and at 1,000,000 0.3 has only a small advantage. Even there the score is still far from 100.

With $\varepsilon = 0$ the cat learns anyway. One possible explanation is *optimistic initialization*: the Q-table starts at 0 and the reward is often negative, so an action never tried looks better than one that has already disappointed, and the cat tries it. Starting from random states also helps. I have not verified how much each of the two matters.

## Conclusions

- The terrace does not win the cat over: more fun changes nothing, less cold helps a little.
- The cat takes into account how often I come back: the more likely I am to return, the more it waits for me on the sofa.
- A myopic cat ($\gamma = 0.5$) settles at the radiator, is often left with an empty stomach and gets a much lower reward.
- For Q-learning, in this environment, experience matters much more than $\varepsilon$.

The results hold for this map and these parameters. That the cat waits for me is something I infer from the extra time on the sofa compared with just passing through; I do not measure it directly.

## References

- S. Russell, P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed.: Fig. 17.6 (value iteration), Fig. 22.8 (Q-learning)
- UC Berkeley CS 188, Fall 2026, Lecture 11: Reinforcement Learning II
