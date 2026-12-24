"""Value iteration (AIMA Fig. 17.6), Q-learning (AIMA Fig. 22.8) e confronto fra policy."""

from array import array

import numpy as np


class Model:
    """
    Modello T, R in forma compatta, costruito una volta sola da `env.transitions`.

    Per ogni coppia (s, a) si salvano solo i successori possibili, uno di seguito
    all'altro: quelli della coppia k = s * n_actions + a iniziano in start[k].
    """

    def __init__(self, env):
        self.n_states = int(env.observation_space.n)
        self.n_actions = int(env.action_space.n)

        start, successors, probs = array("q"), array("i"), array("f")
        for s in range(self.n_states):
            for a in range(self.n_actions):
                start.append(len(successors))
                outcomes = env.transitions(s, a)
                successors.extend(outcomes.keys())
                probs.extend(outcomes.values())

        self.start = np.frombuffer(start, dtype=np.int64)
        self.successors = np.frombuffer(successors, dtype=np.int32)
        self.probs = np.frombuffer(probs, dtype=np.float32)

        # R dipende solo da s2, quindi il reward atteso di (s, a) è fisso
        rewards = np.array([env.reward(s2) for s2 in range(self.n_states)])
        self.expected_reward = self._expectation(rewards)

    def _expectation(self, values):
        """Somma su s2 di T(s, a, s2) * values[s2], per ogni (s, a)."""
        totals = np.add.reduceat(self.probs * values[self.successors], self.start)
        return totals.reshape(self.n_states, self.n_actions)

    def q_values(self, U, gamma):
        """Q(s, a) = somma su s2 di T(s, a, s2) * [R(s, a, s2) + gamma * U(s2)]."""
        return self.expected_reward + gamma * self._expectation(U)


def _iterate(update, n_states, gamma, epsilon):
    """Ripete U <- update(U) finché delta <= epsilon * (1 - gamma) / gamma."""
    if not 0 < gamma < 1:
        raise ValueError("gamma deve essere compreso fra 0 e 1, estremi esclusi")
    U = np.zeros(n_states)
    while True:
        U_new = update(U)
        delta = np.max(np.abs(U_new - U))
        U = U_new
        if delta <= epsilon * (1 - gamma) / gamma:
            return U


def value_iteration(model, gamma=0.95, epsilon=0.01):
    """Restituisce (U, policy), con policy[s] = azione migliore in s."""
    U = _iterate(
        lambda U: model.q_values(U, gamma).max(axis=1), model.n_states, gamma, epsilon
    )
    return U, model.q_values(U, gamma).argmax(axis=1)


def policy_evaluation(model, policy=None, gamma=0.95, epsilon=0.01):
    """Utilità di una policy nel modello vero; policy=None è il gatto che agisce a caso."""

    def update(U):
        Q = model.q_values(U, gamma)
        if policy is None:
            return Q.mean(axis=1)
        return Q[np.arange(model.n_states), policy]

    return _iterate(update, model.n_states, gamma, epsilon)


def score(U_policy, U_random, U_optimal, s0):
    """0 = come un gatto che agisce a caso, 100 = ottimo."""
    return 100 * (U_policy[s0] - U_random[s0]) / (U_optimal[s0] - U_random[s0])


class QLearningAgent:
    """
    Q-learning tabellare con esplorazione ε-greedy.

    Usa solo `reset()` e `step()`: non legge mai il modello.
    `train` si può chiamare più volte per continuare l'addestramento.
    """

    def __init__(self, env, gamma=0.95, epsilon=0.1, alpha_exponent=0.55, seed=None):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha_exponent = alpha_exponent
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        shape = (int(env.observation_space.n), int(env.action_space.n))
        self.Q = np.zeros(shape)
        self.N = np.zeros(shape, dtype=np.int64)
        self.state = None

    def act(self, s):
        """ε-greedy; a parità di valore sceglie a caso."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.Q.shape[1]))
        q = self.Q[s]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def train(self, steps):
        """Esegue `steps` passi nell'ambiente, ripartendo ogni volta da stati casuali."""
        for _ in range(steps):
            if self.state is None:
                # Il seed serve solo al primo reset, altrimenti gli episodi sarebbero uguali
                self.state, _ = self.env.reset(
                    seed=self.seed, options={"random_start": True}
                )
                self.seed = None

            s = self.state
            a = self.act(s)
            s2, r, terminated, truncated, _ = self.env.step(a)

            # terminated: non c'è futuro, il termine si azzera.
            # truncated: la simulazione si ferma ma il compito continua, il termine resta.
            future = 0.0 if terminated else self.Q[s2].max()

            self.N[s, a] += 1
            alpha = self.N[s, a] ** -self.alpha_exponent
            self.Q[s, a] += alpha * (r + self.gamma * future - self.Q[s, a])

            self.state = None if terminated or truncated else s2

    def policy(self):
        """Policy greedy rispetto alla Q-table."""
        return self.Q.argmax(axis=1)
