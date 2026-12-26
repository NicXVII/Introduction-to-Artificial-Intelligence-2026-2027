"""Esperimenti di CatWorld.

Uso:
    python experiments.py                  # tutti
    python experiments.py terrazzo gamma   # solo quelli scelti

Nomi: terrazzo, nicolas, gamma, qlearning.
"""

import sys
from collections import Counter
from statistics import mean, stdev

import environment
from agents import Model, QLearningAgent, policy_evaluation, score, value_iteration


def errore(v):
    """Due errori standard della media."""
    return 2 * stdev(v) / len(v) ** 0.5


# --- misure ------------------------------------------------------------------

def misura(env, seeds, passi=20_000):
    """Per ogni seed: % di passi in ogni tipo di cella e reward medio."""
    _, policy = value_iteration(Model(env))
    results = []
    for seed in seeds:
        s, _ = env.reset(seed=seed)
        luoghi, totale = Counter(), 0.0
        for _ in range(passi):
            s, r, *_ = env.step(policy[s])
            cella = env.decode(s)[0]
            luoghi[env.cell_type[cella]] += 1
            totale += r
        quote = {k: 100 * n / passi for k, n in luoghi.items()}
        results.append((quote, totale / passi))
    return results


def misura_divano(env, seeds, passi=20_000):
    """% di passi sul divano, separando Nicolas fuori (False) e in casa (True)."""
    _, policy = value_iteration(Model(env))
    risultati = []
    for seed in seeds:
        s, _ = env.reset(seed=seed)
        tempo, divano = Counter(), Counter()
        for _ in range(passi):
            s, *_ = env.step(policy[s])
            cella, *_, nicolas = env.decode(s)
            casa = bool(nicolas)
            tempo[casa] += 1
            if env.cell_type[cella] == "D":
                divano[casa] += 1
        risultati.append({c: 100 * divano[c] / tempo[c] for c in tempo})
    return risultati


def misura_gamma(env, gamma, seeds, passi=20_000):
    """Luoghi, sazietà a zero e reward con la policy ottima per quel gamma."""
    _, policy = value_iteration(Model(env), gamma=gamma)
    risultati = []
    for seed in seeds:
        s, _ = env.reset(seed=seed)
        conta, totale = Counter(), 0.0
        for _ in range(passi):
            s, r, *_ = env.step(policy[s])
            cella, cibo, *_ = env.decode(s)
            conta[env.cell_type[cella]] += 1
            conta["senza_cibo"] += cibo == 0
            totale += r
        riga = {k: 100 * n / passi for k, n in conta.items()}
        riga["reward"] = totale / passi
        risultati.append(riga)
    return risultati


# --- esperimenti -------------------------------------------------------------

def terrazzo():
    for freddo in (0.4, 0.1):
        for fun in (3, 4, 5):
            env = environment.CatWorld(max_steps=20_000,
                                       p_cold_terrace=freddo, fun_terrace=fun)
            t = [quote.get("T", 0) for quote, _ in misura(env, seeds=range(5))]
            print(f"p_cold_terrace={freddo} fun_terrace={fun}: T {mean(t):.1f}% "
                  f"(min {min(t):.1f}, max {max(t):.1f})", flush=True)


def nicolas():
    for ritorno in (0.0, 0.02, 0.1, 0.3, 0.5):
        env = environment.CatWorld(max_steps=20_000, p_return=ritorno)
        risultati = misura_divano(env, seeds=range(20))
        riga = f"p_return={ritorno}:"
        for casa, nome in ((False, "fuori"), (True, "in casa")):
            if ritorno == 0 and casa:
                continue  # Nicolas non rientra mai
            v = [r[casa] for r in risultati]
            riga += f"  {nome} {mean(v):.2f}% ± {errore(v):.2f}"
        print(riga, flush=True)


def gamma():
    for g in (0.5, 0.8, 0.95, 0.99):
        env = environment.CatWorld(max_steps=20_000)
        risultati = misura_gamma(env, g, seeds=range(10))
        print(f"\ngamma={g}")
        for k in ("F", "D", "C", "G", "W", "R", "T", "senza_cibo", "reward"):
            v = [r.get(k, 0) for r in risultati]
            print(f"  {k:10} {mean(v):6.2f} ± {errore(v):.2f}", flush=True)


def qlearning():
    piccolo = (-100, -10, 3)  # L = 2
    env = environment.CatWorld(level_reward=piccolo)
    model = Model(env)
    U_opt, _ = value_iteration(model)
    U_caso = policy_evaluation(model)
    s0 = env.start_state

    for eps in (0.0, 0.1, 0.3):
        punti = {}
        for seed in range(5):
            agente = QLearningAgent(environment.CatWorld(level_reward=piccolo),
                                    epsilon=eps, seed=seed)
            fatti = 0
            for passi in (100_000, 300_000, 1_000_000):
                agente.train(passi - fatti)  # continua dallo stesso agente
                fatti = passi
                U = policy_evaluation(model, agente.policy())
                punti.setdefault(passi, []).append(score(U, U_caso, U_opt, s0))
            print(f"  fatto eps={eps} seed={seed}", flush=True)
        for passi, v in punti.items():
            print(f"eps={eps} passi={passi:>9}: {mean(v):6.1f} ± {errore(v):.1f}")


ESPERIMENTI = {"terrazzo": terrazzo, "nicolas": nicolas,
               "gamma": gamma, "qlearning": qlearning}

if __name__ == "__main__":
    for nome in sys.argv[1:] or ESPERIMENTI:
        print(f"\n=== {nome} ===", flush=True)
        ESPERIMENTI[nome]()