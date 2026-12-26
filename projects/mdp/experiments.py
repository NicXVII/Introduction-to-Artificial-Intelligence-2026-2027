import environment
from agents import Model, value_iteration
from collections import Counter
from statistics import mean, stdev

def misura(env, seeds, passi=20_000):
    _, policy = value_iteration(Model(env))
    results = []
    for seed in seeds:
        s, _ = env.reset(seed=seed)
        luoghi, totale = Counter(), 0.0
        for _ in range(passi):
            s, r, terminated, truncated, _ = env.step(policy[s])
            cella = env.decode(s)[0]       # dallo stato s: guarda env.decode
            luoghi[env.cell_type[cella]] += 1   # il tipo della cella: guarda env.cell_type
            totale += r
        
        quote = {k: 100 * n / passi for k, n in luoghi.items()}
        results.append((quote, totale / passi))
    return results

def misura_divano(env, seeds, passi=20_000):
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


env = environment.CatWorld(max_steps=20_000)
"""for ritorno in (0.02, 0.1, 0.3, 0.5):
    env = environment.CatWorld(max_steps=20_000, p_return=ritorno)
    risultati = misura(env, seeds=range(5))
    d = [quote.get("D", 0) for quote, _ in risultati]
    print(f"p_return={ritorno}: divano {sum(d) / len(d):.1f}% "
          f"(min {min(d):.1f}, max {max(d):.1f})")"""
          
          
"""for ritorno in (0.0, 0.02, 0.1, 0.3, 0.5):
    env = environment.CatWorld(max_steps=20_000, p_return=ritorno)
    risultati = misura_divano(env, seeds=range(20))
    riga = f"p_return={ritorno}:"
    for casa, nome in ((False, "fuori"), (True, "in casa")):
        if ritorno == 0 and casa:
            continue  # Nicolas non rientra mai
        v = [r[casa] for r in risultati]
        errore = 2 * stdev(v) / len(v) ** 0.5
        riga += f"  {nome} {mean(v):.2f}% ± {errore:.2f}"
    print(riga)"""

"""def misura_gamma(env, gamma, seeds, passi=20_000):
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

for gamma in (0.5, 0.8, 0.95, 0.99):
    env = environment.CatWorld(max_steps=20_000)
    risultati = misura_gamma(env, gamma, seeds=range(10))
    print(f"\ngamma={gamma}")
    for k in ("F", "D", "C", "G", "W", "R", "T", "senza_cibo", "reward"):
        v = [r.get(k, 0) for r in risultati]
        errore = 2 * stdev(v) / len(v) ** 0.5
        print(f"  {k:10} {mean(v):6.2f} ± {errore:.2f}")"""

from agents import QLearningAgent, policy_evaluation, score

PICCOLO = (-100, -10, 3)          # L = 2
env = environment.CatWorld(level_reward=PICCOLO)
model = Model(env)
U_opt, _ = value_iteration(model)
U_caso = policy_evaluation(model)
s0 = env.start_state

for eps in (0.0, 0.1, 0.3):
    punti = {}
    for seed in range(5):
        agente = QLearningAgent(environment.CatWorld(level_reward=PICCOLO),
                                epsilon=eps, seed=seed)
        fatti = 0
        for passi in (100_000, 300_000, 1_000_000):
            agente.train(passi - fatti)     # continua dallo stesso agente
            fatti = passi
            U = policy_evaluation(model, agente.policy())
            punti.setdefault(passi, []).append(score(U, U_caso, U_opt, s0))
        print(f"  fatto eps={eps} seed={seed}", flush=True)
    for passi, v in punti.items():
        errore = 2 * stdev(v) / len(v) ** 0.5
        print(f"eps={eps} passi={passi:>9}: {mean(v):6.1f} ± {errore:.1f}")