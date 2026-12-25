import environment
from agents import Model, value_iteration
from collections import Counter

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
        results.append((luoghi, totale / passi))    # % per luogo e reward medio
    return results

env = environment.CatWorld(max_steps=20_000, p_decay=0.1)
for luoghi, reward in misura(env, seeds=[0]):
    print(luoghi, reward)
