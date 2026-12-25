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
        results.append((quote, totale / passi))
    return results

env = environment.CatWorld(max_steps=20_000)
for ritorno in (0.02, 0.1, 0.3, 0.5):
    env = environment.CatWorld(max_steps=20_000, p_return=ritorno)
    risultati = misura(env, seeds=range(5))
    d = [quote.get("D", 0) for quote, _ in risultati]
    print(f"p_return={ritorno}: divano {sum(d) / len(d):.1f}% "
          f"(min {min(d):.1f}, max {max(d):.1f})")