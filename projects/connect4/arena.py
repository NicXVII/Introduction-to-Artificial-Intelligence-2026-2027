"""Self-play arena: compare two agents on many games.

Run from the `projects` folder:
    python -m connect4.arena submission random --games 40
    python -m connect4.arena submission v1 --games 400 --time 0.1

An agent is the name of a module in connect4/ that defines `Agent`
(to keep an old version, copy submission.py to v1.py), or `random`.
"""
import os

# No window, no pygame banner. Must be set before importing pygame.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import importlib
import itertools
import math
import random
import statistics
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed

from connect4.game import Connect4, RenderMode


class RandomAgent:
    def __init__(self, game, seed):
        self.rng = random.Random(seed)

    def act(self, game):
        return int(self.rng.choice(list(game.get_legal_actions())))


def make_agent(name, game, seed, time_limit, depth):
    """A new agent for every game, so nothing is carried over between games."""
    if name == "random":
        return RandomAgent(game, seed)

    agent = importlib.import_module(f"connect4.{name}").Agent(game)

    if depth is not None:
        if not hasattr(agent.searcher, "depth_limit"):
            raise SystemExit(f"--depth: a '{name}' manca Searcher.depth_limit")
        agent.searcher.depth_limit = depth
        agent.searcher.time_limit = 1e9
    elif time_limit is not None:
        agent.searcher.time_limit = time_limit

    return agent


def play_game(game, agent_a, agent_b, opening):
    """Play one game after the forced `opening` moves. agent_a moves as player 0.

    Return (winner, slowest_a, slowest_b); winner is 0, 1 or None for a draw.
    """
    game.reset()
    moves = list(opening)
    for col in opening:
        game.act(col)

    agents = (agent_a, agent_b)
    slowest = [0.0, 0.0]

    while not game.some_one_won and not game.is_draw():
        side = game.player_turn
        start = time.perf_counter()
        col = agents[side].act(game)
        slowest[side] = max(slowest[side], time.perf_counter() - start)

        if col not in game.get_legal_actions():
            raise RuntimeError(f"mossa illegale {col!r} di player {side + 1} dopo {moves}")
        game.act(int(col))
        moves.append(int(col))

    return game.get_winner(), slowest[0], slowest[1]


def play_pair(task):
    """Same opening twice with swapped sides, so the opening favours nobody."""
    index, opening, name_a, name_b, time_limit, depth = task
    game = Connect4(render_mode=RenderMode.RGB_ARRAY)
    results = []

    for a_side in (0, 1):
        a = make_agent(name_a, game, 2 * index, time_limit, depth)
        b = make_agent(name_b, game, 2 * index + 1, time_limit, depth)
        first, second = (a, b) if a_side == 0 else (b, a)

        winner, slow_first, slow_second = play_game(game, first, second, opening)

        score = 0.5 if winner is None else float(winner == a_side)
        slow_a, slow_b = (slow_first, slow_second) if a_side == 0 else (slow_second, slow_first)
        results.append((a_side, score, slow_a, slow_b))

    return results


def distinct_openings(length, count, seed):
    """Up to `count` openings that lead to different boards."""
    boards = {}
    for moves in itertools.product(range(7), repeat=length):
        columns = [[] for _ in range(7)]
        for turn, col in enumerate(moves):
            columns[col].append(turn % 2)
        boards.setdefault(tuple(map(tuple, columns)), moves)

    openings = list(boards.values())
    random.Random(seed).shuffle(openings)
    return openings[:count]


def main():
    parser = ArgumentParser(description="Arena per due agenti di Forza 4")
    parser.add_argument("agent_a")
    parser.add_argument("agent_b")
    parser.add_argument("--games", type=int, default=100, help="numero di partite (pari)")
    parser.add_argument("--opening", type=int, default=4, choices=range(0, 7),
                        help="mosse iniziali forzate")
    parser.add_argument("--time", type=float, default=0.1, help="secondi per mossa")
    parser.add_argument("--depth", type=int, default=None, help="depth fissa, ignora --time")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    openings = distinct_openings(args.opening, max(1, args.games // 2), args.seed)
    if len(openings) < args.games // 2:
        print(f"Solo {len(openings)} aperture diverse con {args.opening} mosse.")

    tasks = [(i, o, args.agent_a, args.agent_b, args.time, args.depth)
             for i, o in enumerate(openings)]

    pairs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(play_pair, t) for t in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            pairs.append(future.result())
            print(f"\r{2 * done}/{2 * len(tasks)} partite", end="", flush=True)

    games = [g for pair in pairs for g in pair]
    wins = sum(s == 1.0 for _, s, _, _ in games)
    losses = sum(s == 0.0 for _, s, _, _ in games)
    draws = len(games) - wins - losses

    # The two games of a pair are related, so the error is computed over pairs.
    pair_scores = [(p[0][1] + p[1][1]) / 2 for p in pairs]
    mean = statistics.fmean(pair_scores)
    error = (1.96 * statistics.stdev(pair_scores) / math.sqrt(len(pair_scores))
             if len(pair_scores) > 1 else 1.0)

    print(f"\n\n{args.agent_a} (A) vs {args.agent_b} (B)")
    print(f"A: {wins} vinte, {losses} perse, {draws} pari")
    print(f"punteggio di A: {mean:.1%} ± {error:.1%} (95%)")
    for side in (0, 1):
        print(f"  A come player {side + 1}: "
              f"{statistics.fmean(s for a, s, _, _ in games if a == side):.1%}")
    print(f"mossa più lenta: A {max(g[2] for g in games):.3f}s, "
          f"B {max(g[3] for g in games):.3f}s")

    if len(pairs) < 30:
        print("esito: troppe poche partite per concludere (servono almeno 60)")
    elif mean - error > 0.5:
        print("esito: A è migliore di B")
    elif mean + error < 0.5:
        print("esito: B è migliore di A")
    else:
        print("esito: non distinguibili")


if __name__ == "__main__":
    main()