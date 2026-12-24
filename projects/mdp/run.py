"""Demo animata: il gatto segue la policy calcolata."""

import argparse

import pygame

from agents import Model, QLearningAgent, value_iteration
from environment import DEFAULT_LEVEL_REWARD, CatWorld

SMALL_LEVEL_REWARD = (-100, -10, 3)  # L = 2, solo per provare in fretta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=["vi", "q"], default="vi",
                        help="vi = value iteration, q = Q-learning")
    parser.add_argument("--small", action="store_true",
                        help="barre corte (L = 2), per provare in fretta")
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--train-steps", type=int, default=500_000,
                        help="passi di addestramento del Q-learning")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    level_reward = SMALL_LEVEL_REWARD if args.small else DEFAULT_LEVEL_REWARD
    env = CatWorld(level_reward=level_reward)

    print("Calcolo la policy...")
    if args.agent == "vi":
        _, policy = value_iteration(Model(env), gamma=args.gamma)
    else:
        agent = QLearningAgent(env, gamma=args.gamma, seed=args.seed)
        agent.train(args.train_steps)
        policy = agent.policy()

    env = CatWorld(level_reward=level_reward, render_mode="human")
    s, _ = env.reset(seed=args.seed)
    total = 0.0
    done = False
    while not done and not pygame.event.get(pygame.QUIT):
        s, r, terminated, truncated, _ = env.step(policy[s])
        total += r
        done = terminated or truncated
    env.close()
    print(f"Reward totale in {env.steps} passi: {total:.0f}")


if __name__ == "__main__":
    main()
