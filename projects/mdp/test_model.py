"""Controlli sul modello. Si lancia con `python test_model.py` oppure con pytest."""

import math

from gymnasium.utils.env_checker import check_env

from environment import CUDDLE, EAT, PLAY, SLEEP, CatWorld

SMALL = (-100, -10, 3)  # L = 2
NO_EVENTS = {"p_decay": 0, "p_return": 0, "p_leave": 0}


def cell(env, place):
    return env.cell_type.index(place)


def test_probabilities_sum_to_one():
    env = CatWorld(level_reward=SMALL)
    for s in range(env.n_states):
        for a in range(env.action_space.n):
            outcomes = env.transitions(s, a)
            assert math.isclose(sum(outcomes.values()), 1.0, abs_tol=1e-9)
            assert all(0 <= s2 < env.n_states for s2 in outcomes)


def test_encode_decode():
    for env, n_states in ((CatWorld(level_reward=SMALL), 3_564), (CatWorld(), 57_024)):
        assert env.n_states == n_states
        for s in range(env.n_states):
            assert env.encode(env.decode(s)) == s


def test_gymnasium_check():
    check_env(CatWorld(level_reward=SMALL), skip_render_check=True)


def test_play_on_terrace_by_hand():
    env = CatWorld(**NO_EVENTS)
    terrace = cell(env, "T")
    outcomes = env.transitions(env.encode((terrace, 3, 3, 1, 1, 0)), PLAY)

    # Divertimento 1 + 3 = 4; il calore resta 1 (0.6) o scende a 0 (0.4)
    warm = env.encode((terrace, 3, 3, 4, 1, 0))
    cold = env.encode((terrace, 3, 3, 4, 0, 0))
    assert set(outcomes) == {warm, cold}
    assert math.isclose(outcomes[warm], 0.6)
    assert math.isclose(outcomes[cold], 0.4)

    assert env.reward(warm) == 1 + 1 + 2 - 10  # -6
    assert env.reward(cold) == 1 + 1 + 2 - 100  # -96
    expected = sum(p * env.reward(s2) for s2, p in outcomes.items())
    assert math.isclose(expected, -42)


def test_actions_without_effect():
    env = CatWorld(**NO_EVENTS)
    cases = [
        ((cell(env, "G"), 3, 0, 1, 3, 0), PLAY),  # giochi con energia 0
        ((cell(env, "D"), 3, 3, 1, 3, 0), CUDDLE),  # Nicolas fuori
        ((cell(env, "C"), 3, 3, 1, 3, 0), EAT),  # lontano dalla ciotola
    ]
    for state, action in cases:
        s = env.encode(state)
        assert env.transitions(s, action) == {s: 1.0}


def test_warmth_loss():
    env = CatWorld(p_decay=0.05)

    def p_loss(place, action):
        s = env.encode((cell(env, place), 3, 3, 1, 3, 0))
        outcomes = env.transitions(s, action)
        return sum(p for s2, p in outcomes.items() if env.decode(s2)[4] < 3)

    # Una sola probabilità per cella: non si somma a p_decay
    assert math.isclose(p_loss("T", PLAY), 0.4)
    assert math.isclose(p_loss("W", PLAY), 0.15)
    assert math.isclose(p_loss("C", SLEEP), 0.05)
    assert math.isclose(p_loss("R", EAT), 0.05)
    # Al termosifone DORMI modifica il calore, quindi non cala
    assert p_loss("R", SLEEP) == 0


def test_step_matches_transitions():
    env = CatWorld()
    env.reset(seed=0)
    s = env.encode((cell(env, "T"), 3, 3, 1, 3, 1))
    n = 50_000
    counts = {}
    for _ in range(n):
        env.state = s
        s2, *_ = env.step(PLAY)
        counts[s2] = counts.get(s2, 0) + 1

    outcomes = env.transitions(s, PLAY)
    assert set(counts) <= set(outcomes)
    for s2, p in outcomes.items():
        assert abs(counts.get(s2, 0) / n - p) < 0.01


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
