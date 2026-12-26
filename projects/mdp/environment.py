"""CatWorld: ambiente Gymnasium con il modello MDP e il disegno pygame."""

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

# C cuccia   R termosifone   W finestra   T terrazzo
# D divano   G giochi        F ciotola    # muro   . libero
LAYOUT = [
    "C.W.R",
    ".#..#",
    "..#.T",
    "D...T",
    "F...G",
]
ROWS, COLS = len(LAYOUT), len(LAYOUT[0])

UP, DOWN, LEFT, RIGHT, EAT, SLEEP, PLAY, CUDDLE = range(8)
ACTION_NAMES = ["SU", "GIÙ", "SINISTRA", "DESTRA", "MANGIA", "DORMI", "GIOCA", "COCCOLE"]
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

# Posizione delle barre nella tupla (sazietà, energia, divertimento, calore)
FOOD, ENERGY, FUN, WARMTH = range(4)
BAR_NAMES = ["Sazietà", "Energia", "Divertimento", "Calore"]

DEFAULT_LEVEL_REWARD = (-100, -10, -1, 1, 2, 3)

# --- Grafica ---
CELL_SIZE = 110
PANEL_WIDTH = 270
BACKGROUND_COLOR = (35, 38, 44)
WALL_COLOR = (65, 68, 75)
GRID_COLOR = (155, 155, 155)
TEXT_COLOR = (245, 245, 245)
LABEL_COLOR = (60, 60, 60)
CAT_COLOR = (25, 25, 25)
CAT_EYE_COLOR = (245, 205, 60)
CAT_WHISKER_COLOR = (170, 170, 170)
CAT_NOSE_COLOR = (230, 140, 150)
BAR_COLORS = [(230, 165, 70), (110, 170, 235), (190, 130, 225), (225, 95, 80)]
PLACES = {
    ".": ("", (235, 235, 235)),
    "C": ("cuccia", (205, 185, 235)),
    "R": ("termosifone", (245, 175, 160)),
    "W": ("finestra", (185, 220, 245)),
    "T": ("terrazzo", (180, 220, 180)),
    "D": ("divano", (240, 205, 160)),
    "G": ("giochi", (250, 230, 140)),
    "F": ("ciotola", (225, 200, 185)),
}


class CatWorld(gym.Env):
    """
    Stato (tupla):
        (cella, sazietà, energia, divertimento, calore, nicolas)

    Gymnasium e gli agenti usano l'indice intero dato da `encode`.
    Le regole del gioco stanno solo in `transitions`: `step` campiona da lì.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        level_reward=DEFAULT_LEVEL_REWARD,
        slip=0.2,
        p_decay=0.1,
        p_cold_terrace=0.4,
        p_cold_window=0.15,
        p_return=0.1,
        p_leave=0.1,
        max_steps=200,
        fun_terrace=3,
        
        render_mode=None
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode non valido: {render_mode}")

        self.level_reward = tuple(level_reward)
        self.L = len(self.level_reward) - 1
        self.slip = slip
        self.p_decay = p_decay
        self.p_cold = {"T": p_cold_terrace, "W": p_cold_window}
        self.p_return = p_return
        self.p_leave = p_leave
        self.max_steps = max_steps
        self.fun_terrace = fun_terrace
        self.render_mode = render_mode

        # Celle libere, numerate per righe
        self.cells = [
            (r, c) for r in range(ROWS) for c in range(COLS) if LAYOUT[r][c] != "#"
        ]
        self.cell_index = {pos: i for i, pos in enumerate(self.cells)}
        self.cell_type = [LAYOUT[r][c] for r, c in self.cells]

        self.n_states = len(self.cells) * (self.L + 1) ** 4 * 2
        self.observation_space = spaces.Discrete(self.n_states)
        self.action_space = spaces.Discrete(len(ACTION_NAMES))

        # Il gatto parte nella cuccia, con le barre piene e Nicolas in casa
        self.start_state = self.encode(
            (self.cell_type.index("C"), self.L, self.L, self.L, self.L, 1)
        )
        self.state = self.start_state
        self.steps = 0
        self.last_action = None

        self.window = None
        self.clock = None
        self.fonts = None

    # ------------------------------------------------------------------
    # Stati come numeri interi
    # ------------------------------------------------------------------

    def encode(self, state):
        """Tupla -> indice."""
        cell, food, energy, fun, warmth, nicolas = state
        n = self.L + 1
        return ((((cell * n + food) * n + energy) * n + fun) * n + warmth) * 2 + nicolas

    def decode(self, index):
        """Indice -> tupla."""
        n = self.L + 1
        index, nicolas = divmod(int(index), 2)
        index, warmth = divmod(index, n)
        index, fun = divmod(index, n)
        index, energy = divmod(index, n)
        cell, food = divmod(index, n)
        return cell, food, energy, fun, warmth, nicolas

    # ------------------------------------------------------------------
    # Modello
    # ------------------------------------------------------------------

    def _move(self, cell, direction):
        """Cella di arrivo; contro un muro o il bordo il gatto resta fermo."""
        r, c = self.cells[cell]
        dr, dc = direction
        return self.cell_index.get((r + dr, c + dc), cell)

    def _move_outcomes(self, cell, action):
        """Lista (probabilità, cella): direzione scelta e i due lati."""
        dr, dc = MOVES[action]
        return [
            (1 - self.slip, self._move(cell, (dr, dc))),
            (self.slip / 2, self._move(cell, (dc, dr))),
            (self.slip / 2, self._move(cell, (-dc, -dr))),
        ]

    def _bar_effects(self, cell, energy, nicolas, action):
        """Dizionario {barra: variazione}; vuoto se l'azione non ha effetto."""
        place = self.cell_type[cell]
        if action == EAT and place == "F":
            return {FOOD: 1}
        if action == SLEEP and place == "C":
            return {ENERGY: 2}
        if action == SLEEP and place == "R":
            return {ENERGY: 1, WARMTH: 1}
        if action == PLAY and place == "T":
            return {FUN: self.fun_terrace}
        if action == PLAY and place == "W":
            return {FUN: 2}
        if action == PLAY and place == "G" and energy > 0:
            return {FUN: 2, ENERGY: -1}
        if action == CUDDLE and place == "D" and nicolas:
            return {FUN: 4}
        return {}

    def transitions(self, s, a):
        """Tutti gli stati successivi possibili: dizionario {s2: probabilità}."""
        cell, *bars, nicolas = self.decode(s)

        # 1. Effetto dell'azione (Nicolas conta com'era prima dell'azione)
        if a in MOVES:
            cell_outcomes = self._move_outcomes(cell, a)
            effects = {}
        else:
            cell_outcomes = [(1.0, cell)]
            effects = self._bar_effects(cell, bars[ENERGY], nicolas, a)
        for bar, delta in effects.items():
            bars[bar] += delta

        # 3. Calo casuale delle barre che l'azione non ha modificato.
        #    Non dipende dalla cella, quindi si calcola una volta sola.
        bar_outcomes = [(1.0, bars)]
        for bar in (FOOD, ENERGY, FUN):
            if bar not in effects:
                bar_outcomes = self._maybe_decrease(bar_outcomes, bar, self.p_decay)

        # 4. Nicolas entra o esce
        p_change = self.p_leave if nicolas else self.p_return
        nicolas_outcomes = [(1 - p_change, nicolas), (p_change, 1 - nicolas)]

        # Eventi indipendenti: le probabilità si moltiplicano.
        # Combinazioni che portano allo stesso s2 si sommano.
        result = {}
        for p_cell, cell2 in cell_outcomes:
            # 2. Calore, in base alla cella di arrivo: una sola probabilità,
            #    p_decay fuori da terrazzo e finestra. Non cala se l'azione
            #    l'ha modificato.
            if WARMTH in effects:
                p_cold = 0.0
            else:
                p_cold = self.p_cold.get(self.cell_type[cell2], self.p_decay)
            for p_bars, bars2 in self._maybe_decrease(bar_outcomes, WARMTH, p_cold):
                # 5. Taglio fra 0 e L
                clipped = [min(max(b, 0), self.L) for b in bars2]
                for p_nicolas, nicolas2 in nicolas_outcomes:
                    p = p_cell * p_bars * p_nicolas
                    if p > 0:
                        s2 = self.encode((cell2, *clipped, nicolas2))
                        result[s2] = result.get(s2, 0.0) + p
        return result

    @staticmethod
    def _maybe_decrease(outcomes, bar, p):
        """Sdoppia ogni esito: la barra resta com'è (1 - p) o cala di 1 (p)."""
        if p == 0:
            return outcomes
        new = []
        for prob, bars in outcomes:
            lower = list(bars)
            lower[bar] -= 1
            new.append((prob * (1 - p), bars))
            new.append((prob * p, lower))
        return new

    def reward(self, s2):
        """Somma di f(b) sulle quattro barre dello stato di arrivo."""
        _, *bars, _ = self.decode(s2)
        return float(sum(self.level_reward[b] for b in bars))

    # ------------------------------------------------------------------
    # Interfaccia Gymnasium
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and options.get("random_start"):
            self.state = int(self.np_random.integers(self.n_states))
        else:
            self.state = self.start_state
        self.steps = 0
        self.last_action = None
        if self.render_mode == "human":
            self.render()
        return self.state, {}

    def step(self, action):
        outcomes = self.transitions(self.state, int(action))
        states = list(outcomes)
        i = self.np_random.choice(len(states), p=list(outcomes.values()))
        self.state = states[i]
        self.steps += 1
        self.last_action = int(action)

        terminated = False  # compito continuo: nessuno stato terminale
        truncated = self.steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return self.state, self.reward(self.state), terminated, truncated, {}

    # ------------------------------------------------------------------
    # Disegno
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode is None:
            return None

        size = (COLS * CELL_SIZE + PANEL_WIDTH, ROWS * CELL_SIZE)
        if self.fonts is None:
            pygame.font.init()
            self.fonts = {
                "small": pygame.font.Font(None, 22),
                "normal": pygame.font.Font(None, 28),
            }
        if self.render_mode == "human" and self.window is None:
            pygame.display.init()
            pygame.display.set_caption("CatWorld")
            self.window = pygame.display.set_mode(size)
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface(size)
        canvas.fill(BACKGROUND_COLOR)
        self._draw_house(canvas)
        self._draw_panel(canvas)

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))

    def _text(self, canvas, text, pos, font="normal", color=TEXT_COLOR):
        canvas.blit(self.fonts[font].render(text, True, color), pos)

    def _draw_house(self, canvas):
        for r in range(ROWS):
            for c in range(COLS):
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                if LAYOUT[r][c] == "#":
                    pygame.draw.rect(canvas, WALL_COLOR, rect)
                else:
                    label, color = PLACES[LAYOUT[r][c]]
                    pygame.draw.rect(canvas, color, rect)
                    self._text(canvas, label, (rect.x + 7, rect.y + 7), "small", LABEL_COLOR)
                pygame.draw.rect(canvas, GRID_COLOR, rect, 1)

        r, c = self.cells[self.decode(self.state)[0]]
        self._draw_cat(canvas, c * CELL_SIZE + CELL_SIZE // 2, r * CELL_SIZE + 66)

    @staticmethod
    def _draw_cat(canvas, x, y):
        for side in (-1, 1):
            ear = [(x + side * 25, y - 34), (x + side * 26, y - 6), (x + side * 6, y - 22)]
            pygame.draw.polygon(canvas, CAT_COLOR, ear)
        pygame.draw.circle(canvas, CAT_COLOR, (x, y), 27)
        for side in (-1, 1):
            pygame.draw.circle(canvas, CAT_EYE_COLOR, (x + side * 10, y - 4), 4)
            for dy in (6, 12):
                pygame.draw.line(canvas, CAT_WHISKER_COLOR, (x + side * 11, y + 8), (x + side * 32, y + dy))
        pygame.draw.circle(canvas, CAT_NOSE_COLOR, (x, y + 7), 3)

    def _draw_panel(self, canvas):
        _, *bars, nicolas = self.decode(self.state)
        x = COLS * CELL_SIZE + 20
        width = PANEL_WIDTH - 40
        for i, level in enumerate(bars):
            y = 20 + i * 70
            self._text(canvas, f"{BAR_NAMES[i]}  {level}/{self.L}", (x, y))
            pygame.draw.rect(canvas, WALL_COLOR, (x, y + 26, width, 18))
            pygame.draw.rect(canvas, BAR_COLORS[i], (x, y + 26, width * level // self.L, 18))

        action = "-" if self.last_action is None else ACTION_NAMES[self.last_action]
        self._text(canvas, f"Nicolas: {'in casa' if nicolas else 'fuori'}", (x, 320))
        self._text(canvas, f"Azione: {action}", (x, 355))
        self._text(canvas, f"Passo: {self.steps}/{self.max_steps}", (x, 390))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            self.window = None
            self.clock = None
