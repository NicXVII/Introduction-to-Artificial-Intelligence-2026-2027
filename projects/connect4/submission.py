#  Nicolas, Diminich, SM3201661
import time

import numpy as np

ROWS, COLS = 6, 7


class Position:
    """Game state as a 6x7 numpy array (row 0 = TOP).
    No pygame, no reference to the live game."""

    def __init__(self, board: np.ndarray, moves: int):
        self.board = board  # 0 empty, 1 player A, 2 player B
        self.moves = moves  # number of discs on the board

    @classmethod
    def from_board(cls, board: np.ndarray) -> "Position":
        """Build a position from game.get_observations()."""
        return cls(board.copy(), int(np.count_nonzero(board)))

    def player_to_move(self) -> int:
        """1 if the number of discs is even, 2 if it is odd."""
        return 1 if self.moves % 2 == 0 else 2
        

    def can_play(self, col: int) -> bool:
        """If the board is not free at the top of col, then it's full"""
        return self.board[0, col] == 0

    def play(self, col: int) -> "Position":
        """Return a NEW position after the player to move drops a disc in col.
        self is unchanged."""
        new_board = self.board.copy()
        move_row = self._landing_row(col)
        new_board[move_row, col] = self.player_to_move()
            
        return Position(new_board, self.moves + 1)
        
    def _landing_row(self, col: int) -> int:
        """Lowest empty row of col (col must be playable)."""
        for row in range(ROWS - 1, -1, -1): 
            if self.board[row, col] == 0:
                return row
            
        raise ValueError("Column is full") # Should never happen if col is playable
    

    def is_winning_move(self, col: int) -> bool:
        """Would the player to move connect four by playing col?"""
        row = self._landing_row(col)
        player = self.player_to_move()

        for dr, dc in ((0, 1), (1, 0), (1, 1), (-1, 1)):
            count = 0
            for sign in (1, -1):                  # i due versi
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < ROWS and 0 <= c < COLS and self.board[r, c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 3:
                return True
        return False
        
    def is_full(self) -> bool:
        
        for col in range(COLS):
            if self.can_play(col):
                return False
        return True

    def key(self) -> bytes:
        """Unique value for this position (transposition table key)."""
        return self.board.tobytes()
        


class Evaluator:
    """Heuristic for non-terminal positions at the depth limit."""
    def __init__(self):
        self.windows = []
        # orizzontale 
        for r in range(ROWS):
            for c in range(COLS - 3):
                self.windows.append(tuple((r, c + i) for i in range(4)))
        #verticale     
        for c in range(COLS):
            for r in range(ROWS - 3):
                self.windows.append(tuple((r + i, c) for i in range(4)))
        #diagonale sinistra
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                self.windows.append(tuple((r + i, c + i) for i in range(4)))

        #diagonale destra
        for r in range(ROWS - 3):
            for c in range(3, COLS):
                self.windows.append(tuple((r + i, c - i) for i in range(4)))

    def evaluate(self, position: Position) -> int:
        """Score from the point of view of the player to move.
        Must always be smaller in magnitude than any real win."""
        score = 0
        me = position.player_to_move()
        grid = position.board.tolist()
        
        
        for window in self.windows:
            values = [grid[r][c] for r, c in window]
            mine = values.count(me)
            theirs = values.count(3 - me)

            if mine == 3 and theirs == 0:
                score += 10_000
            elif mine == 2 and theirs == 0:
                score += 2_500
            elif mine == 1 and theirs == 0:
                score += 500
            elif mine == 0 and theirs == 3:
                score -= 10_000
            elif mine == 0 and theirs == 2:
                score -= 2_500
            elif mine == 0 and theirs == 1:
                score -= 500
        centrale = COLS // 2
        for r in range(ROWS):
            if grid[r][centrale] == me:
                score += 100
            elif grid[r][centrale] == 3 - me:
                score -= 100
        return score


class TranspositionTable:
    """Cache of positions already searched."""
    def __init__(self):
        self.table = {}

    def get(self, key: bytes):
        """Return (depth, value, flag, best_col) or None."""
        return self.table.get(key)
        

    def store(self, key: bytes, depth: int, value: int, flag: str, best_col: int) -> None:
        """flag: 'EXACT', 'LOWER' or 'UPPER' (alpha-beta often yields only a bound)."""
        self.table[key] = (depth, value, flag, best_col)


class SearchTimeout(Exception):
    """Raised inside the recursion when the time budget is over."""
    


class Searcher:
    WIN = 1000000  # Arbitrary large value for a win
    ORDER = (3, 2, 4, 1, 5, 0, 6)
    """Negamax with alpha-beta pruning, driven by iterative deepening."""
    
    def __init__(self, evaluator: Evaluator, table: TranspositionTable, time_limit: float):
        self.evaluator = evaluator
        self.table = table
        self.time_limit = time_limit
        self.deadline = 0.0

    def best_move(self, position: Position) -> int:
        """Search depth 1, 2, 3, ... and return the best column of the last
        COMPLETED depth."""
        max_depth = ROWS*COLS - position.moves  # Maximum depth is the number of empty squares
        
        best_col = self._ordered_moves(position)[0]  # Default to the first legal move
        self.deadline = time.time() + self.time_limit

        for depth in range(1, max_depth + 1):
            alpha = -self.WIN
            beta = self.WIN
            best_score = -self.WIN
            try:
                for col in self._ordered_moves(position, first=best_col):
                    if position.can_play(col) and position.is_winning_move(col) :
                        return col
                   
                    score = -self._negamax(position.play(col), max_depth - 1, -beta, -alpha)
                    if score > best_score:
                        best_score = score
                        best_col = col
                    alpha = max(alpha, score)
            except SearchTimeout:
                break
        return best_col
       

    def _negamax(self, position: Position, depth: int, alpha: int, beta: int) -> int:
        """Value of the position for the player to move."""
        if time.time() > self.deadline:
            raise SearchTimeout
        best = -self.WIN
        if position.is_full():
            return 0 #draw
        
        for col in self.ORDER:
            if position.can_play(col):
                if position.is_winning_move(col):
                    return self.WIN - position.moves  # faster wins are better
        
        if depth == 0:
            return self.evaluator.evaluate(position)
        
        for move in self._ordered_moves(position):
            child = position.play(move)
            score = -self._negamax(child, depth - 1, -beta, -alpha) 
            best = max(best, score)
            alpha = max(alpha,score)
            if alpha >= beta:
                break
        return best
            

    def _ordered_moves(self, position: Position, first: int | None = None) -> list[int]:
        """Legal columns, most promising first."""
        # Center columns take part in more lines of four, so they are tried first:
        # good moves early give more alpha-beta cuts.
        moves = [col for col in self.ORDER if position.can_play(col)]
        if first is not None and first in moves:
            moves.remove(first)
            moves.insert(0, first)
        return moves


class Agent():

    def __init__(self, game):  # DO NOT CHANGE THE DEFINITION
        self.env = game
        self.searcher = Searcher(Evaluator(), TranspositionTable(), time_limit=1.0)

    def act(self, game):  # DO NOT CHANGE THE DEFINITION
        # Use `game`, not self.env: the runner plays on a different object.
        position = Position.from_board(game.get_observations())
        return self.searcher.best_move(position)