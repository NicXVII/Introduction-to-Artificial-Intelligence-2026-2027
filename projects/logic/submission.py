"""
   Name: Nicolas 
   Surname: Diminich
   Student-ID: SM3201661
"""

from logic.environment import GridWorld, Task, Action, RenderMode
from z3 import *
import time
from collections import deque


# CONFIGURATION

# Select the task to solve
CURRENT_TASK = Task.MAPPING

# Rendering configuration
RENDER = True
RENDER_DELAY = 0.1

ACTION_DELTAS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}

# PLANNING
def solve_planning(env: GridWorld, initial_position, goal_position, walls, tiles, map):
    """
    Find a sequence of actions connecting the initial
    position to the goal position.

    Available information:
        - env.get_observation()
        - env.is_goal()
        - env.perceive()
        - env.act(action)
    
    You can really don't use any of the given parameters (but env). They're are there just in case
        
    Returns:
        A list of Action objects representing the solution.

    Example:
        [Action.RIGHT, Action.DOWN, Action.DOWN, ...]

    Suggested approach:
        - Define variables representing the agent's position at
          each time step.
        - Encode the initial state.
        - Encode legal transitions.
        - Encode the goal condition.
        - Incrementally increase the planning horizon until
          a satisfying solution is found.
    """

   
    #uso la lungehzzza massima del percorso come upper bound
    for T in range(len(tiles)):

        solver = Solver()
        
        At = {}
        for t in range(T+1):
            for (x, y) in tiles:
                At[(x, y, t)] = Bool(f"At_{x}_{y}_{t}")
        
        for t in range(T):
            for (x, y) in tiles:
                next_positions = []
                for action in Action:
                    dx, dy = ACTION_DELTAS[action]
                    
                    new_x, new_y = x + dx, y + dy
                    if (new_x, new_y) in tiles and (new_x, new_y) not in walls:
                        next_positions.append((new_x, new_y))
                solver.add(Implies(At[(x, y, t)], Or([At[(new_x, new_y, t + 1)] for (new_x, new_y) in next_positions])))
                
        solver.add(At[(initial_position[0], initial_position[1], 0)])
        solver.add(At[(goal_position[0], goal_position[1], T)])
        
        for t in range(T+1):
            cells = [At[(x, y, t)] for (x, y) in tiles]
            solver.add(AtMost(*cells, 1))
            solver.add(Or(*cells))
        if solver.check() == sat:
            model = solver.model()
            actions_sequence = []
            current_position = initial_position
            
            for t in range(T):
                for action in Action:
                    dx, dy = ACTION_DELTAS[action]
                    
                    new_x, new_y = current_position[0] + dx, current_position[1] + dy
                    if (new_x, new_y) in tiles:
                        if model.evaluate(At[(new_x, new_y, t + 1)]):
                            actions_sequence.append(action)
                            current_position = (new_x, new_y)
                            break
            
            return actions_sequence
        
    return [] 
    




# LOCALIZATION
def solve_localization(env: GridWorld, known_map):
    """
    Determine the actual position of the agent.

    Available information:
        - The complete grid map (known_map).
        - env.perceive()
        - env.act(action)

    Unknown information:
        - The actual position of the agent.

    Args:
        env: The localization environment.
        known_map: The known grid map, represented as a
                   matrix with 0 for free cells and 1 for walls.

    Returns:
        A list of list containing the estimated agent position (x, y)

    Suggested approach:
        - Initialize a set of candidate positions.
        - Compare expected observations with actual observations.
        - Eliminate inconsistent candidates.
        - Propagate candidate positions after every action.
        - Choose actions that help distinguish between candidates.
        - Stop when only one candidate remains.

    IMPORTANT:
        The actual position must never be accessed directly.
    """
    # Rappresentazione logica: At[(x, y, t)] e' vera sse l'agente si trova in (x, y) al passo t.
    # La base di conoscenza (solver) contiene, passo dopo passo:
    #   - vincolo di unicita': in ogni istante l'agente e' in esattamente una cella libera
    #   - assiomi sensoriali: At(x,y,t) -> la percezione attesa in (x,y) coincide con quella osservata
    #   - assiomi di transizione: At(x,y,t) -> At(x',y',t+1), con (x',y') = cella raggiunta con l'azione
    #     (se la mossa e' illegale l'agente resta fermo)
    #   - esito della mossa (moved): At(x,y,t) -> (la mossa da (x,y) era legale <-> moved)
    # Una cella e' candidata al passo t sse KB AND At(x,y,t) e' soddisfacibile.
    # Correttezza: tutti i vincoli sono veri per la posizione reale, quindi la posizione vera
    # non viene mai eliminata; moved non aggiunge correttezza ma scarta prima i candidati incoerenti.
    tiles = [(x, y) for x in range(len(known_map[0])) for y in range(len(known_map)) if known_map[y][x] == 0]
    solver = Solver()
    At = {}

    def add_time_step(t, observation):
        for (x, y) in tiles:
            At[(x, y, t)] = Bool(f"At_{x}_{y}_{t}")
        cells = [At[(x, y, t)] for (x, y) in tiles]
        solver.add(Or(cells))           # almeno una cella
        solver.add(AtMost(*cells, 1))   # al massimo una cella
        # assioma sensoriale
        for (x, y) in tiles:
            if expected_observation(known_map, x, y) != observation:
                solver.add(Not(At[(x, y, t)]))

    def consistent_candidates(t):
        # la cella (x, y) resta candidata se esiste un modello della KB in cui l'agente e' li'
        return [(x, y) for (x, y) in tiles if solver.check(At[(x, y, t)]) == sat]

    history = []
    t = 0
    add_time_step(t, env.perceive())
    candidates = consistent_candidates(t)
    history.append(list(candidates))

    last_action = None
    while len(candidates) > 1:
        print("Candidates:", candidates)
        action = best_action(known_map, candidates, last_action)
        last_action = action
        moved = env.act(action)
        observation = env.perceive()

        add_time_step(t + 1, observation)
        dx, dy = ACTION_DELTAS[action]
        for (x, y) in tiles:
            legal = is_valid_position(known_map, x + dx, y + dy)
            next_pos = (x + dx, y + dy) if legal else (x, y)
            # assioma di transizione
            solver.add(Implies(At[(x, y, t)], At[(next_pos[0], next_pos[1], t + 1)]))
            # esito della mossa: se la legalita' prevista in (x, y) non coincide con moved, (x, y) e' esclusa
            if legal != moved:
                solver.add(Not(At[(x, y, t)]))

        t += 1
        candidates = consistent_candidates(t)
        history.append(list(candidates))
    print("history length:", len(history), [len(h) for h in history])
    return history

def best_action(known_map, candidates, last_action=None):
    #minimize the number of candidates
    best = None
    best_score = float("inf")
    mobility = {}
    for action in Action:
        valid_position = 0
        dx, dy = ACTION_DELTAS[action]
        observation_groups = {}
        for x, y in candidates:
            next_pos = (x + dx, y + dy)
            if not is_valid_position(known_map, *next_pos):
                next_pos = (x, y)
            else:
                valid_position += 1
            expected = tuple(expected_observation(known_map, *next_pos))
            observation_groups[expected] = observation_groups.get(expected, 0) + 1
        score = max(observation_groups.values(), default=0)
        mobility[action] = valid_position
        if score < best_score:
            best, best_score = action, score
    if best_score == len(candidates):
        # se nessuna azione separa i candidati, mi muovo dove si muovono più candidati;
        # evito l'azione opposta all'ultima per non oscillare
        opposite = OPPOSITE_ACTION.get(last_action)
        allowed = {a: m for a, m in mobility.items() if a != opposite}
        if max(allowed.values()) == 0:  # vicolo cieco: l'unica mossa possibile è tornare indietro
            allowed = mobility
        return max(allowed, key=allowed.get)
    return best

OPPOSITE_ACTION = {
    Action.UP: Action.DOWN,
    Action.DOWN: Action.UP,
    Action.LEFT: Action.RIGHT,
    Action.RIGHT: Action.LEFT,
}

def is_valid_position(known_map, x, y):
    return 0 <= x < len(known_map[0]) and 0 <= y < len(known_map) and known_map[y][x] == 0


def expected_observation(known_map, x, y):
    observation = []
    directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]   # UP, DOWN, LEFT, RIGHT
    for dx, dy in directions:
        nx, ny = x + dx, y + dy #sommo la direzione a posizione attuale  e controllo che sia dentro la mappa
        if 0 <= nx < len(known_map[0]) and 0 <= ny < len(known_map): 
            observation.append(known_map[ny][nx])
        else:
            observation.append(-1) 
    return observation




# MAPPING
def solve_mapping(env: GridWorld, starting_position,
                  grid_width, grid_height):
    """
    Reconstruct the complete grid map by exploring the environment.

    Available information:
        - Grid dimensions.
        - Initial position.
        - env.perceive()
        - env.act(action)

    Unknown information:
        - The grid layout.

    Args:
        env: The mapping environment.
        starting_position: Known initial position (x, y).
        grid_width: Number of grid columns.
        grid_height: Number of grid rows.

    Returns:
        A list of matrix representing the history reconstructed map:
            -1 = Unknown
             0 = Free cell
             1 = Wall

    Suggested approach:
        - Initialize an unknown map.
        - Mark the initial position as free.
        - Collect observations.
        - Update the corresponding neighboring cells.
        - Decide where to move to discover unknown cells.
        - Continue until the entire map is reconstructed.

    IMPORTANT:
        Do not access the actual map directly.
    """

    print("Grid dimensions:", grid_width, "x", grid_height, "y", "starting position:", starting_position)
    perception = env.perceive()
    print("Initial perception:", perception)
    solver = Solver()
    known_map = [[-1 for _ in range(grid_width)] for _ in range(grid_height)] #all' inizio non conosco niente 
    pos = starting_position
    known_map[pos[1]][pos[0]] = 0  
    Wall = {}
    history = []
    for x in range(grid_width):
        for y in range(grid_height):
            Wall[x, y] = Bool(f"Wall_{x}_{y}")

    solver.add(Not(Wall[starting_position]))   

    known = {starting_position}
    add_perception(solver, Wall, pos, perception, grid_width, grid_height,known)
    update_map(solver, Wall, known_map, known)
    history.append([row[:] for row in known_map])    
    while True:
        frontier = find_frontier(known_map, grid_width, grid_height)
        if not frontier:
            break
        
        optimal_path = None #searching the shortest path using BFS lenght
        for cell in frontier:
            path = path_to_cell(known_map, grid_width, grid_height, pos, cell)
            if path is not None and (optimal_path is None or len(path) < len(optimal_path)):
                optimal_path = path
        if optimal_path is None:
            print("No path to any frontier cell found. Stopping exploration.")
            break
        
        for action in optimal_path:
            moved = env.act(action)
            pos = (pos[0] + ACTION_DELTAS[action][0], pos[1] + ACTION_DELTAS[action][1]) if moved else pos
            perception = env.perceive()
            add_perception(solver, Wall, pos, perception, grid_width, grid_height,known)
            for x in range(grid_width):
                for y in range(grid_height):
                    status = cell_status(solver, Wall, (x, y))
                    if status != -1:
                        known_map[y][x] = status
                        
            history.append([row[:] for row in known_map])
    update_free_cells_finalStatus(known_map)
    print("Final known map:")
    for row in known_map:
        print(row)
    return history

def update_free_cells_finalStatus(known_map):
    #after the exploration, unkown cells are considered walls
    for y in range(len(known_map)):
        for x in range(len(known_map[0])):
            if known_map[y][x] == -1:
                known_map[y][x] = 1

def update_map(solver, Wall, known_map, known):
    for x,y in known:
        status = cell_status(solver, Wall, (x, y))
        if status != -1:
            known_map[y][x] = status
def add_perception(solver, Wall, pos, obs, w, h,known):
    #data la mia posizione attuale e la percezione, in base alle azioni aggiungo vincoli alle celle adiacenti
    x, y = pos
    directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # UP, DOWN, LEFT, RIGHT
    for action, value in zip(Action, obs):
        dx, dy = ACTION_DELTAS[action]
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx < w and 0 <= ny < h:
            if (nx, ny) in known: 
                continue
            known.add((nx, ny))
            if value == 1:
                solver.add(Wall[(nx, ny)])
            elif value == 0:
                solver.add(Not(Wall[(nx, ny)]))
                
                
def cell_status(solver,Wall,cell):
    can_wall = solver.check(Wall[cell])
    can_free = solver.check(Not(Wall[cell]))
    if can_wall == sat and can_free == sat:
        return -1
    if can_free == unsat:      # non può essere libera
        return 1
    if can_wall == unsat:      # non può essere muro
        return 0
        
        
def find_frontier(known_map,w,h):
    frontier = []
   #torno celle non libere con vicino non esplorato
    for x in range(w):
        for y in range(h):
            if known_map[y][x] == 0:  # free cell
                
                for dx, dy in ACTION_DELTAS.values():
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and known_map[ny][nx] == -1:
                        frontier.append((x, y))
                        
    return frontier
    
def path_to_cell(known_map, w, h, start, target):
    # BFS da start, passando solo per celle con known_map[y][x] == 0
    # dizionario  parent[(x,y)] = (cella_precedente, azione)
    # alla fine ricostruisco il percorso dal target allo start
    queue = deque([start])
    visited = {start}
    parent = {start: None}
    while queue:
        current = queue.popleft()
        if current == target:
            break
        for action in Action:
            dx, dy = ACTION_DELTAS[action]
            next_pos = (current[0] + dx, current[1] + dy)
            if 0 <= next_pos[0] < w and 0 <= next_pos[1] < h and known_map[next_pos[1]][next_pos[0]] == 0 and next_pos not in visited:
                visited.add(next_pos)
                parent[next_pos] = (current, action)
                queue.append(next_pos)
    else:
        return None  # target non raggiungibile

    # ricostruisco il percorso
    path = []
    while target != start:
        target, action = parent[target]
        path.append(action)
    path.reverse()
    return path

    

# VISUALIZATION UTILITIES
def visualize_planning(env: GridWorld, actions):
    """
    Execute and visualize a planning solution.
    """
    for action in actions:

        if RENDER:
            env.render()
            time.sleep(RENDER_DELAY)

        success = env.act(action)

        if not success:
            print(f"Illegal action: {action}")
            return False

    if RENDER:
        env.render()

    if env.is_goal():
        print("Goal reached!")
        return True

    print("The goal was not reached.")
    return False

def visualize_localization(env: GridWorld, possible_positions_history):
    """
    Visualize the estimated possible positions history.

    The localization algorithm should update the candidate
    positions as observations and actions are processed.
    """

    for possible_positions in possible_positions_history:

        if RENDER:
            env.render(possible_positions=possible_positions)
            time.sleep(RENDER_DELAY)


def visualize_mapping(env: GridWorld, known_map_history):
    """
    Visualize the reconstructed map history.
    """

    for known_map in known_map_history:

        if RENDER:
            env.render(known_map=known_map)
            time.sleep(RENDER_DELAY)


# MAIN
def main():

    env = GridWorld(
        task=CURRENT_TASK,
        render_mode=RenderMode.HUMAN if RENDER else RenderMode.RGB_ARRAY
    )

    try:

        # ----------------------------------------------------
        # PLANNING
        # ----------------------------------------------------

        if CURRENT_TASK == Task.PLANNING:

            print("Starting PLANNING task...")

            initial_information = env.get_initial_information()

            starting_position = initial_information["starting_position"]
            goal_position = initial_information["goal_position"]
            walls = initial_information["walls"]
            tiles = initial_information["tiles"]
            map = initial_information["map"]

            actions = solve_planning(env, starting_position, goal_position, walls, tiles, map)

            print("Solution:", actions)

            visualize_planning(env, actions)

        # ----------------------------------------------------
        # LOCALIZATION
        # ----------------------------------------------------

        elif CURRENT_TASK == Task.LOCALIZATION:

            print("Starting LOCALIZATION task...")

            initial_information = env.get_initial_information()

            known_map = initial_information["map"]

            estimated_positions_history = solve_localization(env, known_map)

            visualize_localization(env, estimated_positions_history)

            print("Estimated position:", estimated_positions_history[-1])

        # ----------------------------------------------------
        # MAPPING
        # ----------------------------------------------------

        elif CURRENT_TASK == Task.MAPPING:

            print("Starting MAPPING task...")

            initial_information = env.get_initial_information()

            starting_position = initial_information["starting_position"]
            grid_width = initial_information["grid_width"]
            grid_height = initial_information["grid_height"]

            known_map_history = solve_mapping(env, starting_position, grid_width, grid_height)

            visualize_mapping(env, known_map_history)

    except NotImplementedError as error:
        print(error)
        print("Implement the corresponding function in example.py.")

    finally:
        env.close()


if __name__ == "__main__":
    
    main()