"""
   Name: Nicolas 
   Surname: Diminich
   Student-ID: SM3201661
"""

from logic.environment import GridWorld, Task, Action, RenderMode
from z3 import *
import time


# CONFIGURATION

# Select the task to solve
CURRENT_TASK = Task.PLANNING

# Rendering configuration
RENDER = True
RENDER_DELAY = 0.1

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

    # TODO: Implement your logical planning algorithm.
   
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
                    dx, dy = 0, 0
                    if action == Action.UP:
                        dx, dy = 0, -1
                    elif action == Action.DOWN:
                        dx, dy = 0, 1
                    elif action == Action.LEFT:
                        dx, dy = -1, 0
                    elif action == Action.RIGHT:
                        dx, dy = 1, 0
                    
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
                    dx, dy = 0, 0
                    if action == Action.UP:
                        dx, dy = 0, -1
                    elif action == Action.DOWN:
                        dx, dy = 0, 1
                    elif action == Action.LEFT:
                        dx, dy = -1, 0
                    elif action == Action.RIGHT:
                        dx, dy = 1, 0
                    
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

    # TODO: Initialize your belief state.

    # TODO: Implement logical localization.

    raise NotImplementedError("Localization has not been implemented.")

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

    # TODO: Initialize your internal map.

    # TODO: Implement logical mapping and exploration.

    raise NotImplementedError("Mapping has not been implemented.")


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