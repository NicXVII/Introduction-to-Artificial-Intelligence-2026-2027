# NICOLAS DIMINICH SM3201661
# Costanti di stato definite qua per comodità
PASSENGER_WAITING = 0
PASSENGER_IN_TAXI = 1
import heapq

"""
    COMPLETE THE REQUIRED PARTS. YOU CAN CHANGE WHATEVER YOU LIKE, BUT:

    - you must mantain the definition of the methods as they are
    - you must use a search algorithm as the one seen in lectures to solve the task
    - you cannot use the optimal path as heuristic
    - you must describe your decision with comments here and there
    - you must not use only LLM / agents to solve the task. if you do it, we will know.

    The solution will be evaluated based on:

    - does your algorithm find a solution?
    - does your algorithm find the optimal solution (in terms of cumulative cost)
    - how much time does your algorithm take to find the solution?

    In order to obtain the maximum point finding the optimal solution is sufficient.
    The ones that do the best in terms of performances will get additional points.
"""
class Agent():

  def __init__(self, env): # DO NOT CHANGE THE DEFINITION
    self.env = env # this is an instance of TaxiWorld
    self.plan = []
    self.search()

  def act(self): # DO NOT CHANGE THE DEFINITION
    """Core function called from the runner in order to take an action."""
    # It is assumed that self.search has been already called
    if self.plan:
      return self.plan.pop(0)
    return 0 # Fallback

  def search(self): # DO NOT CHANGE THE DEFINITION
    """
    THIS IS THE METHOD YOU MUST IMPLEMENT.

    Core search routine to build the search tree and find a path to the goal.

    This method should populate self.plan.

    While using this method one should use the utilities of the environment for the search.

    We remember you:
        - is_goal(state)
        - get_possible_actions(state)
        - get_action_cost(state, action)
        - get_successor(state, action)
    You can read the implementation details directly in the environment.py of this folder.

    Notice, the utilities already assume the form of the state to be:

        (taxi_x, taxi_y, passenger_status, passenger_station, destination_station)
    
    The passenger_status can be:

        PASSENGER_WAITING
        PASSENGER_IN_TAXI
        PASSENGER_DELIVERED
    """
    
    #implementing A* search
    
    self.plan = []
    start = self.env.get_state()
    frontier = []
    #f = costo attuale + euristica, g = costo attuale, stato = stato corrente, path = lista di azioni usate per arrivare allo stato corrente
    heapq.heappush(frontier, (self.f(start, 0), 0, start, []))  # pusho nella frontiera (f, g, stato, path)
    explored = set()

    while frontier:
        f, g, stato, path = heapq.heappop(frontier)
        if self.env.is_goal(stato):
            self.plan = path
            return
          # se lo stato è gia esplorato lo salto
        if stato in explored:
            continue  
        explored.add(stato)
        
        #per ogni azione disonibile in base allo stato, calcolo dove mi porta e il costo, se lo stato raggiunto non è stato visitato lo aggiungo alla frontiera
        for action in self.env.get_possible_actions(stato):
            successor = self.env.get_successor(stato, action)
            cost = g + self.env.get_action_cost(stato, action)
            if successor not in explored:
              heapq.heappush(frontier, (self.f(successor, cost), cost, successor, path + [action]))
            
    pass
  
  
  def h(self, state):
    x, y, status, passenger_loc, destination_loc = state
    px, py = self.env.stations[passenger_loc]["pos"]
    gx, gy = self.env.stations[destination_loc]["pos"]

    # la distanza di Manhattan è ammisibile poichè viene usato un costo unitario per azione.
    if status == PASSENGER_WAITING:
      #calcolo la somma della distanza del taxi dal passeggero con pickup, poi dal passeggero alla destinazione con dropoff
      return (abs(x - px) + abs(y - py) + 1 +
              abs(px - gx) + abs(py - gy) + 1)
    if status == PASSENGER_IN_TAXI:
      #calcolo distanza dalla posizione del taxi alla destinazione con dropoff
      return abs(x - gx) + abs(y - gy) + 1
    return 0

# al costo attuale aggiungo l'euristica, f = g + h
  def f(self, state, cost):
    return cost + self.h(state)
  


  

  
  
    