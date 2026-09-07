from collections import deque
import heapq
import math
from logic_engine import KnowledgeBase


class SimpleReflexAgent:
    """A memoryless agent acting strictly on current condition-action rules (IF-THEN)."""

    def sense_and_act(self, percept: dict) -> str:
        if percept.get('food_here'):
            return 'Suck'
        if percept.get('wall_ahead'):
            return 'TurnLeft'
        return 'MoveForward'


class ModelBasedAgent:
    """A stateful agent maintaining an internal memory state to break infinite loops."""

    def __init__(self):
        self.x = 0
        self.y = 0
        self.direction = 'Up'
        self.visited_cells = set()
        self.visited_cells.add((self.x, self.y))
        self.last_action = None

    def update_state(self, percept: dict):
        if self.last_action == 'MoveForward' and not percept.get('wall_ahead'):
            if self.direction == 'Up':
                self.y += 1
            elif self.direction == 'Down':
                self.y -= 1
            elif self.direction == 'Left':
                self.x -= 1
            elif self.direction == 'Right':
                self.x += 1
            self.visited_cells.add((self.x, self.y))

        elif self.last_action == 'TurnLeft':
            dirs = ['Up', 'Left', 'Down', 'Right']
            self.direction = dirs[(dirs.index(self.direction) + 1) % 4]

        elif self.last_action == 'TurnRight':
            dirs = ['Up', 'Right', 'Down', 'Left']
            self.direction = dirs[(dirs.index(self.direction) + 1) % 4]

    def sense_and_act(self, percept: dict) -> str:
        self.update_state(percept)

        if percept.get('food_here'):
            action = 'Suck'
        elif percept.get('wall_ahead'):
            action = 'TurnRight'
        else:
            next_x, next_y = self.x, self.y
            if self.direction == 'Up':
                next_y += 1
            elif self.direction == 'Down':
                next_y -= 1
            elif self.direction == 'Left':
                next_x -= 1
            elif self.direction == 'Right':
                next_x += 1

            if (next_x, next_y) in self.visited_cells:
                action = 'TurnRight'
            else:
                action = 'MoveForward'

        self.last_action = action
        return action


class SearchAgent:
    """Informed/Uninformed Search Agent integrated with a Propositional Logic Engine."""

    def __init__(self, algo='AStar', heuristic='manhattan'):
        self.plan = []
        self.active_algo = algo
        self.heuristic_type = heuristic

        # --- Step 3.1: Instantiate & Configure Knowledge Base ---
        self.kb = KnowledgeBase()
        # Rule 1: TargetVisible AND HasDust => SafeToEngage
        self.kb.tell_rule(['TargetVisible', 'HasDust'], 'SafeToEngage')
        # Rule 2: SafeToEngage AND BloodseekerMissing => Retreat
        self.kb.tell_rule(['SafeToEngage', 'BloodseekerMissing'], 'Retreat')

    def manhattan_distance(self, pos, goal):
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos, goal):
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    def get_heuristic(self, pos, goal):
        if self.heuristic_type == 'euclidean':
            return self.euclidean_distance(pos, goal)
        return self.manhattan_distance(pos, goal)

    def is_tile_feasible(self, tile_pos, tile_percepts):
        """Step 3.2: Feasibility check via Knowledge Base and Forward Chaining."""
        self.kb.clear_facts()

        # Feed tile-specific facts into KB
        if tile_percepts.get('TargetVisible'):
            self.kb.tell_fact('TargetVisible')
        if tile_percepts.get('HasDust'):
            self.kb.tell_fact('HasDust')
        if tile_percepts.get('BloodseekerMissing'):
            self.kb.tell_fact('BloodseekerMissing')

        # Run forward chaining inference
        self.kb.forward_chain()

        # If Retreat is deduced, tile is Infeasible
        if 'Retreat' in self.kb.facts:
            return False

        return True

    def get_neighbors(self, state, walls, grid_size, tile_percepts_map=None):
        """Returns valid reachable and FEASIBLE neighbors."""
        (x, y), direction = state
        width, height = grid_size
        neighbors = []

        dirs = ['Up', 'Right', 'Down', 'Left']
        dir_idx = dirs.index(direction)

        # Action 1: TurnLeft
        left_dir = dirs[(dir_idx - 1) % 4]
        neighbors.append((((x, y), left_dir), 'TurnLeft', 1))

        # Action 2: TurnRight
        right_dir = dirs[(dir_idx + 1) % 4]
        neighbors.append((((x, y), right_dir), 'TurnRight', 1))

        # Action 3: MoveForward
        dx, dy = 0, 0
        if direction == 'Up':
            dx, dy = 0, 1
        elif direction == 'Down':
            dx, dy = 0, -1
        elif direction == 'Left':
            dx, dy = -1, 0
        elif direction == 'Right':
            dx, dy = 1, 0

        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
            tile_pos = (nx, ny)
            # Evaluate feasibility using KB if tile percepts are provided
            if tile_percepts_map and tile_pos in tile_percepts_map:
                if not self.is_tile_feasible(tile_pos, tile_percepts_map[tile_pos]):
                    return neighbors  # Skip infeasible tile

            neighbors.append((((nx, ny), direction), 'MoveForward', 1))

        return neighbors

    def astar_search(self, start_state, goal_pos, walls, grid_size, tile_percepts_map=None):
        """A* Search using Logic Engine to skip logically infeasible cells."""
        counter = 0
        h_start = self.get_heuristic(start_state[0], goal_pos)
        frontier = [(h_start, 0, counter, start_state, [])]
        reached = {start_state: 0}

        while frontier:
            f_cost, g_cost, _, state, path = heapq.heappop(frontier)
            (pos, _) = state

            if pos == goal_pos:
                return path + ['Suck']

            for next_state, action, step_cost in self.get_neighbors(state, walls, grid_size, tile_percepts_map):
                new_g = g_cost + step_cost
                if next_state not in reached or new_g < reached[next_state]:
                    reached[next_state] = new_g
                    h_cost = self.get_heuristic(next_state[0], goal_pos)
                    new_f = new_g + h_cost
                    counter += 1
                    heapq.heappush(frontier, (new_f, new_g, counter, next_state, path + [action]))

        return ['MoveForward']

    def sense_and_act(self, percept: dict) -> str:
        if not self.plan:
            start_pos = percept['agent_pos']
            start_dir = percept['agent_dir']
            start_state = (start_pos, start_dir)

            all_food = percept['all_food']
            walls = set(percept['walls'])
            grid_size = percept['grid_size']
            tile_percepts_map = percept.get('tile_percepts', {})

            if not all_food:
                return 'MoveForward'

            closest_food = min(
                all_food,
                key=lambda f: self.get_heuristic(start_pos, f)
            )

            if self.active_algo == 'AStar':
                self.plan = self.astar_search(start_state, closest_food, walls, grid_size, tile_percepts_map)

        if self.plan:
            return self.plan.pop(0)

        return 'MoveForward'