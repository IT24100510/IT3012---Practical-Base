from collections import deque
import heapq
import math


class SimpleReflexAgent:
    """A memoryless agent acting strictly on current condition-action rules (IF-THEN)."""

    def sense_and_act(self, percept: dict) -> str:
        if percept['food_here']:
            return 'Suck'
        if percept['wall_ahead']:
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
        if self.last_action == 'MoveForward' and not percept['wall_ahead']:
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

        if percept['food_here']:
            action = 'Suck'
        elif percept['wall_ahead']:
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
    """Informed/Uninformed Search Agent supporting BFS, DFS, UCS, and A* Search."""

    def __init__(self, algo='AStar', heuristic='manhattan'):
        self.plan = []
        self.active_algo = algo  # 'BFS', 'DFS', 'UCS', 'AStar'
        self.heuristic_type = heuristic  # 'manhattan' or 'euclidean'

    # --- Step 1.1: Heuristic Functions ---
    def manhattan_distance(self, pos, goal):
        """Calculates Manhattan Distance: h(n) = |x1 - x2| + |y1 - y2|"""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos, goal):
        """Calculates Euclidean Distance: h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)"""
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    def get_heuristic(self, pos, goal):
        if self.heuristic_type == 'euclidean':
            return self.euclidean_distance(pos, goal)
        return self.manhattan_distance(pos, goal)

    def get_neighbors(self, state, walls, grid_size):
        """Returns valid reachable neighbors with the required action to reach them."""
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
            neighbors.append((((nx, ny), direction), 'MoveForward', 1))

        return neighbors

    def bfs_search(self, start_state, goal_pos, walls, grid_size):
        frontier = deque([(start_state, [])])
        reached = {start_state}

        while frontier:
            state, path = frontier.popleft()
            (pos, _) = state

            if pos == goal_pos:
                return path + ['Suck']

            for next_state, action, _ in self.get_neighbors(state, walls, grid_size):
                if next_state not in reached:
                    reached.add(next_state)
                    frontier.append((next_state, path + [action]))

        return ['MoveForward']

    def dfs_search(self, start_state, goal_pos, walls, grid_size):
        frontier = [(start_state, [])]
        reached = {start_state}

        while frontier:
            state, path = frontier.pop()
            (pos, _) = state

            if pos == goal_pos:
                return path + ['Suck']

            for next_state, action, _ in self.get_neighbors(state, walls, grid_size):
                if next_state not in reached:
                    reached.add(next_state)
                    frontier.append((next_state, path + [action]))

        return ['MoveForward']

    def ucs_search(self, start_state, goal_pos, walls, grid_size):
        counter = 0
        frontier = [(0, counter, start_state, [])]
        reached = {start_state: 0}

        while frontier:
            cost, _, state, path = heapq.heappop(frontier)
            (pos, _) = state

            if pos == goal_pos:
                return path + ['Suck']

            for next_state, action, step_cost in self.get_neighbors(state, walls, grid_size):
                new_cost = cost + step_cost
                if next_state not in reached or new_cost < reached[next_state]:
                    reached[next_state] = new_cost
                    counter += 1
                    heapq.heappush(frontier, (new_cost, counter, next_state, path + [action]))

        return ['MoveForward']

    # --- Step 1.2: Implementing A* Search ---
    def astar_search(self, start_state, goal_pos, walls, grid_size):
        """A* Search: f(n) = g(n) + h(n)"""
        counter = 0
        h_start = self.get_heuristic(start_state[0], goal_pos)
        # Priority queue tuple format: (f_cost, g_cost, counter, state, path)
        frontier = [(h_start, 0, counter, start_state, [])]
        reached = {start_state: 0}

        while frontier:
            f_cost, g_cost, _, state, path = heapq.heappop(frontier)
            (pos, _) = state

            if pos == goal_pos:
                return path + ['Suck']

            for next_state, action, step_cost in self.get_neighbors(state, walls, grid_size):
                new_g = g_cost + step_cost
                if next_state not in reached or new_g < reached[next_state]:
                    reached[next_state] = new_g
                    h_cost = self.get_heuristic(next_state[0], goal_pos)
                    new_f = new_g + h_cost
                    counter += 1
                    heapq.heappush(frontier, (new_f, new_g, counter, next_state, path + [action]))

        return ['MoveForward']

    # --- Step 1.3: Decision Loop Integration ---
    def sense_and_act(self, percept: dict) -> str:
        if not self.plan:
            start_pos = percept['agent_pos']
            start_dir = percept['agent_dir']
            start_state = (start_pos, start_dir)

            all_food = percept['all_food']
            walls = set(percept['walls'])
            grid_size = percept['grid_size']

            if not all_food:
                return 'MoveForward'

            # Target the closest food item
            closest_food = min(
                all_food,
                key=lambda f: self.get_heuristic(start_pos, f)
            )

            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start_state, closest_food, walls, grid_size)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start_state, closest_food, walls, grid_size)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start_state, closest_food, walls, grid_size)
            elif self.active_algo == 'AStar':
                self.plan = self.astar_search(start_state, closest_food, walls, grid_size)

        if self.plan:
            return self.plan.pop(0)

        return 'MoveForward'


# --- Step 1.1: Testing Checkpoint Script ---
if __name__ == "__main__":
    test_agent = SearchAgent()
    mock_start = (0, 0)
    mock_goal = (3, 4)

    m_dist = test_agent.manhattan_distance(mock_start, mock_goal)
    e_dist = test_agent.euclidean_distance(mock_start, mock_goal)

    print(f"--- Testing Checkpoint ---")
    print(f"Start: {mock_start}, Goal: {mock_goal}")
    print(f"Manhattan Distance: {m_dist} (Expected: 7)")
    print(f"Euclidean Distance: {e_dist:.1f} (Expected: 5.0)")