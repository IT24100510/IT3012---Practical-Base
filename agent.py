from collections import deque
import heapq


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
    """A Goal-Based / Planning Agent utilizing BFS, DFS, and UCS search algorithms for Lab 03."""

    def __init__(self, algo='BFS'):
        self.plan = []
        self.active_algo = algo  # Options: 'BFS', 'DFS', 'UCS'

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
        """Breadth-First Search (FIFO queue)."""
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
        """Depth-First Search (LIFO stack)."""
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
        """Uniform-Cost Search (Priority Queue ordered by path cost g(n))."""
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

    def sense_and_act(self, percept: dict) -> str:
        # If plan is empty, formulate a new plan using the selected search algorithm
        if not self.plan:
            start_pos = percept['agent_pos']
            start_dir = percept['agent_dir']
            start_state = (start_pos, start_dir)

            all_food = percept['all_food']
            walls = set(percept['walls'])
            grid_size = percept['grid_size']

            if not all_food:
                return 'MoveForward'

            # Find closest food target using Manhattan distance
            closest_food = min(
                all_food,
                key=lambda f: abs(f[0] - start_pos[0]) + abs(f[1] - start_pos[1])
            )

            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start_state, closest_food, walls, grid_size)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start_state, closest_food, walls, grid_size)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start_state, closest_food, walls, grid_size)

        if self.plan:
            return self.plan.pop(0)

        return 'MoveForward'