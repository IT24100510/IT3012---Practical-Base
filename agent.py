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
        """Updates internal Transition and Sensor Model tracking."""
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