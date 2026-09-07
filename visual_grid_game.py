import random
import tkinter as tk
from agent import SearchAgent


class VisualGridHuntGame:
    """Grid game environment equipped with threat percepts for Logic Engine evaluation."""

    def __init__(self, width=10, height=10, num_food=10, num_opponents=0, custom_walls=None):
        self.width = width
        self.height = height
        self.agent_pos = [0, 0]
        self.agent_dir = 'Up'

        if custom_walls is not None:
            self.walls = set(custom_walls)
        else:
            self.walls = {(2, 2), (2, 3), (5, 5), (6, 5), (3, 7), (1, 1), (1, 2), (2, 1)}

        self.food_positions = set()
        while len(self.food_positions) < num_food:
            fx = random.randint(0, self.width - 1)
            fy = random.randint(0, self.height - 1)
            pos_tuple = (fx, fy)
            if pos_tuple != (0, 0) and pos_tuple not in self.walls:
                self.food_positions.add(pos_tuple)

        # Simulated Threat Map for Knowledge Base Feasibility testing
        self.tile_percepts = {
            (1, 0): {'TargetVisible': True, 'HasDust': True, 'BloodseekerMissing': True},
            (3, 3): {'TargetVisible': True, 'HasDust': True, 'BloodseekerMissing': False}
        }

        self.score = 0
        self.steps = 0
        self.collision = False

    def get_percept(self) -> dict:
        x, y = self.agent_pos
        dx, dy = 0, 0

        if self.agent_dir == 'Up':
            dx, dy = 0, 1
        elif self.agent_dir == 'Down':
            dx, dy = 0, -1
        elif self.agent_dir == 'Left':
            dx, dy = -1, 0
        elif self.agent_dir == 'Right':
            dx, dy = 1, 0

        next_x, next_y = x + dx, y + dy

        wall_ahead = (
            (next_x, next_y) in self.walls or
            next_x < 0 or next_x >= self.width or
            next_y < 0 or next_y >= self.height
        )

        return {
            'food_here': tuple(self.agent_pos) in self.food_positions,
            'wall_ahead': wall_ahead,
            'score': self.score,
            'agent_pos': tuple(self.agent_pos),
            'agent_dir': self.agent_dir,
            'grid_size': (self.width, self.height),
            'walls': list(self.walls),
            'all_food': list(self.food_positions),
            'tile_percepts': self.tile_percepts
        }

    def execute_action(self, action: str):
        self.steps += 1
        dirs = ['Up', 'Right', 'Down', 'Left']

        if action == 'TurnLeft':
            current_idx = dirs.index(self.agent_dir)
            self.agent_dir = dirs[(current_idx - 1) % 4]

        elif action == 'TurnRight':
            current_idx = dirs.index(self.agent_dir)
            self.agent_dir = dirs[(current_idx + 1) % 4]

        elif action == 'MoveForward':
            new_pos = list(self.agent_pos)
            if self.agent_dir == 'Up':
                new_pos[1] = min(self.height - 1, new_pos[1] + 1)
            elif self.agent_dir == 'Down':
                new_pos[1] = max(0, new_pos[1] - 1)
            elif self.agent_dir == 'Left':
                new_pos[0] = max(0, new_pos[0] - 1)
            elif self.agent_dir == 'Right':
                new_pos[0] = min(self.width - 1, new_pos[0] + 1)

            if tuple(new_pos) in self.walls:
                self.score -= 5
            else:
                self.agent_pos = new_pos

        elif action == 'Suck':
            tuple_pos = tuple(self.agent_pos)
            if tuple_pos in self.food_positions:
                self.food_positions.remove(tuple_pos)
                self.score += 20

    def is_done(self) -> bool:
        return len(self.food_positions) == 0 or self.steps >= 200 or self.collision


class GridGameGUI:
    """Tkinter GUI interface for Lab 05 Logic Engine Agent."""

    def __init__(self, root, width=10, height=10, num_food=5, walls=None):
        self.root = root
        self.root.title("IT3012 - Lab 05: Logic Engine & Forward Chaining")

        self.env = VisualGridHuntGame(width=width, height=height, num_food=num_food, custom_walls=walls)
        self.agent = SearchAgent(algo='AStar', heuristic='manhattan')

        max_canvas_dim = 600
        self.cell_size = max(20, min(max_canvas_dim // self.env.width, max_canvas_dim // self.env.height))

        canvas_w = self.env.width * self.cell_size
        canvas_h = self.env.height * self.cell_size

        self.canvas = tk.Canvas(root, width=canvas_w, height=canvas_h, bg="white")
        self.canvas.pack()

        self.label = tk.Label(root, text="Score: 0 | Steps: 0 | Algo: A* + KB Logic Engine", font=("Arial", 14))
        self.label.pack(pady=10)

        self.btn = tk.Button(root, text="Start Simulation", command=self.run_loop, font=("Arial", 12), bg="#000066", fg="white")
        self.btn.pack(pady=5)

        self.draw_grid()

    def draw_grid(self):
        self.canvas.delete("all")

        for x in range(self.env.width):
            for y in range(self.env.height):
                x1 = x * self.cell_size
                y1 = (self.env.height - 1 - y) * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                color = "#f1f5f9" if (x, y) not in self.env.walls else "#64748b"
                if (x, y) in self.env.tile_percepts:
                    color = "#fecaca"  # Highlight unsafe threat cells in red tint

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#cbd5e1")

        for fx, fy in self.env.food_positions:
            offset = self.cell_size * 0.25
            x1 = fx * self.cell_size + offset
            y1 = (self.env.height - 1 - fy) * self.cell_size + offset
            self.canvas.create_oval(x1, y1, x1 + self.cell_size * 0.5, y1 + self.cell_size * 0.5, fill="#f59e0b", outline="#d97706")

        ax, ay = self.env.agent_pos
        offset = self.cell_size * 0.15
        x1 = ax * self.cell_size + offset
        y1 = (self.env.height - 1 - ay) * self.cell_size + offset
        self.canvas.create_oval(x1, y1, x1 + self.cell_size * 0.7, y1 + self.cell_size * 0.7, fill="#000066", outline="#1e3a8a")

    def run_loop(self):
        self.btn.config(state="disabled")

        def step():
            if not self.env.is_done():
                percept = self.env.get_percept()
                action = self.agent.sense_and_act(percept)
                self.env.execute_action(action)

                self.draw_grid()
                self.label.config(text=f"Score: {self.env.score} | Steps: {self.env.steps} | Action: {action}")
                self.root.after(150, step)
            else:
                self.label.config(text=f"Finished! Final Score: {self.env.score}")
                self.btn.config(state="normal")

        step()


if __name__ == "__main__":
    root = tk.Tk()
    app = GridGameGUI(root, width=10, height=10, num_food=5)
    root.mainloop()