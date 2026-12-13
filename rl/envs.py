"""Environments written from scratch.

Both follow the Gymnasium-style API:
    state = env.reset()
    state, reward, terminated, truncated = env.step(action)

`terminated` means the MDP really ended (pole fell, goal reached).
`truncated` means we hit the time limit. The difference matters for RL:
on truncation the future value is NOT zero, so we must still bootstrap.
"""
import math
import numpy as np


class CartPole:
    """Classic cart-pole, same physics/constants as Gym's CartPole-v1.

    State: [cart position x, cart velocity, pole angle theta, pole angular velocity]
    Actions: 0 = push left, 1 = push right (fixed force of 10 N)
    Reward: +1 for every step (including the last one).
    Episode ends when |theta| > 12 degrees, |x| > 2.4, or after 500 steps.
    """

    n_actions = 2
    state_dim = 4

    def __init__(self, max_steps=500, seed=None):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5  # half the pole's length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02  # seconds between state updates (Euler integration step)
        self.theta_threshold = 12 * 2 * math.pi / 360  # 12 degrees in radians
        self.x_threshold = 2.4
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = None
        self.steps = 0

    def reset(self):
        # Every state variable starts uniformly in [-0.05, 0.05], like Gym.
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        # Equations of motion for a pole on a cart (Barto, Sutton & Anderson 1983).
        temp = (force + self.polemass_length * theta_dot**2 * sin_t) / self.total_mass
        theta_acc = (self.gravity * sin_t - cos_t * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos_t**2 / self.total_mass)
        )
        x_acc = temp - self.polemass_length * theta_acc * cos_t / self.total_mass

        # Explicit Euler integration (Gym's default "euler" kinematics).
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * x_acc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1

        terminated = bool(
            x < -self.x_threshold or x > self.x_threshold
            or theta < -self.theta_threshold or theta > self.theta_threshold
        )
        truncated = (not terminated) and self.steps >= self.max_steps
        return self.state.copy(), 1.0, terminated, truncated


# '#' = wall, 'S' = start, 'G' = goal, '.' = free cell
DEFAULT_LAYOUT = [
    "S..#....",
    ".#.#.##.",
    ".#...#..",
    ".####.#.",
    "......#.",
    ".##.###.",
    "..#.....",
    "#...#.#G",
]


class GridWorld:
    """Small deterministic (or slippery) grid maze.

    State: integer index row * width + col.
    Actions: 0 = up, 1 = right, 2 = down, 3 = left.
    Reward: -0.01 per step (encourages short paths), +1 on reaching the goal.
    Moving into a wall or the border leaves the agent where it is.
    With slippery=True the intended move happens with prob 0.8, otherwise
    the agent slides to one of the two perpendicular directions.
    """

    MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    n_actions = 4

    def __init__(self, layout=None, slippery=False, max_steps=200, seed=None):
        self.layout = layout or DEFAULT_LAYOUT
        self.height, self.width = len(self.layout), len(self.layout[0])
        self.n_states = self.height * self.width
        self.slippery = slippery
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        for r, row in enumerate(self.layout):
            for c, ch in enumerate(row):
                if ch == "S":
                    self.start = (r, c)
                elif ch == "G":
                    self.goal = (r, c)
        self.pos = self.start
        self.steps = 0

    def to_state(self, pos):
        return pos[0] * self.width + pos[1]

    def is_wall(self, r, c):
        return self.layout[r][c] == "#"

    def reset(self):
        self.pos, self.steps = self.start, 0
        return self.to_state(self.pos)

    def step(self, action):
        if self.slippery and self.rng.random() < 0.2:
            action = (action + self.rng.choice([1, 3])) % 4  # slide sideways
        dr, dc = self.MOVES[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= r < self.height and 0 <= c < self.width and not self.is_wall(r, c):
            self.pos = (r, c)
        self.steps += 1
        terminated = self.pos == self.goal
        reward = 1.0 if terminated else -0.01
        truncated = (not terminated) and self.steps >= self.max_steps
        return self.to_state(self.pos), reward, terminated, truncated
