"""Tabular Q-learning on GridWorld.

Update rule (off-policy TD control):
    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
The max over next actions makes it learn the greedy (optimal) policy even
while it behaves epsilon-greedily.
"""
import numpy as np

from .envs import GridWorld

DEFAULTS = dict(episodes=400, alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05,
                eps_decay_episodes=300, slippery=False, seed=0)


def linear_schedule(start, end, duration, t):
    """Linearly interpolate from start to end over `duration` steps, then hold."""
    frac = min(1.0, t / max(1, duration))
    return start + frac * (end - start)


class QLearningAgent:
    env_name = "gridworld"

    def __init__(self, **params):
        self.cfg = {**DEFAULTS, **params}
        self.env = GridWorld(slippery=bool(self.cfg["slippery"]), seed=int(self.cfg["seed"]))
        self.rng = np.random.default_rng(int(self.cfg["seed"]))
        self.Q = np.zeros((self.env.n_states, self.env.n_actions))

    def act(self, state, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.env.n_actions))
        q = self.Q[state]
        # break ties randomly so an all-zero row doesn't always pick "up"
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def train(self, stop_event=None):
        """Generator: runs one episode per iteration and yields its statistics."""
        c = self.cfg
        rewards = []
        for ep in range(int(c["episodes"])):
            if stop_event is not None and stop_event.is_set():
                return
            eps = linear_schedule(c["eps_start"], c["eps_end"], c["eps_decay_episodes"], ep)
            s, total, done, td_errors = self.env.reset(), 0.0, False, []
            while not done:
                a = self.act(s, eps)
                s2, r, terminated, truncated = self.env.step(a)
                # Bellman target: no future value if the episode truly terminated.
                target = r if terminated else r + c["gamma"] * self.Q[s2].max()
                td = target - self.Q[s, a]
                self.Q[s, a] += c["alpha"] * td
                td_errors.append(td * td)
                s, total, done = s2, total + r, terminated or truncated
            rewards.append(total)
            yield dict(episode=ep + 1, reward=total, avg=float(np.mean(rewards[-100:])),
                       epsilon=eps, loss=float(np.mean(td_errors)), length=self.env.steps)

    def greedy_path(self, max_steps=100):
        """Follow the learned greedy policy; returns the list of (row, col) positions."""
        s = self.env.reset()
        path = [self.env.pos]
        for _ in range(max_steps):
            s, _, terminated, truncated = self.env.step(int(np.argmax(self.Q[s])))
            path.append(self.env.pos)
            if terminated or truncated:
                break
        return path
