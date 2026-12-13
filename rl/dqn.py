"""Deep Q-Network (Mnih et al., 2015) on CartPole, in plain NumPy.

Ingredients:
  * Q-network: MLP mapping state -> one Q-value per action.
  * Experience replay: store transitions, train on random mini-batches
    (breaks the correlation between consecutive samples).
  * Target network: a slowly-updated copy used to compute the Bellman target
    (keeps the regression target from moving every step).
  * Epsilon-greedy exploration with a linear decay schedule.
  * Huber loss (quadratic near 0, linear for large errors -> bounded gradients).
  * Optional Double DQN: online net picks the next action, target net evaluates it
    (reduces the over-estimation bias of the plain max).
"""
import time

import numpy as np

from .envs import CartPole
from .nn import MLP, Adam
from .qlearning import linear_schedule

DEFAULTS = dict(episodes=800, gamma=0.99, lr=1e-3, batch_size=64, hidden=128,
                buffer_size=50_000, learning_starts=1_000, train_every=1,
                target_update=500, eps_start=1.0, eps_end=0.02, eps_decay_steps=10_000,
                double_dqn=True, seed=0)


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', done) transitions."""

    def __init__(self, capacity, state_dim, seed=0):
        self.capacity = capacity
        self.s = np.zeros((capacity, state_dim))
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity)
        self.s2 = np.zeros((capacity, state_dim))
        self.done = np.zeros(capacity)
        self.idx, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.idx = (i + 1) % self.capacity  # overwrite the oldest entry when full
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ids = self.rng.integers(0, self.size, size=batch_size)
        return self.s[ids], self.a[ids], self.r[ids], self.s2[ids], self.done[ids]

    def __len__(self):
        return self.size


def bellman_targets(rewards, next_q_target, dones, gamma, next_q_online=None):
    """y = r + gamma * (1 - done) * Q_target(s', a*)

    a* = argmax Q_target(s')            (vanilla DQN)
    a* = argmax Q_online(s')            (Double DQN, if next_q_online is given)
    """
    if next_q_online is None:
        next_v = next_q_target.max(axis=1)
    else:
        a_star = next_q_online.argmax(axis=1)
        next_v = next_q_target[np.arange(len(a_star)), a_star]
    return rewards + gamma * (1.0 - dones) * next_v


def huber(x, delta=1.0):
    """Huber loss value and its derivative w.r.t. x (x = prediction - target)."""
    abs_x = np.abs(x)
    loss = np.where(abs_x <= delta, 0.5 * x * x, delta * (abs_x - 0.5 * delta))
    grad = np.clip(x, -delta, delta)
    return loss, grad


class DQNAgent:
    env_name = "cartpole"

    def __init__(self, **params):
        self.cfg = c = {**DEFAULTS, **params}
        seed = int(c["seed"])
        self.env = CartPole(seed=seed)
        h = int(c["hidden"])
        self.q = MLP([4, h, h, 2], seed=seed)
        self.q_target = MLP([4, h, h, 2], seed=seed)
        self.q_target.copy_from(self.q)
        self.opt = Adam(self.q.params, lr=float(c["lr"]))
        self.buffer = ReplayBuffer(int(c["buffer_size"]), 4, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.total_steps = 0

    def act(self, state, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(2))
        return int(np.argmax(self.q.forward(state)[0]))

    def learn_step(self):
        """One gradient step on a random mini-batch. Returns the mean Huber loss."""
        c = self.cfg
        s, a, r, s2, done = self.buffer.sample(int(c["batch_size"]))
        next_q_t = self.q_target.forward(s2)
        next_q_o = self.q.forward(s2) if c["double_dqn"] else None
        y = bellman_targets(r, next_q_t, done, c["gamma"], next_q_o)

        q_all = self.q.forward(s)  # must be the LAST forward before backward (cache)
        rows = np.arange(len(a))
        loss, dloss = huber(q_all[rows, a] - y)
        # Gradient only flows through the Q-value of the action actually taken.
        grad_out = np.zeros_like(q_all)
        grad_out[rows, a] = dloss / len(a)
        self.opt.step(self.q.params, self.q.backward(grad_out))
        return float(loss.mean())

    def train(self, stop_event=None):
        c = self.cfg
        rewards = []
        for ep in range(int(c["episodes"])):
            if stop_event is not None and stop_event.is_set():
                return
            s, total, done, losses = self.env.reset(), 0.0, False, []
            t0 = time.time()
            while not done:
                eps = linear_schedule(c["eps_start"], c["eps_end"], c["eps_decay_steps"],
                                      self.total_steps)
                a = self.act(s, eps)
                s2, r, terminated, truncated = self.env.step(a)
                # Store `terminated` only: a time-limit cut-off is not a real terminal state.
                self.buffer.add(s, a, r, s2, float(terminated))
                s, total, done = s2, total + r, terminated or truncated
                self.total_steps += 1
                if len(self.buffer) >= c["learning_starts"] and self.total_steps % c["train_every"] == 0:
                    losses.append(self.learn_step())
                if self.total_steps % c["target_update"] == 0:
                    self.q_target.copy_from(self.q)  # hard target-network update
            rewards.append(total)
            yield dict(episode=ep + 1, reward=total, avg=float(np.mean(rewards[-100:])),
                       epsilon=eps, loss=float(np.mean(losses)) if losses else None,
                       steps=self.total_steps, ep_time=time.time() - t0)

    # --- checkpointing -------------------------------------------------------
    def save(self, path):
        np.savez(path, hidden=int(self.cfg["hidden"]), **self.q.state_dict())

    @classmethod
    def load(cls, path):
        data = np.load(path)
        agent = cls(hidden=int(data["hidden"]))
        agent.q.load_state_dict(data)
        agent.q_target.copy_from(agent.q)
        return agent
