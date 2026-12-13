"""Unit tests for the from-scratch RL components.  Run: python -m pytest -q"""
import math
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.dqn import ReplayBuffer, bellman_targets, huber  # noqa: E402
from rl.envs import CartPole, GridWorld  # noqa: E402
from rl.nn import MLP  # noqa: E402
from rl.qlearning import QLearningAgent  # noqa: E402
from rl.reinforce import discounted_returns  # noqa: E402


# ---------------------------------------------------------------- CartPole
def test_cartpole_reset_range():
    env = CartPole(seed=0)
    s = env.reset()
    assert s.shape == (4,) and np.all(np.abs(s) <= 0.05)


def test_cartpole_single_step_matches_hand_computation():
    env = CartPole(seed=0)
    env.reset()
    env.state = np.zeros(4)  # perfectly balanced, at rest
    s, r, term, trunc = env.step(1)  # push right with +10 N
    # theta=0: temp = F/M = 10/1.1; theta_acc = -temp / (l*(4/3 - m/M)); x_acc = temp - ml*theta_acc/M
    temp = 10 / 1.1
    theta_acc = -temp / (0.5 * (4 / 3 - 0.1 / 1.1))
    x_acc = temp - 0.05 * theta_acc / 1.1
    # Euler: positions use the OLD velocities (zero), velocities get tau * acceleration.
    assert np.allclose(s, [0.0, 0.02 * x_acc, 0.0, 0.02 * theta_acc])
    assert r == 1.0 and not term and not trunc


def test_cartpole_terminates_when_pole_falls():
    env = CartPole(seed=0)
    env.reset()
    env.state = np.array([0.0, 0.0, 12 * 2 * math.pi / 360 - 1e-4, 1.0])  # about to cross 12 deg
    _, r, term, trunc = env.step(1)
    assert term and not trunc and r == 1.0


def test_cartpole_terminates_out_of_bounds():
    env = CartPole(seed=0)
    env.reset()
    env.state = np.array([2.39, 1.0, 0.0, 0.0])
    assert env.step(1)[2]


def test_cartpole_truncates_at_500_steps():
    env = CartPole(seed=0)
    env.reset()
    for t in range(500):
        env.state = np.zeros(4)  # keep it alive artificially
        _, _, term, trunc = env.step(t % 2)
    assert trunc and not term and env.steps == 500


# ---------------------------------------------------------------- Replay buffer
def test_replay_buffer_wraps_and_samples():
    buf = ReplayBuffer(capacity=3, state_dim=2, seed=0)
    for i in range(5):
        buf.add([i, i], i % 2, float(i), [i + 1, i + 1], 0.0)
    assert len(buf) == 3
    assert sorted(buf.r.tolist()) == [2.0, 3.0, 4.0]  # oldest two were overwritten
    s, a, r, s2, d = buf.sample(8)
    assert s.shape == (8, 2) and a.shape == (8,) and set(r.tolist()) <= {2.0, 3.0, 4.0}
    assert np.allclose(s2, s + 1)  # transitions stay intact


# ---------------------------------------------------------------- Bellman targets
def test_bellman_targets_vanilla_and_terminal():
    r = np.array([1.0, 1.0])
    next_q = np.array([[2.0, 5.0], [3.0, 1.0]])
    dones = np.array([0.0, 1.0])
    y = bellman_targets(r, next_q, dones, gamma=0.9)
    assert np.allclose(y, [1.0 + 0.9 * 5.0, 1.0])  # terminal -> no bootstrap


def test_bellman_targets_double_dqn():
    r = np.array([0.0])
    next_q_target = np.array([[10.0, 1.0]])
    next_q_online = np.array([[0.0, 3.0]])  # online net prefers action 1
    y = bellman_targets(r, next_q_target, np.array([0.0]), 0.5, next_q_online)
    assert np.allclose(y, [0.5 * 1.0])  # evaluated by the target net at action 1


def test_huber_loss_and_gradient():
    loss, grad = huber(np.array([0.5, -3.0]))
    assert np.allclose(loss, [0.125, 2.5]) and np.allclose(grad, [0.5, -1.0])


# ---------------------------------------------------------------- Discounted returns
def test_discounted_returns():
    G = discounted_returns([1.0, 1.0, 1.0], gamma=0.5)
    assert np.allclose(G, [1.75, 1.5, 1.0])


# ---------------------------------------------------------------- MLP gradient check
def test_mlp_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    net = MLP([3, 5, 4, 2], seed=1)
    x = rng.normal(size=(6, 3))
    target = rng.normal(size=(6, 2))

    def loss_fn():
        return 0.5 * np.sum((net.forward(x) - target) ** 2)

    out = net.forward(x)
    analytic = net.backward(out - target)  # d(0.5*||out-t||^2)/d(out) = out - t
    eps = 1e-6
    for p, g in zip(net.params, analytic):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps; plus = loss_fn()
            p[idx] = old - eps; minus = loss_fn()
            p[idx] = old
            numeric = (plus - minus) / (2 * eps)
            assert abs(numeric - g[idx]) < 1e-5 * max(1.0, abs(numeric))


# ---------------------------------------------------------------- GridWorld + Q-learning
def shortest_path_length(env):
    """BFS over free cells from start to goal (ground truth for the test below)."""
    seen, queue = {env.start}, deque([(env.start, 0)])
    while queue:
        (r, c), d = queue.popleft()
        if (r, c) == env.goal:
            return d
        for dr, dc in GridWorld.MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < env.height and 0 <= nc < env.width and not env.is_wall(nr, nc) \
                    and (nr, nc) not in seen:
                seen.add((nr, nc)); queue.append(((nr, nc), d + 1))
    return None


def test_gridworld_walls_block_movement():
    env = GridWorld()
    env.reset()  # start (0,0); (1,1) is a wall, (0,3) is a wall
    env.pos = (0, 2)
    s, r, term, _ = env.step(1)  # move right into the wall at (0,3)
    assert env.pos == (0, 2) and r == -0.01 and not term


def test_q_learning_solves_gridworld_optimally():
    agent = QLearningAgent(episodes=400, seed=0)
    history = list(agent.train())
    path = agent.greedy_path()
    assert path[-1] == agent.env.goal
    assert len(path) - 1 == shortest_path_length(agent.env)
    assert history[-1]["reward"] > 0
