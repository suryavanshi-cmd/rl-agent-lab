"""Run a trained (greedy) policy: for evaluation numbers and for the Watch page animation."""
import numpy as np

from .envs import CartPole


class GreedyPolicy:
    """Acts greedily w.r.t. a network's outputs: argmax of Q-values (DQN) or of
    logits (REINFORCE; softmax is monotonic so argmax(logits) = argmax(probs))."""

    def __init__(self, net):
        self.net = net.clone()

    def act(self, state):
        return int(np.argmax(self.net.forward(state)[0]))


def run_cartpole_episode(agent, seed=None, max_steps=500):
    """Play one greedy episode. Returns (total_reward, list_of_states, list_of_actions)."""
    env = CartPole(max_steps=max_steps, seed=seed)
    s = env.reset()
    states, actions, total, done = [s.tolist()], [], 0.0, False
    while not done:
        a = agent.act(s)  # epsilon=0 -> greedy
        s, r, terminated, truncated = env.step(a)
        states.append(s.tolist()); actions.append(a)
        total += r
        done = terminated or truncated
    return total, states, actions


def evaluate(agent, n_episodes=100, seed=12345):
    """Average greedy return over n episodes, each with a different (reproducible) start state."""
    returns = [run_cartpole_episode(agent, seed=seed + i)[0] for i in range(n_episodes)]
    return float(np.mean(returns)), float(np.std(returns)), returns
