"""REINFORCE (Williams, 1992) with a learned value baseline, on CartPole.

Policy gradient theorem:
    grad J(theta) = E[ sum_t grad log pi(a_t|s_t) * A_t ]
with advantage A_t = G_t - V(s_t), where G_t is the discounted return from t.
Subtracting the baseline V(s_t) doesn't change the expected gradient but
greatly reduces its variance.
"""
import numpy as np

from .envs import CartPole
from .nn import MLP, Adam

DEFAULTS = dict(episodes=1000, gamma=0.99, lr_policy=3e-3, lr_value=5e-3, hidden=32, seed=0)


def discounted_returns(rewards, gamma):
    """G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...  (computed backwards in O(T))."""
    G = np.zeros(len(rewards))
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        G[t] = running
    return G


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class ReinforceAgent:
    env_name = "cartpole"

    def __init__(self, **params):
        self.cfg = c = {**DEFAULTS, **params}
        seed, h = int(c["seed"]), int(c["hidden"])
        self.env = CartPole(seed=seed)
        self.policy = MLP([4, h, 2], seed=seed)       # outputs action logits
        self.value = MLP([4, h, 1], seed=seed + 1)    # outputs V(s), the baseline
        self.pi_opt = Adam(self.policy.params, lr=float(c["lr_policy"]))
        self.v_opt = Adam(self.value.params, lr=float(c["lr_value"]))
        self.rng = np.random.default_rng(seed)

    def act(self, state, epsilon=0.0, greedy=True):
        probs = softmax(self.policy.forward(state)[0])
        if greedy:
            return int(np.argmax(probs))
        return int(self.rng.choice(2, p=probs))

    def update(self, states, actions, rewards):
        """One policy + value update from a complete episode. Returns (policy_loss, value_loss)."""
        S = np.array(states)
        A = np.array(actions)
        G = discounted_returns(rewards, self.cfg["gamma"])
        rows = np.arange(len(A))

        # --- value baseline: regress V(s_t) toward G_t with MSE ---
        V = self.value.forward(S)[:, 0]
        v_err = V - G
        self.v_opt.step(self.value.params, self.value.backward((v_err / len(G))[:, None]))

        # --- policy: minimise -mean(log pi(a_t|s_t) * A_t) ---
        adv = G - V  # advantage (V treated as a constant here)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalise for a stable step size
        probs = softmax(self.policy.forward(S))
        # d(-log softmax(z)[a]) / dz = probs - onehot(a)
        onehot = np.zeros_like(probs)
        onehot[rows, A] = 1.0
        grad_logits = (probs - onehot) * adv[:, None] / len(A)
        self.pi_opt.step(self.policy.params, self.policy.backward(grad_logits))
        pi_loss = -np.mean(np.log(probs[rows, A] + 1e-8) * adv)
        return float(pi_loss), float(np.mean(v_err**2))

    def train(self, stop_event=None):
        rewards_hist = []
        for ep in range(int(self.cfg["episodes"])):
            if stop_event is not None and stop_event.is_set():
                return
            states, actions, rewards = [], [], []
            s, done = self.env.reset(), False
            while not done:
                a = self.act(s, greedy=False)  # sample from the policy (on-policy)
                s2, r, terminated, truncated = self.env.step(a)
                states.append(s); actions.append(a); rewards.append(r)
                s, done = s2, terminated or truncated
            pi_loss, v_loss = self.update(states, actions, rewards)
            rewards_hist.append(sum(rewards))
            yield dict(episode=ep + 1, reward=sum(rewards), avg=float(np.mean(rewards_hist[-100:])),
                       epsilon=None, loss=pi_loss, value_loss=v_loss)
