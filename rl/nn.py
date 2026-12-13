"""A tiny multi-layer perceptron with hand-written backprop, plus Adam.

Architecture: Linear -> ReLU -> Linear -> ReLU -> ... -> Linear (no output activation).
Inputs are batches of shape (batch, in_dim).
"""
import numpy as np


class MLP:
    def __init__(self, sizes, seed=0):
        """sizes = [in_dim, hidden1, ..., out_dim]"""
        rng = np.random.default_rng(seed)
        self.params = []  # flat list: [W0, b0, W1, b1, ...]
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation: keeps activation variance stable through ReLUs.
            W = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.params += [W, np.zeros(fan_out)]
        self.n_layers = len(sizes) - 1
        self._cache = None

    def forward(self, x):
        """Returns the output and remembers the activations needed for backward()."""
        x = np.atleast_2d(x)
        activations = [x]  # input of every layer
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            z = x @ W + b
            x = np.maximum(z, 0.0) if i < self.n_layers - 1 else z  # ReLU except last
            activations.append(x)
        self._cache = activations
        return x

    def backward(self, grad_out):
        """Given dLoss/dOutput (same shape as forward's output), return grads for all params.

        Chain rule, layer by layer from the top:
          z = a_prev @ W + b
          dW = a_prev^T @ dz,  db = sum(dz),  da_prev = dz @ W^T
          through ReLU: dz = da * (a > 0)
        """
        acts = self._cache
        grads = [None] * len(self.params)
        dz = grad_out
        for i in reversed(range(self.n_layers)):
            W = self.params[2 * i]
            a_prev = acts[i]
            grads[2 * i] = a_prev.T @ dz
            grads[2 * i + 1] = dz.sum(axis=0)
            if i > 0:
                da = dz @ W.T
                dz = da * (acts[i] > 0)  # acts[i] is the ReLU output of layer i-1
        return grads

    def clone(self):
        """Independent copy (safe to use from another thread while training continues)."""
        m = MLP.__new__(MLP)
        m.params, m.n_layers, m._cache = [p.copy() for p in self.params], self.n_layers, None
        return m

    def copy_from(self, other):
        self.params = [p.copy() for p in other.params]

    def state_dict(self):
        return {f"p{i}": p for i, p in enumerate(self.params)}

    def load_state_dict(self, d):
        self.params = [d[f"p{i}"].copy() for i in range(len(self.params))]


class Adam:
    """Adam optimiser (Kingma & Ba, 2015), with optional global-norm gradient clipping."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, clip_norm=10.0):
        self.lr, self.b1, self.b2, self.eps, self.clip_norm = lr, beta1, beta2, eps, clip_norm
        self.m = [np.zeros_like(p) for p in params]  # running mean of gradients
        self.v = [np.zeros_like(p) for p in params]  # running mean of squared gradients
        self.t = 0

    def step(self, params, grads):
        if self.clip_norm:
            norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
            if norm > self.clip_norm:
                grads = [g * (self.clip_norm / norm) for g in grads]
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1**self.t)  # bias correction for early steps
            v_hat = self.v[i] / (1 - self.b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)  # in-place update
