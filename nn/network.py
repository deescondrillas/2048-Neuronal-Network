import numpy as np


def encode(matrix):
  # Tiles span 2..2^16, so log2/16 keeps every input in [0, 1]. Works on one board or a stack.
  m = np.asarray(matrix)
  x = np.zeros(m.shape, dtype=float)
  nz = m > 0
  x[nz] = np.log2(m[nz]) / 16
  return x.reshape(*m.shape[:-2], 16)


def relu(z):
  return np.maximum(0, z)


def relu_grad(z):
  return (z > 0).astype(float)


def linear(z):
  return z


def huber(pred, target, delta=1.0):
  # Quadratic near the target, linear far from it: large rewards can't blow up the gradient.
  d = pred - target
  small = np.abs(d) <= delta
  loss = np.where(small, 0.5 * d ** 2, delta * (np.abs(d) - 0.5 * delta))
  return loss.mean(), np.clip(d, -delta, delta)


class Perceptron:
  # One neuron: a view onto one row of its layer, so edits here change the Network.

  def __init__(self, w, b, activation=relu):
    self.w = w
    self.b = b
    self.activation = activation

  def forward(self, x):
    return self.activation(self.w @ x + self.b[0])

  def grad(self, x, delta):
    # delta is dLoss/dz for this neuron; returns (dLoss/dw, dLoss/db).
    return delta * x, delta

  def __repr__(self):
    return f"Perceptron(inputs={self.w.size}, |w|={np.linalg.norm(self.w):.3f}, b={self.b[0]:.3f})"


class Network:

  def __init__(self, sizes=(16, 128, 128, 4), seed=None, optimizer="sgd", clip=None):
    self.sizes = tuple(sizes)
    self.rng = np.random.default_rng(seed)
    # He init: variance 2/n_in keeps ReLU activations from shrinking or exploding layer by layer.
    self.W = [self.rng.normal(0, np.sqrt(2 / n_in), (n_out, n_in)) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
    self.b = [np.zeros(n_out) for n_out in sizes[1:]]
    self.optimizer = optimizer
    self.clip = clip
    if optimizer == "adam":
      self.t = 0
      self.m = [np.zeros_like(p) for p in self.W + self.b]
      self.v = [np.zeros_like(p) for p in self.W + self.b]

  @property
  def depth(self):
    return len(self.W)

  def forward(self, X):
    # X: (B, 16) -> (B, 4) raw Q-values. Keeps z and a for backward.
    self.a, self.z = [X], []
    for l in range(self.depth):
      z = self.a[-1] @ self.W[l].T + self.b[l]
      self.z.append(z)
      self.a.append(z if l == self.depth - 1 else relu(z))
    return self.a[-1]

  def predict(self, matrix):
    return int(np.argmax(self.forward(encode(matrix)[None])[0]))

  def rank(self, matrix):
    # Moves from best to worst, for falling back when the best move changes nothing.
    return np.argsort(-self.forward(encode(matrix)[None])[0])

  def backward(self, dout):
    # dout: dLoss/dOutput (B, 4). Fills self.dW and self.db with batch-mean gradients.
    B = dout.shape[0]
    self.dW = [None] * self.depth
    self.db = [None] * self.depth
    delta = dout
    for l in reversed(range(self.depth)):
      self.dW[l] = delta.T @ self.a[l] / B
      self.db[l] = delta.mean(axis=0)
      if l:
        delta = (delta @ self.W[l]) * relu_grad(self.z[l - 1])

  def step(self, lr):
    grads = self.dW + self.db
    if self.clip:
      norm = np.sqrt(sum((g ** 2).sum() for g in grads))
      if norm > self.clip:
        grads = [g * self.clip / norm for g in grads]
    if self.optimizer == "adam":
      grads = self.adam(grads)
    for p, g in zip(self.W + self.b, grads):
      p -= lr * g

  def adam(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
    # Per-weight step size from running gradient mean (m) and variance (v), bias-corrected.
    self.t += 1
    out = []
    for m, v, g in zip(self.m, self.v, grads):
      m *= beta1
      m += (1 - beta1) * g
      v *= beta2
      v += (1 - beta2) * g ** 2
      m_hat = m / (1 - beta1 ** self.t)
      v_hat = v / (1 - beta2 ** self.t)
      out.append(m_hat / (np.sqrt(v_hat) + eps))
    return out

  def train_batch(self, X, actions, targets, lr=1e-3):
    # Q-learning style: only the taken action's output has a target; the other three get no gradient.
    out = self.forward(X)
    rows = np.arange(len(actions))
    loss, g = huber(out[rows, actions], targets)
    dout = np.zeros_like(out)
    dout[rows, actions] = g
    self.backward(dout)
    self.step(lr)
    return loss

  def neuron(self, layer, i):
    activation = linear if layer == self.depth - 1 else relu
    return Perceptron(self.W[layer][i], self.b[layer][i:i + 1], activation)

  def copy(self):
    clone = Network(self.sizes, optimizer=self.optimizer, clip=self.clip)
    clone.W = [w.copy() for w in self.W]
    clone.b = [b.copy() for b in self.b]
    return clone

  def save(self, path):
    params = {f"W{l}": w for l, w in enumerate(self.W)} | {f"b{l}": b for l, b in enumerate(self.b)}
    np.savez(path, sizes=np.array(self.sizes), **params)

  @classmethod
  def load(cls, path, **kwargs):
    data = np.load(path)
    net = cls(tuple(int(n) for n in data["sizes"]), **kwargs)
    net.W = [data[f"W{l}"] for l in range(net.depth)]
    net.b = [data[f"b{l}"] for l in range(net.depth)]
    return net
