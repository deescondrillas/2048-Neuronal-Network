# Definición de la red neuronal y métodos de entrenamiento
#   - Franco De Escondrillas | A01739410
#   - Octavio Hernández Loyo | A01739304
# Fecha: 2026-12-03

import numpy as np

def encode(matrix):
  '''one-hot de 16 (vacía, 2, 4, …, 2¹⁵): 16 casillas * 16 = 256 entradas'''
  m = np.asarray(matrix)
  n = np.log2(np.maximum(m, 1)).astype(int)
  return np.eye(16)[n].reshape(*m.shape[:-2], 256)


class Network:
  def __init__(self, sizes=(256, 256, 1)):
    rng = np.random.default_rng()
    self.W = [rng.normal(0, np.sqrt(2 / n_in), (n_out, n_in)) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
    self.b = [np.zeros(n_out) for n_out in sizes[1:]]
    self.score = 0  # mejor promedio con el que se guardaron los pesos

  def forward(self, x):
    self.a = [x]
    for l, (W, b) in enumerate(zip(self.W, self.b)):
      z = self.a[-1] @ W.T + b
      self.a.append(z if l == len(self.W) - 1 else np.maximum(z, 0))  # ReLU salvo en la salida
    return self.a[-1][..., 0]

  def train(self, x, target, lr):
    delta = np.atleast_1d(self.forward(x) - target)
    for l in reversed(range(len(self.W))):
      grad_W, grad_b = np.outer(delta, self.a[l]), delta
      if l:
        delta = (self.W[l].T @ delta) * (self.a[l] > 0)
      self.W[l] -= lr * grad_W
      self.b[l] -= lr * grad_b

  def save(self, path):
    np.savez(path, score=self.score, **{f"W{l}": W for l, W in enumerate(self.W)}, **{f"b{l}": b for l, b in enumerate(self.b)})

  @classmethod
  def load(cls, path):
    data = np.load(path)
    net = cls()
    layers = range(len(data.files) // 2)
    net.W = [data[f"W{l}"] for l in layers]
    net.b = [data[f"b{l}"] for l in layers]
    net.score = float(data["score"])
    return net
