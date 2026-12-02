# Definición de la red neuronal y métodos de entrenamiento
#   - Franco De Escondrillas | A01739410
#   - Octavio Hernández Loyo | A01739304
# Fecha: 2026-12-03

import numpy as np

def encode(matrix):
  '''one-hot de 16 (vacía, 2, 4, …, 2¹⁵): 16 casillas * 16 = 256 entradas.
  Cada valor de ficha tiene su propia entrada (con log2(ficha)/16 como entrada la red no aprendió).
  Acepta un tablero (4, 4) o varios (n, 4, 4).'''
  m = np.asarray(matrix)
  n = np.log2(np.maximum(m, 1)).astype(int)
  return np.eye(16)[n].reshape(*m.shape[:-2], 256)


class Network:
  '''Perceptrón multicapa: 256 entradas → capas ocultas ReLU → 1 salida lineal.
  La salida es el valor del tablero: cuántos puntos (/ SCALE) espera ganar desde ahí.'''

  def __init__(self, sizes=(256, 256, 1)):
    rng = np.random.default_rng()
    self.W = [rng.normal(0, np.sqrt(2 / n_in), (n_out, n_in)) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
    self.b = [np.zeros(n_out) for n_out in sizes[1:]]
    self.score = 0

  def forward(self, x):
    '''Valor de un tablero codificado (256,) o de varios (n, 256).
    Guarda las activaciones de cada capa en self.a para usarlas en train.'''
    self.a = [x]
    for l, (W, b) in enumerate(zip(self.W, self.b)):
      z = self.a[-1] @ W.T + b
      self.a.append(z if l == len(self.W) - 1 else np.maximum(z, 0))  # ReLU salvo en la salida
    return self.a[-1][..., 0]

  def train(self, x, target, lr):
    '''Un paso de descenso de gradiente sobre (V(x) - objetivo)² / 2, para un tablero.
    Retropropagación: delta es dError/dz de cada capa, empezando por la salida.'''
    delta = np.atleast_1d(self.forward(x) - target)
    for l in reversed(range(len(self.W))):
      grad_W, grad_b = np.outer(delta, self.a[l]), delta
      if l:
        delta = (self.W[l].T @ delta) * (self.a[l] > 0)  # derivada de ReLU: 1 si estaba activa
      self.W[l] -= lr * grad_W
      self.b[l] -= lr * grad_b

  def save(self, path):
    '''Guarda los pesos y el mejor promedio, para que --resume no los reemplace por unos peores'''
    np.savez(path, score=self.score, **{f"W{l}": W for l, W in enumerate(self.W)}, **{f"b{l}": b for l, b in enumerate(self.b)})

  @classmethod
  def load(cls, path):
    '''Las capas se deducen de las matrices guardadas (score, W0, b0, W1, b1, …)'''
    data = np.load(path)
    net = cls()
    layers = range(len(data.files) // 2)
    net.W = [data[f"W{l}"] for l in layers]
    net.b = [data[f"b{l}"] for l in layers]
    net.score = float(data["score"])
    return net
