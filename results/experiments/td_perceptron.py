#  Franco De Escondrillas ft. Claude Code · 2026-12-01
# Same TD training as td.py, but the network is a list of layers of Perceptron objects.
# Used only to measure speed and check it learns the same as the matrix version.

import argparse, time
import numpy as np
import td


class Perceptron:
  def __init__(self, w, b, relu):
    self.w, self.b, self.relu = w, b, relu

  def forward(self, x):
    z = self.w @ x + self.b
    return max(z, 0.0) if self.relu else z


class PerceptronNet:
  def __init__(self, sizes, rng):
    ref = td.Net(sizes, rng)  # same init as the matrix net for the same seed
    last = len(ref.W) - 1
    self.layers = [[Perceptron(W[i].copy(), b[i], l != last) for i in range(len(W))]
                   for l, (W, b) in enumerate(zip(ref.W, ref.b))]

  def one(self, x):
    self.a = [x]
    for layer in self.layers:
      self.a.append(np.array([p.forward(self.a[-1]) for p in layer]))
    return self.a[-1][0]

  def forward(self, X):
    return np.array([self.one(x) for x in X])

  def train(self, x, target, lr):
    err = self.one(x) - target
    deltas = [err]
    for l in reversed(range(len(self.layers))):
      inputs = self.a[l]
      back = np.zeros(len(inputs))
      for p, d in zip(self.layers[l], deltas):
        back += d * p.w
        p.w -= lr * d * inputs
        p.b -= lr * d
      deltas = back * (inputs > 0)
    return err


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--hidden", type=int, nargs="*", default=[64])
  p.add_argument("--games", type=int, default=200)
  a = p.parse_args()
  for cls in (td.Net, PerceptronNet):
    rng = np.random.default_rng(0)
    net = cls([256, *a.hidden, 1], rng)
    t, scores = time.time(), []
    for _ in range(a.games):
      scores.append(td.play(net, rng, "onehot", 1000.0, 0.01)[0])
    print(f"{cls.__name__:14} hidden {a.hidden}: {a.games} games in {time.time() - t:.1f}s, avg {np.mean(scores):.0f}, last scores {scores[-3:]}", flush=True)
