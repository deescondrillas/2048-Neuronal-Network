#  Franco De Escondrillas ft. Claude Code · 2026-12-01
# TD(0) afterstate learning for 2048 (experiment harness, not part of the demo).
# Board = 4x4 exponents (0 empty, 1 -> 2, 2 -> 4 ...). Rows slide via a 16^4 lookup table.

import numpy as np
import argparse, time, csv, sys


def _build_rows():
  rows = np.zeros((65536, 4), dtype=np.int8)
  gain = np.zeros(65536, dtype=np.int64)
  for idx in range(65536):
    row = [(idx >> (12 - 4 * k)) & 15 for k in range(4)]
    tiles = [t for t in row if t]
    out, g, i = [], 0, 0
    while i < len(tiles):
      if i + 1 < len(tiles) and tiles[i] == tiles[i + 1] and tiles[i] < 15:
        out.append(tiles[i] + 1); g += 1 << (tiles[i] + 1); i += 2
      else:
        out.append(tiles[i]); i += 1
    rows[idx] = out + [0] * (4 - len(out))
    gain[idx] = g
  return rows, gain

ROWS, GAIN = _build_rows()
KEY = np.array([4096, 256, 16, 1])


def after(board, a):
  '''Afterstate and merge reward of move a (0 left, 1 up, 2 right, 3 down), no spawn.'''
  view = (board, board.T, board[:, ::-1], board.T[:, ::-1])[a]
  idx = view.astype(np.int64) @ KEY
  new = ROWS[idx]
  if a == 1: new = new.T
  elif a == 2: new = new[:, ::-1]
  elif a == 3: new = new[:, ::-1].T
  return np.ascontiguousarray(new), int(GAIN[idx].sum())


def afterstates(board):
  '''All 4 afterstates; returns list of (a, board, reward) for moves that change the board.'''
  out = []
  for a in range(4):
    b, r = after(board, a)
    if not np.array_equal(b, board):
      out.append((a, b, r))
  return out


def spawn(board, rng):
  empty = np.flatnonzero(board == 0)
  board.flat[rng.choice(empty)] = 1 if rng.random() < 0.9 else 2


def new_board(rng):
  b = np.zeros((4, 4), dtype=np.int8)
  spawn(b, rng); spawn(b, rng)
  return b


def encode(boards, enc):
  boards = np.asarray(boards).reshape(-1, 16)
  if enc == "log":
    return boards / 16.0
  x = np.zeros((len(boards), 256))
  x[np.arange(len(boards))[:, None], np.arange(16) * 16 + boards] = 1
  return x


class Net:
  def __init__(self, sizes, rng):
    self.W = [rng.normal(0, np.sqrt(2 / i), (o, i)) for i, o in zip(sizes[:-1], sizes[1:])]
    self.b = [np.zeros(o) for o in sizes[1:]]
    if len(self.W) == 1:
      self.W[0][:] = 0

  def forward(self, X):
    self.a = [X]
    for l, (W, b) in enumerate(zip(self.W, self.b)):
      z = self.a[-1] @ W.T + b
      self.a.append(z if l == len(self.W) - 1 else np.maximum(z, 0))
    return self.a[-1][:, 0]

  def train(self, x, target, lr):
    '''One SGD step on (V(x) - target)^2 / 2 for a single sample.'''
    v = self.forward(x[None])[0]
    delta = np.array([[v - target]])
    for l in reversed(range(len(self.W))):
      dW, db = delta.T @ self.a[l], delta[0]
      if l:
        delta = (delta @ self.W[l]) * (self.a[l] > 0)
      self.W[l] -= lr * dW
      self.b[l] -= lr * db
    return v - target

  def save(self, path):
    np.savez(path, **{f"W{l}": w for l, w in enumerate(self.W)}, **{f"b{l}": b for l, b in enumerate(self.b)})

  @classmethod
  def load(cls, path):
    d = np.load(path)
    net = cls.__new__(cls)
    n = len([k for k in d.files if k.startswith("W")])
    net.W = [d[f"W{l}"] for l in range(n)]
    net.b = [d[f"b{l}"] for l in range(n)]
    return net


def best(net, board, enc, scale):
  opts = afterstates(board)
  if not opts:
    return None
  v = net.forward(encode([b for _, b, _ in opts], enc))
  q = np.array([r for _, _, r in opts]) / scale + v
  return opts[int(np.argmax(q))]


def play(net, rng, enc, scale, lr=0.0):
  '''One game. With lr > 0, learns V(afterstate) <- r_next + V(next afterstate).'''
  board = new_board(rng)
  score = 0
  prev = None
  while True:
    move = best(net, board, enc, scale)
    if move is None:
      if lr and prev is not None:
        net.train(encode(prev, enc)[0], 0.0, lr)
      break
    _, b, r = move
    if lr and prev is not None:
      target = r / scale + net.forward(encode(b, enc))[0]
      net.train(encode(prev, enc)[0], target, lr)
    score += r
    prev = b.copy()
    board = b.copy()
    spawn(board, rng)
  return score, 1 << int(board.max())


TILES = (256, 512, 1024, 2048, 4096, 8192)

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--hidden", type=int, nargs="*", default=[])
  p.add_argument("--encoding", default="onehot", choices=["onehot", "log"])
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument("--scale", type=float, default=1000.0, help="reward divisor")
  p.add_argument("--games", type=int, default=1000)
  p.add_argument("--every", type=int, default=500)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", required=True)
  a = p.parse_args()

  rng = np.random.default_rng(a.seed)
  inputs = 256 if a.encoding == "onehot" else 16
  net = Net([inputs, *a.hidden, 1], rng)
  f = open(a.out + ".csv", "w", newline="")
  w = csv.writer(f)
  w.writerow(["games", "avg", "max", *TILES, "secs"])
  window, start = [], time.time()
  for g in range(1, a.games + 1):
    window.append(play(net, rng, a.encoding, a.scale, a.lr))
    if g % a.every == 0:
      scores, tiles = zip(*window)
      tiles = np.array(tiles)
      rates = [round(100 * float((tiles >= t).mean()), 1) for t in TILES]
      row = [g, round(float(np.mean(scores))), int(tiles.max()), *rates, round(time.time() - start)]
      w.writerow(row); f.flush()
      print(*row, sep="\t", flush=True)
      net.save(a.out + ".npz")
      window = []


if __name__ == "__main__":
  main()
