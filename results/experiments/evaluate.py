#  Franco De Escondrillas ft. Claude Code · 2026-12-01
# Evaluate a TD value net: greedy vs 1-step expectimax (average over every 2/4 spawn).

import numpy as np
import argparse, time
from td import Net, afterstates, best, encode, spawn, new_board, TILES


def lookahead(net, board, enc, scale):
  opts = afterstates(board)
  if not opts:
    return None
  boards, owner, weight = [], [], []
  for k, (_, b, _) in enumerate(opts):
    empty = np.flatnonzero(b == 0)
    for c in empty:
      for t, p in ((1, 0.9), (2, 0.1)):
        s = b.copy(); s.flat[c] = t
        for _, b2, r2 in afterstates(s):
          boards.append(b2); owner.append((k, c, t)); weight.append(r2)
  q = np.array([r / scale for _, _, r in opts])
  if boards:
    v = net.forward(encode(boards, enc)) + np.array(weight) / scale
    best_next = {}
    for key, val in zip(owner, v):
      best_next[key] = max(best_next.get(key, -np.inf), val)
    for k, (_, b, _) in enumerate(opts):
      n = (b == 0).sum()
      q[k] += sum((0.9 if t == 1 else 0.1) * val for (kk, c, t), val in best_next.items() if kk == k) / n
  return opts[int(np.argmax(q))]


def run(net, games, seed, enc, scale, search):
  rng = np.random.default_rng(seed)
  scores, tiles = [], []
  for _ in range(games):
    board, score = new_board(rng), 0
    while (move := (lookahead if search else best)(net, board, enc, scale)) is not None:
      _, b, r = move
      score += r
      board = b.copy(); spawn(board, rng)
    scores.append(score); tiles.append(1 << int(board.max()))
  tiles = np.array(tiles)
  return np.mean(scores), {t: round(100 * float((tiles >= t).mean()), 1) for t in TILES}


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("weights")
  p.add_argument("--games", type=int, default=100)
  p.add_argument("--encoding", default="onehot")
  p.add_argument("--scale", type=float, default=1000.0)
  p.add_argument("--search", action="store_true")
  a = p.parse_args()
  t = time.time()
  avg, rates = run(Net.load(a.weights), a.games, 12345, a.encoding, a.scale, a.search)
  print(f"{a.weights}\t{'expectimax' if a.search else 'greedy'}\tavg {avg:.0f}\t{rates}\t{time.time() - t:.0f}s", flush=True)
