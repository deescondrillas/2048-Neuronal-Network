from nn.network import Network, encode
from engine.game_2048 import Game
import numpy as np
import time


def choose(net, game, valid=None):
  # Best-ranked move that changes the board; never stalls on an illegal top choice.
  valid = game.valid_moves() if valid is None else valid
  q = net.forward(encode(game.matrix)[None])[0]
  return int(np.argmax(np.where(valid, q, -np.inf)))


def reward(gain, ended):
  # log2 keeps a 2048 merge (~11) from drowning out the many small merges that lead to it.
  return -1.0 if ended else np.log2(gain + 1) / 16


class Replay:

  def __init__(self, capacity, rng):
    self.capacity, self.rng = capacity, rng
    self.s = np.zeros((capacity, 16))
    self.a = np.zeros(capacity, dtype=int)
    self.r = np.zeros(capacity)
    self.s2 = np.zeros((capacity, 16))
    self.done = np.zeros(capacity, dtype=bool)
    self.valid2 = np.zeros((capacity, 4), dtype=bool)
    self.size = self.head = 0

  def add(self, s, a, r, s2, done, valid2):
    i = self.head
    self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i], self.valid2[i] = s, a, r, s2, done, valid2
    self.head = (i + 1) % self.capacity
    self.size = min(self.size + 1, self.capacity)

  def sample(self, n):
    i = self.rng.integers(self.size, size=n)
    return self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i], self.valid2[i]


class DQNTrainer:

  def __init__(self, net=None, seed=None, gamma=0.95, lr=1e-4, batch=64, buffer=50_000,
               warmup=2_000, train_every=4, sync_every=2_000,
               eps_start=1.0, eps_end=0.02, eps_decay_games=500):
    self.rng = np.random.default_rng(seed)
    self.net = net or Network(seed=seed, optimizer="adam", clip=10.0)
    self.target = self.net.copy()
    self.replay = Replay(buffer, self.rng)
    self.game = Game(seed=seed)
    self.gamma, self.lr, self.batch = gamma, lr, batch
    self.warmup, self.train_every, self.sync_every = warmup, train_every, sync_every
    self.eps_start, self.eps_end, self.eps_decay_games = eps_start, eps_end, eps_decay_games
    self.steps = self.games = 0

  @property
  def epsilon(self):
    frac = min(1.0, self.games / self.eps_decay_games)
    return self.eps_start + frac * (self.eps_end - self.eps_start)

  def play_game(self):
    game = self.game
    game.reset()
    losses = []
    valid = game.valid_moves()
    while not game.game_over and valid.any():
      s = encode(game.matrix)
      if self.rng.random() < self.epsilon:
        a = int(self.rng.choice(np.flatnonzero(valid)))
      else:
        a = choose(self.net, game, valid)
      before = game.score
      game.move(a)
      valid = game.valid_moves()
      done = game.game_over or not valid.any()
      self.replay.add(s, a, reward(game.score - before, done), encode(game.matrix), done, valid)
      self.steps += 1
      if self.replay.size >= self.warmup and self.steps % self.train_every == 0:
        losses.append(self.learn())
      if self.steps % self.sync_every == 0:
        self.target = self.net.copy()
    self.games += 1
    return int(game.score), int(game.matrix.max()), float(np.mean(losses)) if losses else None

  def learn(self):
    s, a, r, s2, done, valid2 = self.replay.sample(self.batch)
    # Double DQN: the online net picks the next move, the target net values it.
    best = np.argmax(np.where(valid2, self.net.forward(s2), -np.inf), axis=1)
    q_next = self.target.forward(s2)[np.arange(len(best)), best]
    targets = r + self.gamma * np.where(done, 0.0, q_next)
    return self.net.train_batch(s, a, targets, self.lr)

  def train(self, games, log_every=50, eval_games=20, save_path=None, log=print):
    best_avg = -1
    window, start = [], time.time()
    for _ in range(games):
      window.append(self.play_game())
      if self.games % log_every:
        continue
      scores, tiles, losses = zip(*window)
      losses = [x for x in losses if x is not None]
      ev = evaluate(self.net, eval_games, seed=self.games)
      log(f"game {self.games:>6} | eps {self.epsilon:.2f} | train avg {np.mean(scores):>7.0f} "
          f"max {max(scores):>6} | eval avg {ev['avg']:>7.0f} max tile {ev['max_tile']:>5} "
          f"| tiles {ev['tiles']} | loss {np.mean(losses) if losses else float('nan'):.4f} "
          f"| {time.time() - start:.0f}s")
      if save_path and ev["avg"] > best_avg:
        best_avg = ev["avg"]
        self.net.save(save_path)
        log(f"  saved {save_path} (eval avg {best_avg:.0f})")
      window = []
    return best_avg


def evaluate(net, games=20, seed=None, policy=None):
  # Greedy play, no exploration. policy=None uses the net; pass "random" for a baseline.
  rng = np.random.default_rng(seed)
  game = Game(seed=seed)
  scores, tiles = [], []
  for _ in range(games):
    game.reset()
    valid = game.valid_moves()
    while not game.game_over and valid.any():
      a = int(rng.choice(np.flatnonzero(valid))) if policy == "random" else choose(net, game, valid)
      game.move(a)
      valid = game.valid_moves()
    scores.append(int(game.score))
    tiles.append(int(game.matrix.max()))
  counts = dict(zip(*np.unique(tiles, return_counts=True)))
  return {
    "avg": float(np.mean(scores)),
    "max": max(scores),
    "max_tile": max(tiles),
    "tiles": {int(k): int(v) for k, v in sorted(counts.items())},
  }
