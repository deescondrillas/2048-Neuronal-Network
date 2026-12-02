# Archivo
#   - Franco De Escondrillas | A01739410
#   - Octavio Hernández Loyo | A01739304
# Fecha: 2026-12-03

from game_2048 import Game, slide
from network import encode
import numpy as np
import time

SCALE = 1000  # puntos → escala de la red


def afterstates(matrix):
  options = []
  for turns in range(4):
    after, gain, _ = slide(matrix, turns)
    if not np.array_equal(after, matrix):
      options.append((turns, after, gain))
  return options

def values(net, options):
  return np.array([gain for _, _, gain in options]) / SCALE + net.forward(encode([after for _, after, _ in options]))

def expected(net, after):
  empty = np.argwhere(after == 0)
  total = 0.0
  for i, j in empty:
    for tile, p in ((2, 0.9), (4, 0.1)):
      board = after.copy()
      board[i, j] = tile
      options = afterstates(board)
      total += p * (values(net, options).max() if options else 0.0)
  return total / len(empty)

def choose(net, matrix, lookahead=True):
  options = afterstates(matrix)
  if not options:
    return None
  if lookahead:
    q = [gain / SCALE + expected(net, after) for _, after, gain in options]
  else:
    q = values(net, options)
  return options[int(np.argmax(q))]

def train(net, games, lr, path, every=500):
  game, scores, tiles, start = Game(), [], [], time.time()
  every = min(every, games)
  for n in range(1, games + 1):
    rate = lr * (1 - 0.9 * n / games)  # baja de lr a lr/10
    game.reset()
    prev = None
    while move := choose(net, game.matrix, lookahead=False):
      turns, after, gain = move
      if prev is not None:
        net.train(encode(prev), gain / SCALE + net.forward(encode(after)), rate)
      prev = after
      game.move(turns)
    net.train(encode(prev), 0.0, rate)
    scores.append(game.score)
    tiles.append(game.matrix.max())
    if n % every == 0:
      avg, reached = np.mean(scores), 100 * np.mean(np.array(tiles) >= 2048)
      print(f"juego {n:>6} | promedio {avg:>6.0f} | 2048 en {reached:5.1f} % | máx {max(tiles):>5} | {time.time() - start:>5.0f} s", flush=True)
      if avg > net.score:
        net.score = avg
        net.save(path)
      scores, tiles = [], []
