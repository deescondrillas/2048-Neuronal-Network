import numpy as np


class Game:
  def __init__(self, seed=None):
    self.rng = np.random.default_rng(seed)
    self.reset()

  def reset(self):
    self.matrix = np.zeros((4, 4), dtype=int)
    self.game_over = False
    self.score = 0
    self.spawn()
    self.spawn()

  def spawn(self):
    zeros = np.argwhere(self.matrix == 0)
    if not zeros.size:
      return False
    i, j = self.rng.choice(zeros)
    self.matrix[i][j] = 2 if self.rng.integers(10) else 4
    return i, j

  def left(self):
    return self.move(0)

  def up(self):
    return self.move(1)

  def right(self):
    return self.move(2)

  def down(self):
    return self.move(3)

  def move(self, turns, trace=False):
    # With trace=True, self.transitions and self.spawned describe the move for the UI animation.
    rotated = np.rot90(self.matrix, turns).copy()
    cells = np.rot90(np.arange(16).reshape(4, 4), turns) if trace else None
    transitions = self.slide_left(rotated, cells)
    new_matrix = np.rot90(rotated, -turns).copy()
    if np.array_equal(self.matrix, new_matrix):
      if trace:
        self.transitions, self.spawned = [], []
      return False
    self.matrix = new_matrix
    i, j = self.spawn()
    self.status()
    if trace:
      self.transitions = transitions
      self.spawned = [{"at": [int(i), int(j)], "value": int(self.matrix[i, j])}]
    return True

  def slide_left(self, board, cells=None):
    # cells maps each rotated position to its original index; when given, tile paths are returned.
    transitions = []
    for r, row in enumerate(board):
      tiles = row[row != 0]
      cols = np.flatnonzero(row) if cells is not None else None
      merged, i = [], 0
      while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
          merged.append(tiles[i] * 2)
          self.score += merged[-1]
          size = 2
        else:
          merged.append(tiles[i])
          size = 1
        if cols is not None:
          dest = divmod(int(cells[r, len(merged) - 1]), 4)
          for c in cols[i:i + size]:
            transitions.append({"from": divmod(int(cells[r, c]), 4), "to": dest, "value": int(tiles[i]), "merged": size == 2})
        i += size
      board[r] = merged + [0] * (len(row) - len(merged))
    return transitions

  def valid_moves(self):
    # Bool per `turns`: a row slides left if a tile has a gap or an equal neighbour on its left.
    valid = np.zeros(4, dtype=bool)
    for turns in range(4):
      r = np.rot90(self.matrix, turns)
      gap = (r[:, :-1] == 0) & (r[:, 1:] != 0)
      pair = (r[:, :-1] == r[:, 1:]) & (r[:, 1:] != 0)
      valid[turns] = (gap | pair).any()
    return valid

  def status(self):
    m = self.matrix
    if not (m == 0).any():
      self.game_over = not ((m[:, :-1] == m[:, 1:]).any() or (m[:-1, :] == m[1:, :]).any())

if __name__ == "__main__":
  game = Game()
  moves = [game.right, game.down, game.up, game.left]
  while not game.game_over:
    game.rng.choice(moves)()
  print(game.matrix)
  print("score:", game.score)
