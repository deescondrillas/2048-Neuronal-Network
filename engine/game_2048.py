# Lógica del juego (2048)
#   - Franco De Escondrillas | A01739410
#   - Octavio Hernández Loyo | A01739304
# Fecha: 2026-12-03

import numpy as np

def slide(matrix, turns, trace=False):  # trace=True para UI
  '''Tablero tras deslizar (sin ficha nueva), puntos ganados y trayectorias de cada ficha.
  turns: 0 izquierda, 1 arriba, 2 derecha, 3 abajo. Se gira el tablero para deslizar siempre a la izquierda.
  No modifica matrix: así el entrenador puede probar movimientos sin jugarlos.'''
  rotated = np.rot90(matrix, turns).copy()
  cells = np.rot90(np.arange(16).reshape(4, 4), turns) if trace else None
  gain, transitions = slide_left(rotated, cells)
  return np.rot90(rotated, -turns).copy(), gain, transitions

def slide_left(board, cells=None):
  '''Desliza cada fila a la izquierda (en su lugar) y suma los puntos de cada fusión.
  Con cells (índice original de cada casilla) devuelve también de dónde a dónde va cada ficha, para animar la UI.'''
  transitions, gain = [], 0
  for r, row in enumerate(board):
    tiles = row[row != 0]
    cols = np.flatnonzero(row) if cells is not None else None
    merged, i = [], 0
    while i < len(tiles):
      if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:  # dos fichas iguales se fusionan una sola vez
        merged.append(tiles[i] * 2)
        gain += int(merged[-1])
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
  return gain, transitions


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
    '''Nueva ficha en una casilla vacía al azar: 2 (90 %) o 4 (10 %)'''
    zeros = np.argwhere(self.matrix == 0)
    i, j = self.rng.choice(zeros)
    self.matrix[i][j] = 2 if self.rng.integers(10) else 4
    return i, j

  def move(self, turns, trace=False):  # trace=True para UI
    '''Juega un movimiento; False si no cambia el tablero (movimiento inválido)'''
    new_matrix, gain, transitions = slide(self.matrix, turns, trace)
    if np.array_equal(self.matrix, new_matrix):
      if trace:
        self.transitions, self.spawned = [], []
      return False
    self.matrix = new_matrix
    self.score += gain
    i, j = self.spawn()
    self.is_game_over()
    if trace:
      self.transitions = transitions
      self.spawned = [{"at": [int(i), int(j)], "value": int(self.matrix[i, j])}]
    return True

  def is_game_over(self):
    '''Termina cuando no hay casillas vacías ni dos fichas iguales vecinas'''
    m = self.matrix
    if not (m == 0).any():
      self.game_over = not ((m[:, :-1] == m[:, 1:]).any() or (m[:-1, :] == m[1:, :]).any())
