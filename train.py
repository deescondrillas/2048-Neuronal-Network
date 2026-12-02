# Entrenamiento del modelo
#   - Franco De Escondrillas | A01739410
#   - Octavio Hernández Loyo | A01739304
# Fecha: 2026-12-03

from nn.network import Network
from nn.trainer import train
from pathlib import Path
import argparse

HIDDEN = [256]  # neuronas por capa oculta (una capa ancha funcionó mejor que varias)
LR = 0.01       # tasa de aprendizaje inicial (baja a LR/10 al final)
WEIGHTS = Path(__file__).parent / "results" / "weights.npz"


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--games", type=int, default=1000)
  p.add_argument("--resume", action="store_true", help="continuar desde results/weights.npz")
  args = p.parse_args()
  if args.resume:
    train(Network.load(WEIGHTS), args.games, LR / 10, WEIGHTS)
  else:
    train(Network((256, *HIDDEN, 1)), args.games, LR, WEIGHTS)
