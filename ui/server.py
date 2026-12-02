from websockets.asyncio.server import serve
from http import HTTPStatus
from pathlib import Path
import numpy as np
import asyncio
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.game_2048 import Game  # noqa: E402
from nn.network import Network  # noqa: E402
from nn.trainer import choose  # noqa: E402

HOST, PORT = "127.0.0.1", 8000
PAGE = Path(__file__).parent / "index.html"
MODEL = ROOT / "models" / "best_model.npz"
TURNS = {"left": 0, "up": 1, "right": 2, "down": 3}


def tiles_of(matrix):
  return [{"at": [int(r), int(c)], "value": int(matrix[r, c])} for r, c in np.argwhere(matrix)]


def state(game, moved=False, transitions=(), spawn=(), ai=None):
  return json.dumps({
    "ai": ai,
    "matrix": game.matrix.tolist(),
    "score": int(game.score),
    "game_over": bool(game.game_over),
    "moved": moved,
    "transitions": list(transitions),
    "spawn": list(spawn),
  })


def step(game, action, net=None):
  # One move in, one UI update out; "ai" lets the network pick the move.
  if action == "reset":
    game.reset()
    return state(game, spawn=tiles_of(game.matrix))
  if action == "ai":
    valid = game.valid_moves()
    if not valid.any():
      return state(game)
    action = list(TURNS)[choose(net, game, valid)]
  moved = game.move(TURNS[action], trace=True)
  return state(game, moved, game.transitions, game.spawned, ai=action)


def http(connection, request):
  if request.path == "/ws":
    return None
  if request.path != "/":
    return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")
  response = connection.respond(HTTPStatus.OK, PAGE.read_text())
  del response.headers["Content-Type"]
  response.headers["Content-Type"] = "text/html; charset=utf-8"
  return response


def load_model():
  # Per connection, so a page reload picks up weights saved by a running train.py.
  try:
    return Network.load(MODEL)
  except (OSError, KeyError, ValueError):
    return None


async def play(ws):
  game, net = Game(), load_model()
  await ws.send(json.dumps({"model": net is not None}))
  await ws.send(state(game, spawn=tiles_of(game.matrix)))
  async for message in ws:
    action = json.loads(message).get("action")
    if action == "reset" or action in TURNS or (action == "ai" and net):
      await ws.send(step(game, action, net))


async def main():
  async with serve(play, HOST, PORT, process_request=http) as server:
    print(f"http://{HOST}:{PORT}", flush=True)
    await server.serve_forever()


if __name__ == "__main__":
  asyncio.run(main())
