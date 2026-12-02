from nn.trainer import DQNTrainer, evaluate
from nn.network import Network
from pathlib import Path
import argparse

MODEL = Path(__file__).parent / "models" / "best_model.npz"


def main():
  p = argparse.ArgumentParser(description="Train the 2048 DQN headless.")
  p.add_argument("--games", type=int, default=1000)
  p.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--log-every", type=int, default=50)
  p.add_argument("--eps-decay", type=int, default=None, help="games until exploration bottoms out (default: half of --games)")
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--resume", action="store_true", help=f"continue from {MODEL.name}")
  p.add_argument("--out", type=Path, default=MODEL)
  args = p.parse_args()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  if args.resume:
    net = Network.load(args.out, optimizer="adam", clip=10.0)
  else:
    net = Network((16, *args.hidden, 4), seed=args.seed, optimizer="adam", clip=10.0)

  baseline = evaluate(None, 50, seed=0, policy="random")
  print(f"random baseline: avg {baseline['avg']:.0f} | tiles {baseline['tiles']}")

  trainer = DQNTrainer(net, seed=args.seed, lr=args.lr,
                       eps_start=0.1 if args.resume else 1.0,
                       eps_decay_games=args.eps_decay or max(1, args.games // 2))
  best = trainer.train(args.games, log_every=args.log_every, save_path=args.out)
  print(f"best eval avg {best:.0f} -> {args.out}")


if __name__ == "__main__":
  main()
