#!/usr/bin/env python3
"""Train scFPT from a JSON configuration file."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfpt.config import scFPTConfig
from scfpt.trainer import train_scfpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train scFPT on a perturbation benchmark.")
    parser.add_argument("--config", type=Path, required=True, help="Path to JSON config file.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Optional override for output run directory.")
    parser.add_argument("--device", type=str, default=None, help="Optional override for device (cuda or cpu).")
    args = parser.parse_args()

    cfg = scFPTConfig.from_json(args.config)
    if args.run_dir is not None:
        cfg.run_dir = str(args.run_dir)
    if args.device is not None:
        cfg.train.device = args.device

    ckpt_path = train_scfpt(cfg)
    print(f"Training complete. Final checkpoint saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
