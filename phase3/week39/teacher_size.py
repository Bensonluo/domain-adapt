"""Matched teacher family without project-specific LoRA on either teacher."""

from study import SEEDS
from week38.train import train

if __name__ == "__main__":
    for seed in SEEDS:
        for arm in ("base", "baseplus"):
            train(arm, seed)
