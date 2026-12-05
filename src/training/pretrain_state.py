"""Whether a model's pretraining is new, unfinished, finished or broken.

    python -m src.training.pretrain_state <model>

pretrain.py leaves no end marker, so its stopping rule is replayed over history.json.
"""

import json
import sys

from src import config, paths

TRAINING = config.load("train/pretrain")
EPOCHS, PATIENCE = TRAINING["epochs"], TRAINING["patience"]
LR_PATIENCE, MIN_LR = TRAINING["lr_patience"], TRAINING["min_lr"]


def state(model):
    """The stopping rule of pretrain.main with the settings of src/conf/train/pretrain.yaml. Unfinished means
    that --resume 1 can continue the run, broken that its files do not allow it."""
    run = paths.CHECKPOINTS / f"{model}_pretrain"
    history, best, last = (run / name for name in ("history.json", "best.pt", "last.pt"))
    if not (history.exists() or best.exists() or last.exists()):
        return "new"
    if history.exists():
        lowest, bad = 1e9, 0
        for epoch in json.loads(history.read_text()):
            if epoch["val_loss"] < lowest - 1e-4:
                lowest, bad = epoch["val_loss"], 0
            else:
                bad += 1
        stopped = bad >= PATIENCE or (epoch["lr"] <= MIN_LR * 1.01 and bad >= LR_PATIENCE)
        if stopped or epoch["epoch"] + 1 >= EPOCHS:
            return "finished"
    return "unfinished" if last.exists() or (best.exists() and history.exists()) else "broken"


if __name__ == "__main__":
    print(state(sys.argv[1]))
