"""The settings in src/conf, and what the launchers ask about them.

python -m src.config pretrain_gpu_gb <model>
python -m src.config window_length_runs
python -m src.config tasks
python -m src.config path <a location named in src/paths.py, for example checkpoints>
"""

import sys
from functools import lru_cache
from pathlib import Path

from omegaconf import OmegaConf

CONF = Path(__file__).resolve().parent / "conf"


@lru_cache(maxsize=None)
def load(name):
    """One file of src/conf as plain dictionaries and lists, for example load("train/pretrain")."""
    return OmegaConf.to_container(OmegaConf.load(CONF / f"{name}.yaml"), resolve=True)


def folder(group):
    """Every file of one folder of src/conf, by file name, in the order of the file names."""
    return {
        file.stem: load(f"{group}/{file.stem}") for file in sorted((CONF / group).glob("*.yaml"))
    }


def study():
    """The tasks, the fourteen models, the removal settings and the sample sizes."""
    return load("config")


def models():
    return folder("model")


def removal_orders():
    return {order["id"]: order for order in folder("missingness").values()}


def pretrain_settings(model):
    """Every setting of a model's pretraining, under the names pretrain.py uses."""
    settings = models()[model]
    training = {**load("train/pretrain"), **settings.get("pretrain", {})}
    window, batch = settings["context"], settings["batch_size"]
    accumulation = training["tokens_per_step"] // (batch * window)
    assert batch * accumulation * window == training["tokens_per_step"], model
    shared = (
        "epochs patience lr_patience lr min_lr warmup beta2 adam_eps amp seed log_every val_every"
    )
    return {
        "d": settings["d"],
        "layers": settings["layers"],
        "heads": settings["heads"],
        "dropout": settings["dropout"],
        "wd": settings["weight_decay"],
        "max_len": window,
        "bs": batch,
        "accum": accumulation,
        **{name: training[name] for name in shared.split()},
    }


def finetune_settings(model):
    """Every setting of a model's fine-tuning, under the names finetune.py uses."""
    training = load("train/finetune")
    return {
        "max_len": models()[model]["context"],
        "bs": training["batch_size"],
        **{name: training[name] for name in "epochs patience lr accum dropout amp seed".split()},
    }


def window_length_runs():
    """One line per model of the window-length test: its name, then its own window and the cut."""
    test = study()["window_length"]
    lines = []
    for model in test["models"]:
        lengths = sorted({models()[model]["context"], test["cut_to"]}, reverse=True)
        lines.append(f"{model} {','.join(str(length) for length in lengths)}")
    return "\n".join(lines)


def main():
    command, arguments = sys.argv[1], sys.argv[2:]
    if command == "pretrain_gpu_gb":
        print(models()[arguments[0]]["pretrain_gpu_gb"])
    elif command == "window_length_runs":
        print(window_length_runs())
    elif command == "tasks":
        print(" ".join(study()["tasks"]))
    elif command == "path":
        from src import paths

        print(getattr(paths, arguments[0].upper()))
    else:
        sys.exit(f"unknown command {command}")


if __name__ == "__main__":
    main()
