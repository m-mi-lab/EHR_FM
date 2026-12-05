"""Per-admission predictions of the sequence models on the sample of each task under true removal,
the window cut before removal, one removal draw per cell. The cells (order and fraction removed) are
paired.cells of src/conf/config.yaml; a cell that is stored is not scored again.
    python -m src.experiments.paired_predictions <model,model,...>
"""

import sys
import time

import numpy as np
import torch

from src import config, paths
from src.experiments import sample, sequence_models, task_data
from src.experiments.files import save_npz
from src.training.models import CONTEXT

CELLS = [tuple(cell) for cell in config.study()["paired"]["cells"]]


def cell_file(model, task, order_id, fraction):
    return paths.PAIRED / model / f"{task}__{order_id}__{fraction}.npz"


def score(model, task, cells, ds, lookups):
    sampled = sample.load_sample(task)
    rows = [int(row) for row in sampled["rows"]]
    net, _ = sequence_models.load_finetuned(model, task)
    for order_id, fraction in cells:
        started = time.time()
        auroc, realized, y, p, batch_size = sequence_models.score_cell(
            net, ds, rows, order_id, fraction, 0, lookups, sequence_models.BATCH_SIZE[model]
        )
        assert np.array_equal(y.astype(np.int8), sampled["y"])
        save_npz(
            cell_file(model, task, order_id, fraction), p=p.astype(np.float32), y=y.astype(np.int8)
        )
        print(
            f"{model} {task} {order_id} {fraction}: AUROC {auroc:.4f} realized {realized:.3f} "
            f"batch {batch_size} {time.time() - started:.0f}s",
            flush=True,
        )
    del net
    torch.cuda.empty_cache()


def main():
    started = time.time()
    model_names = sys.argv[1].split(",")
    lookups = sequence_models.removal_lookups()
    datasets = {}
    for model in model_names:
        window = CONTEXT[model]
        for task in sample.TASKS:
            todo = [cell for cell in CELLS if not cell_file(model, task, *cell).exists()]
            if not todo:
                continue
            if (task, window) not in datasets:
                datasets[task, window] = task_data.task_dataset(
                    task, "held_out", window, with_events=True
                )
            score(model, task, todo, datasets[task, window], lookups)
    print("finished", f"{(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
