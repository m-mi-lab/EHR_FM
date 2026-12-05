"""The prefix test on complete records: each sequence model scores the sample of each task with the
demographic prefix intact, removed, and swapped with another patient's (stored as "randomised", the
name the count model's files use). Each file holds the predicted risks, the labels and the AUROC of
every patient resample.
    python -m src.experiments.prefix_test <model,model,...>
"""

import sys
import time

import numpy as np
import torch

from src import paths
from src.experiments import sample, sequence_models, task_data
from src.experiments.files import save_npz
from src.missingness import scoring
from src.training.models import CONTEXT
from src.data.dataset import PAD, PREFIX_LEN

CONDITIONS = ("intact", "removed", "randomised")


def cell_file(model, task, condition):
    return paths.PREFIX_TEST / model / f"{task}__{condition}.npz"


def with_prefix(condition, windows, donor_prefix):
    """The windows with the prefix kept, replaced by the donor's, or deleted and the gap closed."""
    if condition == "intact":
        return windows
    if condition == "randomised":
        swapped = windows.copy()
        swapped[:, :PREFIX_LEN] = donor_prefix
        return swapped
    removed = np.zeros_like(windows)
    for i, window in enumerate(windows):
        kept = window[PREFIX_LEN:][window[PREFIX_LEN:] != PAD]
        removed[i, : len(kept)] = kept
    return removed


def score(model, task, conditions, ds):
    sampled = sample.load_sample(task)
    y = sampled["y"].astype(np.int8)
    records = [ds[int(row)] for row in sampled["rows"]]
    windows = np.stack([record["code"].numpy() for record in records])
    assert np.array_equal(np.array([int(record["label"]) for record in records], np.int8), y)
    donor_prefix = windows[sampled["donor_d0"], :PREFIX_LEN]
    resamples = sample.patient_bootstrap_rows(sampled["subject_id"], task=task)
    net, _ = sequence_models.load_finetuned(model, task)
    for condition in conditions:
        started = time.time()
        p = sequence_models.predict_longest_first(
            net,
            with_prefix(condition, windows, donor_prefix),
            sequence_models.BATCH_SIZE[model],
            not model.startswith("bilstm"),
        )
        assert np.isfinite(p).all()
        labels = y.astype(np.int64)
        save_npz(
            cell_file(model, task, condition),
            p=p,
            y=y,
            boot=scoring.bootstrap_aurocs(labels, p, resamples).astype(np.float32),
        )
        print(
            f"{model} {task} {condition}: AUROC {scoring.auroc(labels, p):.4f} "
            f"{time.time() - started:.0f}s",
            flush=True,
        )
    del net
    torch.cuda.empty_cache()


def main():
    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    datasets = {}
    for model in sys.argv[1].split(","):
        window = CONTEXT[model]
        for task in sample.TASKS:
            todo = [c for c in CONDITIONS if not cell_file(model, task, c).exists()]
            if not todo:
                continue
            if (task, window) not in datasets:
                datasets[task, window] = task_data.task_dataset(task, "held_out", window)
            score(model, task, todo, datasets[task, window])
    print("finished", f"{(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
