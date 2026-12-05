"""Loading a fine-tuned sequence model and running it on token windows."""

import numpy as np
import torch

from src import config, paths
from src.missingness import orders, scoring
from src.training import models
from src.data.dataset import PAD, load_vocab

BATCH_SIZE = {name: settings["eval_batch_size"] for name, settings in config.models().items()}


def removal_lookups():
    return orders.token_lookups(*load_vocab())


def load_finetuned(model, task):
    """The fine-tuned model of a task on the GPU, and the hash of its parameter names."""
    return models.load_finetuned(paths.CHECKPOINTS / f"{model}_ft" / task / "best.pt")


def score_cell(net, ds, rows, order_id, fraction, draw, lookups, batch_size):
    """One cell scored by the sweep's own code on the given rows; the batch is halved to fit."""
    cell = (orders.ORDERS[order_id], fraction, draw)
    while True:
        try:
            auroc, _, realized, y, p = scoring.score_cell(
                net,
                ds,
                "cuda",
                *cell,
                lookups,
                batch_size=batch_size,
                max_len=ds.max_len,
                rows=rows,
            )
            return auroc, realized, y, p, batch_size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size //= 2
            assert batch_size >= 1
            print("OOM, batch ->", batch_size, flush=True)


@torch.no_grad()
def predict(net, windows, batch_size):
    """Probabilities for full-length windows in the given order; the batch is halved to fit."""
    codes = torch.from_numpy(windows.astype(np.int64))
    while True:
        try:
            parts = [
                torch.sigmoid(
                    net.forward_clf(
                        codes[start : start + batch_size].to("cuda"),
                        (codes[start : start + batch_size] != PAD).long().to("cuda"),
                    )
                )
                .float()
                .cpu()
                .numpy()
                for start in range(0, len(codes), batch_size)
            ]
            return np.concatenate(parts).astype(np.float32), batch_size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size //= 2
            assert batch_size >= 1


@torch.no_grad()
def predict_longest_first(net, windows, batch_size, trim):
    """Probabilities with the longest records first. With `trim` each batch is cut to its longest
    record (never for the BiLSTMs, which read the padding); a batch that does not fit is halved."""
    mask = (windows != PAD).astype(np.int64)
    order = np.argsort(-mask.sum(1), kind="stable")
    p = np.empty(len(windows), np.float32)

    def run(rows):
        width = max(1, int(mask[rows].sum(1).max())) if trim else windows.shape[1]
        try:
            return (
                torch.sigmoid(
                    net.forward_clf(
                        torch.from_numpy(windows[rows][:, :width]).to("cuda"),
                        torch.from_numpy(mask[rows][:, :width]).to("cuda"),
                    )
                )
                .float()
                .cpu()
                .numpy()
            )
        except torch.cuda.OutOfMemoryError:
            assert len(rows) > 1
            torch.cuda.empty_cache()
            half = len(rows) // 2
            return np.concatenate([run(rows[:half]), run(rows[half:])])

    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        p[rows] = run(rows)
    return p
