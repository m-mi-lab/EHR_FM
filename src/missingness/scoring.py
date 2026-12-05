"""Scoring a model on records after removal: the AUROC and its bootstrap, the removal from one
record, and one cell of a sweep (one order, one fraction removed, one draw)."""

import hashlib

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.dataset import PREFIX_LEN
from src.missingness.orders import eligible_and_score
from src.missingness.removal import (
    apply_removal,
    check_removal,
    burst_mask,
    keep_mask,
)


def auroc(y, scores):
    """Mann-Whitney AUROC with tie-averaged ranks; equals roc_auc_score."""
    ranks = rankdata(scores)
    n_positive = y.sum()
    n_negative = len(y) - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    rank_sum = ranks[y == 1].sum() - n_positive * (n_positive + 1) / 2
    return float(rank_sum / (n_positive * n_negative))


def bootstrap_aurocs(y, p, resamples):
    """AUROC of every bootstrap resample, unsummarised, so that the difference between two cells
    can be taken resample by resample."""
    aurocs = np.full(len(resamples), np.nan)
    for j, rows in enumerate(resamples):
        labels = y[rows]
        if labels.min() == labels.max():
            continue
        aurocs[j] = auroc(labels, p[rows])
    return aurocs


def remove_from_record(record, order, fraction, rng, lookups, max_len):
    """One record under one order: (codes, mask, share removed). The share is None when there was
    nothing to remove."""
    codes = record["code"].numpy()
    valid = record["mask"].numpy().astype(bool)
    events = (
        record["ev_start"],
        record["ev_time_us"],
        record["t_prev_us"],
        lookups.time_id_of_bin,
        lookups.time_ids,
        PREFIX_LEN,
    )
    eligible, score = eligible_and_score(order, codes, valid, lookups)
    if not (fraction > 0 and eligible.sum() > 0):
        new_codes, new_mask, _ = apply_removal(codes, valid.copy(), max_len, *events)
        return new_codes, new_mask, None
    if order.mean_run:
        keep = burst_mask(valid, eligible, fraction, rng, order.mean_run)
    else:
        keep = keep_mask(
            valid, fraction=fraction, beta=order.beta, score=score, eligible=eligible, rng=rng
        )
    new_codes, new_mask, _ = apply_removal(codes, keep, max_len, *events)
    share = check_removal(
        codes, valid, eligible, keep, new_codes, lookups.time_ids, PREFIX_LEN, fraction
    )
    return new_codes, new_mask, share


def cell_generator(order, fraction, draw):
    """The random generator of one cell; its seed is a hash of order, fraction, beta and draw."""
    seed = f"{order.id}|{round(fraction, 3)}|{round(order.beta, 3)}|{draw}".encode()
    return np.random.default_rng(int(hashlib.sha256(seed).hexdigest()[:8], 16))


@torch.no_grad()
def score_cell(
    model, dataset, device, order, fraction, draw, lookups, batch_size=64, max_len=512, rows=None
):
    """Score the records of the dataset, or only the given rows, under one order, fraction and
    draw: (AUROC, AUPRC, mean share removed, labels, predictions). The dataset must have been built
    with with_events."""
    rng = cell_generator(order, fraction, draw)
    labels, predictions, shares = [], [], []
    batch_codes, batch_masks, batch_labels = [], [], []

    def score_batch():
        if not batch_codes:
            return
        codes = torch.from_numpy(np.stack(batch_codes)).to(device)
        masks = torch.from_numpy(np.stack(batch_masks)).to(device)
        predictions.append(torch.sigmoid(model.forward_clf(codes, masks)).cpu().numpy())
        labels.append(np.array(batch_labels))
        batch_codes.clear()
        batch_masks.clear()
        batch_labels.clear()

    for i in range(len(dataset)) if rows is None else rows:
        record = dataset[i]
        codes, mask, share = remove_from_record(record, order, fraction, rng, lookups, max_len)
        if share is not None:
            shares.append(share)
        batch_codes.append(codes)
        batch_masks.append(mask)
        batch_labels.append(record["label"].item())
        if len(batch_codes) == batch_size:
            score_batch()
    score_batch()
    y = np.concatenate(labels)
    p = np.concatenate(predictions)
    return (
        float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        float(average_precision_score(y, p)),
        float(np.mean(shares)) if shares else 0.0,
        y,
        p,
    )
