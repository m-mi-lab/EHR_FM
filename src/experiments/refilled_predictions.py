"""Refilled windows: random content is removed from the whole history first (true removal, up to
16,384 tokens) and only then is the window cut, so older history fills the freed space. One removal
draw per task and fraction (refilled.fractions of src/conf/config.yaml), shared by every model.
    python -m src.experiments.refilled_predictions prep <task>               windows, on the CPU
    python -m src.experiments.refilled_predictions score <model,model,...>   predictions, on the GPU
"""

import hashlib
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src import config, paths
from src.experiments import sample, sequence_models, task_data
from src.experiments.files import save_npz
from src.missingness import orders, removal
from src.training.models import CONTEXT
from src.data import dataset as source

FRACTIONS = config.study()["refilled"]["fractions"]
WINDOWS = (512, 1024, 2048)
HISTORY = 16384
PREFIX_LEN = source.PREFIX_LEN


def windows_file(task, fraction):
    return paths.REFILLED / "seq" / f"{task}__{fraction}.npz"


def refilled_windows(codes, keep, events, patient, demographics, stoi, time_ids, age_time):
    """True removal over the whole history, then the most recent tokens of each window length behind
    the demographic prefix; age is taken at the window's first token, as the dataset takes it."""
    time_id_of_bin, time_id_set = time_ids
    n_tokens = int((codes != source.PAD).sum())
    body = codes[PREFIX_LEN:n_tokens]
    kept = keep[PREFIX_LEN:n_tokens]
    bounds = list(events["ev_start"]) + [len(body)]
    tokens, positions = [], []
    previous = int(events["t_prev_us"])
    for e in range(len(events["ev_start"])):
        a, b = int(bounds[e]), int(bounds[e + 1])
        if b <= a:
            continue
        event, event_kept = body[a:b], kept[a:b]
        has_gap = int(event[0]) in time_id_set
        content, content_kept = (event[1:], event_kept[1:]) if has_gap else (event, event_kept)
        if len(content) and not content_kept.any():
            continue
        t = int(events["ev_time_us"][e])
        if has_gap:
            gap = time_id_of_bin[removal.time_bin(t - previous)] if previous >= 0 else int(event[0])
            tokens.append(gap)
            positions.append(a)
        tokens.extend(int(x) for x in content[content_kept])
        positions.extend((np.flatnonzero(content_kept) + (a + 1 if has_gap else a)).tolist())
        previous = t
    tokens = np.asarray(tokens, np.int64)
    positions = np.asarray(positions, np.int64)
    windows = {}
    for length in WINDOWS:
        recent, recent_positions = (
            tokens[-(length - PREFIX_LEN) :],
            positions[-(length - PREFIX_LEN) :],
        )
        start_time = age_time(int(recent_positions[0])) if len(recent_positions) else None
        window = np.zeros(length, np.int64)
        window[:PREFIX_LEN] = source._prefix(demographics, stoi, patient, start_time)
        window[PREFIX_LEN : PREFIX_LEN + len(recent)] = recent
        windows[length] = window
    return windows


def assert_equal_to_cut_windows(task, rows, windows, time_ids):
    """With nothing removed, a refilled window must equal the cut window, token for token."""
    for length in WINDOWS:
        ds = task_data.task_dataset(task, "held_out", length, with_events=True)
        for r, i in enumerate(rows):
            item = ds[i]
            cut, _, _ = removal.apply_removal(
                item["code"].numpy(),
                item["mask"].numpy().astype(bool),
                length,
                item["ev_start"],
                item["ev_time_us"],
                item["t_prev_us"],
                *time_ids,
                PREFIX_LEN,
            )
            assert np.array_equal(cut, windows[length][r]), f"{task} row {r} window {length}"


def refill(task, fraction, ds, rows, stoi, lookups):
    """Windows of every length for the rows, their labels and the fraction removed in each."""
    time_ids = (lookups.time_id_of_bin, lookups.time_ids)
    random_removal = orders.ORDERS["A1"]
    corpus = ds.corpus
    started = time.time()
    seed = f"refill|{task}|A1|{fraction}"
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))
    windows = {length: np.zeros((len(rows), length), np.int32) for length in WINDOWS}
    y = np.zeros(len(rows), np.int8)
    for r, i in enumerate(rows):
        item = ds[i]
        codes = item["code"].numpy()
        valid = item["mask"].numpy().astype(bool)
        y[r] = int(item["label"].item())
        j = int(ds.corpus_rows[i])
        patient = int(corpus.subject_id[j])
        first = int(corpus.sub_off[j])
        n_events = int(np.searchsorted(corpus.times[j], ds.prediction_times[i], side="left"))
        end = first + int(corpus.ev_off[j][n_events])
        start = max(first, end - ds.body_length)
        birth = source._birth(ds.demographics, patient)
        age_time = lambda k: corpus.time_at(j, start - first + k, after=birth)
        eligible, score = orders.eligible_and_score(random_removal, codes, valid, lookups)
        keep = valid.copy()
        if fraction > 0 and eligible.sum() > 0:
            keep = removal.keep_mask(
                valid, fraction=fraction, beta=0.0, score=score, eligible=eligible, rng=rng
            )
        refilled = refilled_windows(
            codes, keep, item, patient, ds.demographics, stoi, time_ids, age_time
        )
        for length in WINDOWS:
            windows[length][r] = refilled[length]
        if r % 2000 == 0:
            print(f"{task} {fraction}: {r}/{len(rows)} {time.time() - started:.0f}s", flush=True)
    if fraction == 0.0:
        assert_equal_to_cut_windows(task, rows, windows, time_ids)
    return windows, y


def prep(task):
    todo = [fraction for fraction in FRACTIONS if not windows_file(task, fraction).exists()]
    if not todo:
        return
    itos, stoi = source.load_vocab()
    lookups = orders.token_lookups(itos, stoi)
    sampled = sample.load_sample(task)
    rows = [int(row) for row in sampled["rows"]]
    ds = task_data.task_dataset(task, "held_out", HISTORY + PREFIX_LEN, with_events=True)
    refill(task, 0.0, ds, rows, stoi, lookups)
    for fraction in todo:
        started = time.time()
        windows, y = refill(task, fraction, ds, rows, stoi, lookups)
        assert np.array_equal(y, np.asarray(sampled["y"]).astype(np.int8))
        save_npz(
            windows_file(task, fraction),
            y=y,
            **{f"codes_{length}": windows[length] for length in WINDOWS},
        )
        print(f"{task} {fraction}: done, {time.time() - started:.0f}s", flush=True)


def score(model_names):
    for model in model_names:
        for task in sample.TASKS:
            files = {
                fraction: paths.REFILLED / model / f"{task}__A1__{fraction}.npz"
                for fraction in FRACTIONS
            }
            todo = [fraction for fraction in files if not files[fraction].exists()]
            if not todo:
                continue
            net, _ = sequence_models.load_finetuned(model, task)
            for fraction in todo:
                stored = np.load(windows_file(task, fraction))
                windows = stored[f"codes_{CONTEXT[model]}"]
                started = time.time()
                p, _ = sequence_models.predict(net, windows, sequence_models.BATCH_SIZE[model])
                save_npz(files[fraction], p=p, y=stored["y"])
                print(
                    f"{model} {task} {fraction}: AUROC {roc_auc_score(stored['y'], p):.4f} "
                    f"({time.time() - started:.0f}s)",
                    flush=True,
                )
            del net
            torch.cuda.empty_cache()


def main():
    if sys.argv[1] == "prep":
        prep(sys.argv[2])
    elif sys.argv[1] == "score":
        score(sys.argv[2].split(","))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
