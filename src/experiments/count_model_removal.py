"""The fitted count model scored on the whole held-out split after random removal of content from
the whole history before the prediction time: the sweep's fractions and draws, and 0 and 100 % once.
Writes predictions/count_model_removal/<task>.preds.npz; an existing file is kept.
    python -m src.experiments.count_model_removal <task>
"""

import json
import sys
import time

import numpy as np

from src import config, paths
from src.experiments import count_features, count_model, sample, task_data
from src.experiments.files import save_npz
from src.missingness import orders, removal, scoring
from src.data import dataset as source

FRACTIONS = (0.0, *config.study()["removal"]["fractions"], 1.0)
DRAWS = config.study()["removal"]["draws"]
FEATURE_SETS = ("SR", "S")
N_CATEGORIES = count_features.N_CATEGORIES


class HistoryRemoval:
    """Random removal on the whole history of held-out admissions, as record-count features."""

    def __init__(self, heldout, admission_ids, vocabulary):
        self.heldout = heldout
        self.admission_ids = admission_ids
        self.category = vocabulary.category
        self.lookups = orders.token_lookups(vocabulary.itos, vocabulary.stoi)
        self.is_time_gap = np.zeros(len(vocabulary.itos), bool)
        self.is_time_gap[list(self.lookups.time_ids)] = True

    def kept_tokens(self, tokens, fraction, rng):
        valid = np.ones(len(tokens), bool)
        content = ~self.lookups.structural[tokens]
        if fraction <= 0 or not content.any():
            return valid
        return removal.keep_mask(valid, fraction=fraction, eligible=content, rng=rng)

    def without_emptied_events(self, i, tokens, keep):
        """An event with no content left vanishes with its time-gap token. Returns the keep-mask
        without those tokens and the indices of the events that survive."""
        ds = self.heldout.dataset
        k = int(self.heldout.n_events[i])
        offsets = np.asarray(ds.corpus.ev_off[int(ds.corpus_rows[i])][: k + 1], dtype=np.int64)
        lengths = np.diff(offsets)
        assert offsets[k] == len(tokens)
        event = np.repeat(np.arange(k), lengths)
        is_gap = np.zeros(len(tokens), bool)
        first_tokens = offsets[:k][lengths > 0]
        is_gap[first_tokens] = self.is_time_gap[tokens[first_tokens]]
        n_content = np.bincount(event, weights=~is_gap, minlength=k)
        n_kept = np.bincount(event, weights=(~is_gap) & keep, minlength=k)
        gone = (n_content > 0) & (n_kept == 0)
        return keep & ~gone[event], np.flatnonzero(~gone)

    def timeline(self, i, alive):
        """Days from the first surviving event after birth to the last surviving event, and hours
        from that one to the prediction time."""
        ds = self.heldout.dataset
        j = int(ds.corpus_rows[i])
        t = ds.corpus.times[j]
        birth = source._birth(ds.demographics, ds.corpus.subject_id[j])
        q = 0 if birth is None else int(np.searchsorted(t, birth, side="right"))
        after_birth = alive[alive >= q]
        first = t[after_birth[0]] if len(after_birth) else (t[q] if q < len(t) else t[0])
        last = t[alive[-1]]
        return (last - first) / np.timedelta64(1, "D"), (
            ds.prediction_times[i] - last
        ) / np.timedelta64(1, "h")

    def record_features(self, rows, fraction, draw):
        """The R block of the rows after removal."""
        heldout = self.heldout
        flat = np.asarray(heldout.dataset.corpus.flat)
        n = len(rows)
        counts = np.zeros((n, N_CATEGORIES), np.int64)
        visit_counts = np.zeros((n, N_CATEGORIES), np.int64)
        n_events = np.zeros(n, np.int64)
        span_days = np.zeros(n)
        hours = np.zeros(n)
        for r, i in enumerate(rows):
            i = int(i)
            start, end = int(heldout.history_start[i]), int(heldout.history_end[i])
            tokens = np.asarray(flat[start:end], dtype=np.int64)
            patient, admission = int(heldout.subject_id[i]), int(self.admission_ids[i])
            seed = sample.seed_int(f"RQ3|tabA1|{fraction:.3f}|{draw}|{patient}|{admission}")
            keep = self.kept_tokens(tokens, fraction, np.random.default_rng(seed))
            if heldout.n_events[i] > 0:
                keep, alive = self.without_emptied_events(i, tokens, keep)
                n_events[r] = len(alive)
                if len(alive):
                    span_days[r], hours[r] = self.timeline(i, alive)
            category = self.category[tokens]
            counts[r] = np.bincount(category[keep], minlength=N_CATEGORIES)
            visit = int(heldout.visit_start[i]) - start
            visit_counts[r] = np.bincount(category[visit:][keep[visit:]], minlength=N_CATEGORIES)
        return count_features.record_features(counts, n_events, visit_counts, span_days, hours)


def load_heldout(task, vocabulary):
    """Held-out features, admission ids and the removal on the histories of the held-out rows."""
    heldout = count_features.split_features(task, "held_out", vocabulary)
    admission_ids = task_data.heldout_rows(task, heldout.dataset)["hadm_id"]
    return heldout, admission_ids, HistoryRemoval(heldout, admission_ids, vocabulary)


def reproduced_auroc(task, heldout, predict):
    """Held-out AUROC of each model on complete records, which must be the one stored at fitting."""
    stored = json.loads((paths.COUNT_MODEL / f"{task}.json").read_text())["fits"]
    y = heldout.y.astype(np.int64)
    heldout_auroc = {fs: scoring.auroc(y, predict[fs](heldout.matrix(fs))) for fs in FEATURE_SETS}
    for fs in FEATURE_SETS:
        at_fitting = stored[f"{fs}|xgb"]["heldout_full"]["auroc"]
        assert abs(heldout_auroc[fs] - at_fitting) < 1e-9, (fs, heldout_auroc[fs], at_fitting)
    return heldout_auroc


def predict_under_removal(task, heldout, history_removal, predict):
    """Predictions for every fraction and draw."""
    started = time.time()
    y = heldout.y.astype(np.int64)
    every_row = np.arange(len(y))
    predictions = {}
    for fraction in FRACTIONS:
        for draw in range(1 if fraction in (0.0, 1.0) else DRAWS):
            R = history_removal.record_features(every_row, fraction, draw)
            if fraction == 0.0:
                assert np.allclose(R, heldout.R), "no removal must give the complete-record R"
            key = f"SR|{fraction}|{draw}"
            predictions[key] = predict["SR"](np.concatenate([heldout.S, R], 1))
            print(
                f"{task} {fraction} {draw}: AUROC {scoring.auroc(y, predictions[key]):.4f} "
                f"{time.time() - started:.0f}s",
                flush=True,
            )
    return predictions


def run(task):
    file = paths.COUNT_MODEL_REMOVAL / f"{task}.preds.npz"
    if file.exists():
        print("exists", file)
        return
    heldout, admission_ids, history_removal = load_heldout(task, count_features.Vocabulary())
    predict = {fs: count_model.predictor(task, fs, 4) for fs in FEATURE_SETS}
    heldout_auroc = reproduced_auroc(task, heldout, predict)
    print(task, "complete records reproduce the stored AUROC", heldout_auroc, flush=True)
    save_npz(
        file,
        compressed=True,
        y=heldout.y.astype(np.int8),
        sid=heldout.subject_id,
        hadm=admission_ids,
        S=predict["S"](heldout.S),
        **predict_under_removal(task, heldout, history_removal, predict),
    )


if __name__ == "__main__":
    run(sys.argv[1])
