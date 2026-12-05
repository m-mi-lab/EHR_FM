"""The tokenised records of the held-out patients: the span of each record that precedes a
prediction time, and how many tokens of a kind the window a model reads of it holds."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from src import paths
from src.data.dataset import PREFIX_LEN


@dataclass
class HeldOutRecords:
    """The held-out corpus, the row of each patient in it and, for the tokens removal never takes,
    for clinical content and for laboratory results, how many of the first i tokens of the corpus
    are of that kind."""

    corpus: object
    row_of: dict
    never_removed_before: np.ndarray
    content_before: np.ndarray
    laboratory_before: np.ndarray


def load_held_out_records():
    """Read the vocabulary and the corpus cache, which must be complete: nothing is rebuilt."""
    from src.experiments import task_data
    from src.missingness import removal
    from src.data import dataset

    task_data.assert_cache_ready("held_out")

    itos, stoi = dataset.load_vocab()
    _, structural, stems = removal.build_lookups(itos)
    _, time_tokens = removal.time_ids(stoi)
    is_time = np.zeros(len(itos), bool)
    is_time[list(time_tokens)] = True
    is_time[stoi["TIME//START//TOKEN"]] = True
    corpus = dataset._Corpus("held_out")
    tokens = np.asarray(corpus.flat)

    def running_count(kind):
        before = np.zeros(len(tokens) + 1, np.int64)
        np.cumsum(kind[tokens], out=before[1:])
        return before

    return HeldOutRecords(
        corpus=corpus,
        row_of={int(patient): row for row, patient in enumerate(np.asarray(corpus.subject_id))},
        never_removed_before=running_count(structural & ~is_time),
        content_before=running_count(~structural),
        laboratory_before=running_count(np.array([stem.startswith("LAB//") for stem in stems])),
    )


def task_histories(records, task):
    """Labels of a task's held-out admissions, and where each history starts and is cut."""
    table = (
        pl.read_parquet(paths.LABELS / f"{task}.parquet")
        .filter(pl.col("split") == "held_out")
        .filter(pl.col("subject_id").is_in(list(records.row_of)))
    )
    labels = table["label"].to_numpy().astype(int)
    prediction_times = np.array(table["prediction_time"].to_list(), dtype="datetime64[us]")
    corpus = records.corpus
    corpus_rows = np.array([records.row_of[int(p)] for p in table["subject_id"].to_list()])
    start = np.asarray(corpus.sub_off)[corpus_rows].astype(np.int64)
    end = np.zeros(len(corpus_rows), np.int64)
    for i, row in enumerate(corpus_rows):
        event = int(np.searchsorted(corpus.times[row], prediction_times[i], side="left"))
        end[i] = start[i] + int(corpus.ev_off[row][event])
    return labels, start, end


def sample_histories(history, sample):
    """Where the histories of the paired sample's admissions start and are cut."""
    labels, start, end = history
    assert np.array_equal(labels[sample.rows], sample.labels)
    return start[sample.rows], end[sample.rows]


def window_body(window):
    """Tokens of a history that a window holds, after the five demographic tokens."""
    return window - PREFIX_LEN


def tokens_in_window(before, start, end, window):
    """Tokens of a kind (before: its running count) among those a window holds of each history."""
    return before[end] - before[np.maximum(start, end - window_body(window))]
