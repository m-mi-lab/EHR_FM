"""The labelled admissions of a task as the experiments read them: the corpus cache is checked and
never rebuilt."""

import glob
import json
import os

import numpy as np
import polars as pl

from src import paths
from src.data import dataset as source

SPLITS = ("train", "tuning", "held_out")


def assert_cache_ready(split):
    """Stop unless the corpus cache of the split is complete; the dataset would rebuild it."""
    files = sorted(glob.glob(str(paths.CORPUS / f"tokenization/event_seqs/{split}/*.parquet")))
    assert files, f"no event_seqs parquet files for split {split!r}"
    expected = json.dumps([[os.path.basename(f), os.path.getsize(f)] for f in files])
    cache = paths.CORPUS / "cache" / split
    marker = cache / "meta.json"
    assert marker.exists(), f"corpus cache {cache} has no meta.json"
    assert marker.read_text() == expected, f"corpus cache {cache} differs from the parquet files"
    assert not (cache / ".building").exists(), f"corpus cache {cache} is being built"
    for name in source._Corpus._NAMES:
        assert (cache / f"{name}.npy").exists(), f"corpus cache {cache} lacks {name}.npy"


def task_dataset(task, split, max_len, with_events=False):
    """Every labelled admission of the split, on the checked cache."""
    assert split in SPLITS, split
    assert_cache_ready(split)
    return source.LabelledAdmissions(task, split, max_len, None, with_events=with_events)


def heldout_rows(task, ds=None):
    """Patient, admission and label of every held-out row in dataset order; `ds` must agree."""
    labels = pl.read_parquet(paths.LABELS / f"{task}.parquet").filter(pl.col("split") == "held_out")
    cached = np.load(paths.CORPUS / "cache" / "held_out" / "subject_id.npy", mmap_mode="r")
    labels = labels.filter(pl.col("subject_id").is_in(np.unique(np.asarray(cached)).tolist()))
    summary = json.loads((paths.LABELS / "summary.json").read_text())
    n = summary[task]["per_split"]["held_out"]
    assert labels.height == n, f"{task}: {labels.height} held-out rows in the cache, {n} labelled"
    rows = {
        "subject_id": labels["subject_id"].to_numpy().astype(np.int64),
        "hadm_id": labels["hadm_id"].to_numpy().astype(np.int64),
        "y": labels["label"].to_numpy().astype(np.int8),
    }
    assert len(np.unique(rows["hadm_id"])) == n, f"{task}: an admission is repeated in held_out"
    if ds is not None:
        times = np.array(labels["prediction_time"].to_list(), dtype="datetime64[us]")
        subjects = np.asarray(ds.corpus.subject_id)[ds.corpus_rows].astype(np.int64)
        assert np.array_equal(subjects, rows["subject_id"]), f"{task}: dataset in another order"
        assert np.array_equal(np.asarray(ds.y, dtype=np.int8), rows["y"]), f"{task}: labels differ"
        assert np.array_equal(ds.prediction_times, times), f"{task}: prediction times differ"
    return rows
