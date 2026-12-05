"""Loaders of the stored predictions: the count model under removal, the paired sample (8,000
admissions per task scored by every model, with the window cut before removal and refilled after
it) and the AUROC of each of its scores, the window sample and the prefix test."""

from dataclasses import dataclass

import numpy as np

from src import config, paths
from src.evaluation.bootstrap import Estimate, auroc, patient_resample_counts
from src.evaluation.sweep_results import MODELS, WINDOW_OF
from src.experiments.sample import patient_bootstrap_rows, load_sample

PAIRED_CELLS = [tuple(cell) for cell in config.study()["paired"]["cells"]]
REFILLED_FRACTIONS = config.study()["refilled"]["fractions"]
COUNT_MODEL_FRACTIONS = (0.0, 0.5, 0.9)
WINDOW_TEST = config.study()["window_length"]["models"]
LONG_WINDOW = {model: WINDOW_OF[model] for model in WINDOW_TEST if WINDOW_OF[model] > 512}
NATIVE_512 = [model for model in WINDOW_TEST if WINDOW_OF[model] == 512]


def count_model_file(task):
    """The count model on the full held-out split: labels, patients and scores at every fraction."""
    return np.load(paths.COUNT_MODEL_REMOVAL / f"{task}.preds.npz")


def count_model_draws(file, fraction):
    """Count-model scores at one fraction removed, one array per removal draw."""
    return [file[key] for key in file.files if key.startswith(f"SR|{fraction}|")]


def sample_size(labels, patients):
    return dict(
        n_admissions=len(labels),
        n_patients=int(len(np.unique(patients))),
        n_positive=int(labels.sum()),
    )


@dataclass
class PairedSample:
    """The admissions of one task that every model scored, their scores and patient resamples."""

    labels: np.ndarray
    weights: np.ndarray
    patients: np.ndarray
    admissions: np.ndarray
    rows: np.ndarray
    counts: np.ndarray
    predictions: dict
    refilled: dict
    count_draws: dict


def load_paired_sample(task):
    """Scores by (model, removal order, fraction), those on refilled windows by (model, fraction);
    "count" is the count model's first removal draw, count_draws holds all its draws."""
    sample = load_sample(task)
    labels = np.asarray(sample["y"]).astype(int)
    rows = np.asarray(sample["rows"])
    resamples = patient_bootstrap_rows(sample["subject_id"], task)
    counts = np.stack([np.bincount(index, minlength=len(labels)) for index in resamples]).astype(
        np.int16
    )

    def scores(folder, model, order, fraction):
        file = folder / model / f"{task}__{order}__{fraction}.npz"
        stored = np.load(file)
        assert np.array_equal(stored["y"].astype(int), labels), file
        return stored["p"]

    predictions = {
        (model, order, fraction): scores(paths.PAIRED, model, order, fraction)
        for model in MODELS
        for order, fraction in PAIRED_CELLS
    }
    refilled = {
        (model, fraction): scores(paths.REFILLED, model, "A1", fraction)
        for model in MODELS
        for fraction in REFILLED_FRACTIONS
    }
    count_file = count_model_file(task)
    assert np.array_equal(count_file["y"][rows].astype(int), labels)
    count_draws = {
        fraction: [draw[rows] for draw in count_model_draws(count_file, fraction)]
        for fraction in COUNT_MODEL_FRACTIONS
    }
    for fraction in COUNT_MODEL_FRACTIONS:
        predictions[("count", "A1", fraction)] = count_file[f"SR|{fraction}|0"][rows]
    return PairedSample(
        labels=labels,
        weights=np.asarray(sample["w"], float),
        patients=np.asarray(sample["subject_id"]),
        admissions=np.asarray(sample["hadm_id"]),
        rows=rows,
        counts=counts,
        predictions=predictions,
        refilled=refilled,
        count_draws=count_draws,
    )


def paired_aurocs(sample):
    """AUROC by (scorer, removal order, fraction), "refilled" in place of the order for refilled
    windows; the count model's is the mean over its removal draws."""
    aurocs = {
        cell: auroc(sample.labels, scores, sample.counts)
        for cell, scores in sample.predictions.items()
        if cell[0] != "count"
    }
    for (model, fraction), scores in sample.refilled.items():
        aurocs[(model, "refilled", fraction)] = auroc(sample.labels, scores, sample.counts)
    for fraction, draws in sample.count_draws.items():
        aurocs[("count", "A1", fraction)] = Estimate.mean(
            [auroc(sample.labels, scores, sample.counts) for scores in draws]
        )
    return aurocs


@dataclass
class WindowSample:
    """Admissions scored at each model's own window and cut to 512 tokens, by (model, window)."""

    scores: dict
    labels: np.ndarray
    patients: np.ndarray
    counts: np.ndarray


def load_window_sample(task):
    """The window sample of a task with its patient resamples."""
    cells = [(model, window) for model, own in LONG_WINDOW.items() for window in (512, own)]
    cells += [(model, 512) for model in NATIVE_512]
    scores = {
        (model, window): np.load(paths.WINDOW_LENGTH / f"{model}.{task}.{window}.npz")
        for model, window in cells
    }
    first = next(iter(scores.values()))
    rows = first["idx"]
    assert all(np.array_equal(stored["idx"], rows) for stored in scores.values())
    patients = count_model_file(task)["sid"][rows]
    return WindowSample(
        scores=scores,
        labels=first["y"].astype(int),
        patients=patients,
        counts=patient_resample_counts(patients, 4),
    )


def prefix_test_file(task, model, condition):
    """A model's scores and resample AUROCs on complete records, by condition of the prefix."""
    return np.load(paths.PREFIX_TEST / model / f"{task}__{condition}.npz")


def count_model_prefix_file(task, features, condition):
    """The count model's scores and resample AUROCs on complete records: with the demographic and
    the record features ("SR") or the record features alone ("R"), by condition of the prefix."""
    return np.load(paths.COUNT_MODEL / f"{task}.preds" / f"{features}__xgb__{condition}__0.00.npz")
