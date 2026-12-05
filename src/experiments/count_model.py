"""The count model of one task, fitted on complete training records and scored on the held-out split
and on the sample: gradient-boosted trees on demographics (S), record counts (R) and both (SR).
Writes <task>.json, <task>.models/ and <task>.preds/ under predictions/count_model.
    python -m src.experiments.count_model --task <task|all> --n_jobs 16
"""

import argparse
import json
import os
import time

import numpy as np
import xgboost

from src import paths
from src.experiments import count_features, sample, task_data
from src.experiments.files import save_npz, write_json
from src.missingness import scoring

FEATURE_SETS = ("S", "R", "SR")
CONDITIONS = {"S": (), "R": ("removed",), "SR": ("intact", "randomised")}
XGB_GRID = tuple((depth, weight) for depth in (3, 5, 7) for weight in (1, 20))


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def model_files(task, feature_set):
    folder = paths.COUNT_MODEL / f"{task}.models"
    return folder / f"{feature_set}__xgb.ubj", folder / f"{feature_set}__xgb.json"


def prediction_file(task, feature_set, condition):
    return paths.COUNT_MODEL / f"{task}.preds" / f"{feature_set}__xgb__{condition}__0.00.npz"


def xgb_classifier(n_jobs, **changes):
    settings = dict(
        tree_method="hist",
        device="cpu",
        learning_rate=0.05,
        n_estimators=3000,
        early_stopping_rounds=100,
        eval_metric="auc",
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=0,
        n_jobs=n_jobs,
    )
    settings.update(changes)
    return xgboost.XGBClassifier(**settings)


def load_booster(file, n_jobs):
    booster = xgboost.Booster()
    booster.load_model(str(file))
    booster.set_param({"nthread": n_jobs})
    return booster


def booster_predict(booster, best_iteration, X):
    trees = (0, int(best_iteration) + 1)
    return booster.predict(xgboost.DMatrix(X), iteration_range=trees).astype(np.float32)


def fit_xgb(X, y, X_tuning, y_tuning, model_file, n_jobs):
    """Fit the grid, each model stopped early on the tuning split, and keep the file of the best."""
    grid, files = [], []
    for depth, weight in XGB_GRID:
        started = time.time()
        classifier = xgb_classifier(n_jobs, max_depth=depth, min_child_weight=weight)
        classifier.fit(X, y, eval_set=[(X_tuning, y_tuning)], verbose=False)
        files.append(model_file.with_name(f"{model_file.stem}__d{depth}_m{weight}.ubj"))
        classifier.save_model(str(files[-1]))
        best_iteration = int(classifier.best_iteration)
        p = booster_predict(load_booster(files[-1], n_jobs), best_iteration, X_tuning)
        auroc = scoring.auroc(y_tuning, p)
        grid.append(
            {
                "max_depth": depth,
                "min_child_weight": weight,
                "best_iteration": best_iteration,
                "tuning_auroc": auroc,
            }
        )
        log(
            f"  xgb depth {depth} min_child_weight {weight}: tuning AUROC {auroc:.4f}, "
            f"{best_iteration} trees ({time.time() - started:.0f} s)"
        )
    best = max(range(len(grid)), key=lambda i: grid[i]["tuning_auroc"])
    os.replace(files[best], model_file)
    for file in files:
        file.unlink(missing_ok=True)
    selected = {key: grid[best][key] for key in ("max_depth", "min_child_weight", "best_iteration")}
    return grid, selected


def fit(task, feature_set, train, tuning, n_jobs):
    """Fit one model unless its files exist, and return its description."""
    model_file, description_file = model_files(task, feature_set)
    if model_file.exists() and description_file.exists():
        log(f"[{task}] {feature_set}: fitted before, not fitted again")
        return json.loads(description_file.read_text())
    model_file.parent.mkdir(parents=True, exist_ok=True)
    X, y = train.matrix(feature_set), train.y.astype(np.int64)
    X_tuning, y_tuning = tuning.matrix(feature_set), tuning.y.astype(np.int64)
    log(f"[{task}] {feature_set}: fitting on {len(y)} admissions")
    grid, selected = fit_xgb(X, y, X_tuning, y_tuning, model_file, n_jobs)
    description = {
        "feature_set": feature_set,
        "features": count_features.FEATURE_NAMES[feature_set],
        "grid": grid,
        "selected": selected,
        "tuning_auroc": max(fitted["tuning_auroc"] for fitted in grid),
        "model_file": model_file.name,
    }
    write_json(description_file, description)
    return description


def predictor(task, feature_set, n_jobs):
    """The fitted model as a function from features to probabilities, always read from its file."""
    model_file, description_file = model_files(task, feature_set)
    best_iteration = json.loads(description_file.read_text())["selected"]["best_iteration"]
    booster = load_booster(model_file, n_jobs)
    return lambda X: booster_predict(booster, best_iteration, X)


def assert_splits_are_sound(task, splits, sampled):
    """No patient is in two splits, and the sample's rows are the held-out rows it says they are."""
    patients = {name: set(np.unique(split.subject_id).tolist()) for name, split in splits.items()}
    for a, b in (("train", "tuning"), ("train", "held_out"), ("tuning", "held_out")):
        assert not patients[a] & patients[b], f"{task}: patients in both {a} and {b}"
    heldout = task_data.heldout_rows(task, splits["held_out"].dataset)
    for name in ("subject_id", "hadm_id", "y"):
        assert np.array_equal(
            heldout[name][sampled["rows"]], sampled[name]
        ), f"sample {name} differs"
    for name in ("train", "tuning"):
        assert len(np.unique(splits[name].y)) == 2, f"{task}/{name}: one class only"


def heldout_auroc(predict, heldout, feature_set):
    p = predict(heldout.matrix(feature_set))
    assert np.isfinite(p).all()
    return scoring.auroc(heldout.y.astype(np.int64), p)


def score_sample(predict, X, sampled, resamples, file):
    """Sample predictions and their AUROC in every bootstrap resample; a stored file is kept."""
    if file.exists():
        return
    y = sampled["y"].astype(np.int64)
    p = predict(X).astype(np.float32)
    assert np.isfinite(p).all(), f"{file.name}: predictions are not finite"
    save_npz(file, p=p, boot=scoring.bootstrap_aurocs(y, p, resamples).astype(np.float32))


def finished(task):
    result_file = paths.COUNT_MODEL / f"{task}.json"
    if not result_file.exists():
        return False
    fits = json.loads(result_file.read_text()).get("fits", {})
    for feature_set in FEATURE_SETS:
        files = list(model_files(task, feature_set))
        files += [prediction_file(task, feature_set, c) for c in CONDITIONS[feature_set]]
        scored = "heldout_full" in fits.get(f"{feature_set}|xgb", {})
        if not scored or not all(file.exists() for file in files):
            return False
    return True


def load_checked_sample(task):
    """The sample, its donors and its patient bootstrap, redrawn and checked against the file."""
    sampled = sample.load_sample(task)
    donor = sample.donors(sampled["subject_id"], task)
    assert np.array_equal(donor, sampled["donor_d0"]), "the donors differ from the sample's"
    resamples = sample.patient_bootstrap_rows(sampled["subject_id"], task=task)
    same_bootstrap = sample.array_hash(*resamples) == sampled["meta"]["boot_sha256"]
    assert same_bootstrap, "the patient bootstrap differs from the sample's"
    return sampled, donor, resamples


def fit_task(task, n_jobs, vocabulary):
    if finished(task):
        log(f"[{task}] nothing to do: every model and prediction file exists")
        return
    started = time.time()
    sampled, donor, resamples = load_checked_sample(task)
    splits = {
        name: count_features.split_features(task, name, vocabulary) for name in task_data.SPLITS
    }
    train, tuning, heldout = (splits[name] for name in task_data.SPLITS)
    assert_splits_are_sound(task, splits, sampled)
    S, R = heldout.S[sampled["rows"]], heldout.R[sampled["rows"]]
    fits = {}
    for feature_set in FEATURE_SETS:
        fitted = fit(task, feature_set, train, tuning, n_jobs)
        predict = predictor(task, feature_set, n_jobs)
        fitted["heldout_full"] = {"auroc": heldout_auroc(predict, heldout, feature_set)}
        for condition in CONDITIONS[feature_set]:
            X = count_features.matrix(feature_set, S[donor] if condition == "randomised" else S, R)
            score_sample(
                predict, X, sampled, resamples, prediction_file(task, feature_set, condition)
            )
        fits[f"{feature_set}|xgb"] = fitted
        log(f"[{task}] {feature_set}: AUROC {fitted['heldout_full']['auroc']:.4f} on held-out")
    write_json(paths.COUNT_MODEL / f"{task}.json", {"task": task, "fits": fits})
    log(f"[{task}] done in {time.time() - started:.0f} s")


def fit_tasks(tasks, n_jobs):
    vocabulary = count_features.Vocabulary()
    for task in tasks:
        fit_task(task, n_jobs, vocabulary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="all", choices=sample.TASKS + ("all",))
    parser.add_argument("--n_jobs", type=int, default=16)
    args = parser.parse_args()
    fit_tasks(sample.TASKS if args.task == "all" else (args.task,), args.n_jobs)


if __name__ == "__main__":
    main()
