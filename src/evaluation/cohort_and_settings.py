"""The cohort and what frames the numbers: the units of the full held-out split, the readmission
results without the admissions that end in death, the settings of the tests and the models."""

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from src import paths
from src.evaluation.bootstrap import RESAMPLES
from src.evaluation.samples import count_model_file
from src.evaluation.statistical_tests import ALPHA, EQUIVALENCE_MARGIN
from src.evaluation.sweep_results import (
    FAMILY_OF,
    MODEL_LABEL,
    MODELS,
    PARAMETERS_MILLION,
    TASKS,
    WINDOW_OF,
)

READMISSION = "readmit_30d"


def full_split_units():
    """Per task: the admissions, patients and positives of the full held-out split."""
    units = {}
    for task in TASKS:
        file = count_model_file(task)
        labels = file["y"].astype(int)
        units[task] = dict(
            admissions=len(labels),
            patients=int(len(np.unique(file["sid"]))),
            positives=int(labels.sum()),
            prevalence=float(labels.mean()),
        )
    return units


def hospital_deaths():
    """Whether each MIMIC-IV admission ended in death, by admission id."""
    table = pl.read_csv(paths.hosp_table("admissions"), columns=["hadm_id", "hospital_expire_flag"])
    return dict(zip(table["hadm_id"].to_list(), table["hospital_expire_flag"].to_list()))


def results_among(sample, included):
    """Mean AUROC, loss at 90 % and the contrasts of the report among the included admissions."""
    labels = sample.labels[included]

    def auroc(model, fraction):
        return roc_auc_score(labels, sample.predictions[(model, "A1", fraction)][included])

    def count_auroc(fraction):
        draws = sample.count_draws[fraction]
        return float(np.mean([roc_auc_score(labels, scores[included]) for scores in draws]))

    complete = {m: auroc(m, 0.0) for m in MODELS}
    thinned = {m: auroc(m, 0.9) for m in MODELS}
    loss = {m: complete[m] - thinned[m] for m in MODELS}
    count_complete, count_thinned = count_auroc(0.0), count_auroc(0.9)
    return dict(
        n=int(included.sum()),
        auroc_complete=float(np.mean(list(complete.values()))),
        loss_90=float(np.mean(list(loss.values()))),
        lead_change_90=float(
            (np.mean(list(thinned.values())) - count_thinned)
            - (np.mean(list(complete.values())) - count_complete)
        ),
    )


def readmission_label_sensitivity(samples):
    """Admissions that end in death count as not readmitted: the readmission results of the paired
    sample with and without them (point estimates), and how many they are in the full split."""
    sample = samples[READMISSION]
    full_split = count_model_file(READMISSION)
    deaths = hospital_deaths()
    died = np.array([deaths[int(admission)] for admission in sample.admissions]).astype(bool)
    died_full_split = np.array([deaths[int(a)] for a in full_split["hadm"]]).astype(bool)
    sensitivity = {
        "all": results_among(sample, np.ones_like(died)),
        "alive_at_discharge": results_among(sample, ~died),
    }
    sensitivity["deaths_full_split"] = int(died_full_split.sum())
    sensitivity["deaths_labelled_readmitted_full_split"] = int(
        full_split["y"][died_full_split].sum()
    )
    sensitivity["auroc_inflation"] = (
        sensitivity["all"]["auroc_complete"] - sensitivity["alive_at_discharge"]["auroc_complete"]
    )
    return sensitivity


def inference_settings(inflation):
    return dict(
        resamples=RESAMPLES, margin=EQUIVALENCE_MARGIN, alpha=ALPHA, loss_se_inflation=inflation
    )


def model_table():
    return {
        m: dict(
            label=MODEL_LABEL[m],
            family=FAMILY_OF[m],
            parameters_million=PARAMETERS_MILLION[m],
            window=WINDOW_OF[m],
        )
        for m in MODELS
    }
