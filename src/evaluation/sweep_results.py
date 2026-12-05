"""The fourteen models and the three tasks as src/conf lists them, and the rows of the full-split
sweeps: one row per model, task, removal order and fraction removed."""

import json

import numpy as np

from src import config, paths

STUDY = config.study()
SETTINGS = config.models()
MODELS = list(STUDY["models"])
FAMILY_OF = {model: SETTINGS[model]["family"] for model in MODELS}
FAMILIES = [
    (family, [model for model in MODELS if FAMILY_OF[model] == family])
    for family in dict.fromkeys(FAMILY_OF.values())
]
MODEL_LABEL = {model: SETTINGS[model]["label"] for model in MODELS}
PARAMETERS_MILLION = {model: SETTINGS[model]["parameters_million"] for model in MODELS}
WINDOW_OF = {model: SETTINGS[model]["context"] for model in MODELS}
LOG_PARAMETERS = {model: float(np.log10(PARAMETERS_MILLION[model])) for model in MODELS}
TASKS = list(STUDY["tasks"])
TASK_LABEL = dict(STUDY["task_labels"])
REMOVAL_ORDERS = list(STUDY["removal"]["orders"])
REMOVED_FRACTIONS = list(STUDY["removal"]["fractions"])
ORDERS_AGAINST_RANDOM = (("C1", "repeated entries first"), ("A3", "bursts"))
CELLS = [
    (model, task, order, fraction)
    for model in MODELS
    for task in TASKS
    for order in REMOVAL_ORDERS
    for fraction in REMOVED_FRACTIONS
]


def load_full_split():
    """Sweep rows by (model, task), then by (removal order, fraction); every file must exist."""
    sweeps = {}
    for model in MODELS:
        for task in TASKS:
            rows = json.loads((paths.SWEEPS / model / f"{task}.event.json").read_text())
            sweeps[(model, task)] = {(row["family"], row["frac"]): row for row in rows}
    return sweeps


def sweep_loss(sweeps, model, task, order, fraction):
    return sweeps[(model, task)][(order, fraction)]["delta_auroc"]


def sweep_loss_se(sweeps, model, task, order, fraction):
    """Standard error of the loss from its stored 95 % interval, which resamples admissions."""
    row = sweeps[(model, task)][(order, fraction)]
    return (row["delta_ci_hi"] - row["delta_ci_lo"]) / (2 * 1.96)


def mean_sweep_loss(sweeps, model, fraction):
    """A model's mean loss over the tasks and the removal orders."""
    return float(
        np.mean(
            [
                sweep_loss(sweeps, model, task, order, fraction)
                for task in TASKS
                for order in REMOVAL_ORDERS
            ]
        )
    )
