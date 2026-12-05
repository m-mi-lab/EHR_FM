"""The AUROC the models lose as more content is removed at random. Full held-out split, window cut
before removal: the mean loss and its range over the models at every fraction, whether it rises
with every step, and whether the models lose along one curve. Paired sample: the primary tests of
the loss at 90 % removed and of its spread between the models."""

import numpy as np
import scipy.stats as st

from src.evaluation.bootstrap import Estimate, heterogeneity
from src.evaluation.statistical_tests import MEAN_OF_MODELS, heterogeneity_test, patient_test
from src.evaluation.sweep_results import (
    CELLS,
    MODELS,
    REMOVED_FRACTIONS,
    TASK_LABEL,
    TASKS,
    sweep_loss,
    sweep_loss_se,
)


def widened_standard_errors(sweeps, inflation):
    """Standard error of every cell's loss, widened by the clustering factor of its task."""
    return {
        (model, task, order, fraction): sweep_loss_se(sweeps, model, task, order, fraction)
        * inflation[task]
        for model, task, order, fraction in CELLS
    }


def losses_rising_at_every_step(sweeps):
    """Number of model and task pairs whose loss under random removal grows with every fraction."""
    return int(
        sum(
            all(
                np.diff(
                    [0.0] + [sweep_loss(sweeps, model, task, "A1", x) for x in REMOVED_FRACTIONS]
                )
                > 0
            )
            for model in MODELS
            for task in TASKS
        )
    )


def random_removal_losses(sweeps, loss_se, task, fraction):
    losses = [sweep_loss(sweeps, model, task, "A1", fraction) for model in MODELS]
    mean_se = np.mean([loss_se[(model, task, "A1", fraction)] for model in MODELS])
    return dict(
        mean=float(np.mean(losses)),
        min=float(np.min(losses)),
        max=float(np.max(losses)),
        ci_conservative=[float(np.mean(losses) + sign * 1.96 * mean_se) for sign in (-1, 1)],
    )


def dose_response(sweeps, task):
    """Do the models lose along one curve and differ only in degree? The fit of one curve scaled
    per model (rank one) to the losses by model and fraction, and how stable the ranking is."""
    losses = np.array(
        [[sweep_loss(sweeps, m, task, "A1", x) for x in REMOVED_FRACTIONS] for m in MODELS]
    )
    at = {x: losses[:, column] for column, x in enumerate(REMOVED_FRACTIONS)}
    u, s, vt = np.linalg.svd(losses, full_matrices=False)
    rank_one = s[0] * np.outer(u[:, 0], vt[0])
    relative_residual = np.abs(losses - rank_one) / losses
    se_90 = np.array([sweep_loss_se(sweeps, m, task, "A1", 0.9) for m in MODELS])
    ratio = {m: round(float(at[0.9][row] / at[0.5][row]), 2) for row, m in enumerate(MODELS)}
    return dict(
        rank1_share_uncentred=round(float(s[0] ** 2 / (s**2).sum()), 5),
        max_rel_residual=round(float(relative_residual.max()), 3),
        median_rel_residual=round(float(np.median(relative_residual)), 3),
        resid_90_over_se=round(float(np.max(np.abs(losses[:, -1] - rank_one[:, -1]) / se_90)), 2),
        spearman_50_vs_90=round(float(st.spearmanr(at[0.5], at[0.9]).statistic), 3),
        spearman_25_vs_90=round(float(st.spearmanr(at[0.25], at[0.9]).statistic), 3),
        spearman_10_vs_90=round(float(st.spearmanr(at[0.1], at[0.9]).statistic), 3),
        ratio_90_to_50_per_model=ratio,
        ratio_90_to_50_range=[min(ratio.values()), max(ratio.values())],
    )


def full_split_statistics(sweeps, loss_se):
    return dict(
        random_pairs=len(MODELS) * len(TASKS),
        monotone_random=losses_rising_at_every_step(sweeps),
        loss_random={
            task: {
                str(fraction): random_removal_losses(sweeps, loss_se, task, fraction)
                for fraction in REMOVED_FRACTIONS
            }
            for task in TASKS
        },
        dose_response={task: dose_response(sweeps, task) for task in TASKS},
    )


def loss_at_90(task, aurocs):
    """Paired sample, window cut: the loss of every model at 90 % removed, the test that the mean
    is above zero and the test that the models lose alike (both primary)."""
    sample = f"paired sample, {TASK_LABEL[task]}"
    loss = {m: aurocs[(m, "A1", 0.0)] - aurocs[(m, "A1", 0.9)] for m in MODELS}
    numbers = dict(
        n_models=len(MODELS),
        mean=patient_test(
            f"loss-{task}-0.9",
            "mean loss of the models at 90 % removed is above zero",
            sample,
            len(MODELS),
            Estimate.mean(loss.values()),
            unit=MEAN_OF_MODELS,
            family="primary",
        ),
        per_model={m: loss[m].summary() for m in MODELS},
        models_ci_above_zero=int(sum(loss[m].ci()[0] > 0 for m in MODELS)),
        heterogeneity=heterogeneity(list(loss.values())),
    )
    spread = numbers["heterogeneity"]
    heterogeneity_test(
        f"heterogeneity-{task}-0.9",
        "the models differ in their loss at 90 % removed by more than patient sampling allows",
        sample,
        len(MODELS),
        spread,
        statistic=f"Wald chi2({spread['df']}) = {spread['wald']:.0f}; SD between models {spread['sd_observed']:.4f}, expected from patient sampling {spread['sd_from_patient_sampling']:.4f}",
        test_name="Wald test that all models lose the same, bootstrap covariance of the 14 losses",
        note=f"losses from {spread['min']:.3f} to {spread['max']:.3f}",
        family="primary",
    )
    return numbers
