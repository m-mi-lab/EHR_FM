"""With the amount removed held fixed: does the order of removal matter, and the kind of content?
Paired sample at 90 % removed: repeated entries first, or bursts, against random removal (primary
and equivalence tests), and the share of a window's content that laboratory tokens make up, by
outcome. Full split with the fourteen models as the unit: the two orders against random removal
and the range of the loss over the orders beside that over the models; laboratory tokens only, and
the lowest laboratory values first, against removal of as many tokens at random (exact Wilcoxon
tests over the models, conservative patient-level intervals).

Orders are compared at the same number of tokens removed. The three tables were measured once on the held-out split, by prediction time and window:
POOL_PERCENT, the share of a window's tokens that random removal (A1) and laboratory-only removal
(B1) may take; LOW_VALUE_POOL_PERCENT, the share that are laboratory tokens with a value;
TOKENS_GONE_LABS_OVER_RANDOM, the tokens that disappear with the removed laboratory tokens over
those that disappear with as many removed at random (an emptied event takes its time token along).
The 1,024-token rows of the last table are the mean of the two measured windows."""

import numpy as np
import scipy.stats as st
from scipy.interpolate import PchipInterpolator

from src.evaluation.bootstrap import Estimate
from src.evaluation.held_out_records import tokens_in_window
from src.evaluation.statistical_tests import MEAN_OF_MODELS, model_test, patient_test
from src.evaluation.sweep_results import (
    MODELS,
    ORDERS_AGAINST_RANDOM,
    REMOVED_FRACTIONS,
    TASK_LABEL,
    TASKS,
    WINDOW_OF,
    sweep_loss,
)

SAME_POOL = ("A1", "A3", "C1")
WILCOXON = "exact Wilcoxon signed-rank over the models"
CELLS_INDEPENDENT = "interval: conservative patient-level bound (cells taken as independent, model errors as fully correlated)"
POOL_PERCENT = {
    ("admission", 512): dict(A1=78.6, B1=50.6),
    ("admission", 1024): dict(A1=80.1, B1=53.5),
    ("admission", 2048): dict(A1=80.9, B1=55.3),
    ("discharge", 512): dict(A1=75.5, B1=45.3),
    ("discharge", 1024): dict(A1=77.9, B1=50.0),
    ("discharge", 2048): dict(A1=80.0, B1=54.0),
}
LOW_VALUE_POOL_PERCENT = {
    ("admission", 512): 37.2,
    ("admission", 1024): 38.5,
    ("admission", 2048): 39.2,
    ("discharge", 512): 35.3,
    ("discharge", 1024): 36.9,
    ("discharge", 2048): 37.7,
}
TOKENS_GONE_LABS_OVER_RANDOM = {
    ("admission", 512): 189.5 / 211.8,
    ("admission", 1024): (189.5 / 211.8 + 553.9 / 612.5) / 2,
    ("admission", 2048): 553.9 / 612.5,
    ("discharge", 512): 175.3 / 205.3,
    ("discharge", 1024): (175.3 / 205.3 + 584.7 / 655.5) / 2,
    ("discharge", 2048): 584.7 / 655.5,
}


def prediction_point(task):
    return "discharge" if task == "readmit_30d" else "admission"


def random_fraction_matching_labs(task, model, fraction):
    """Fraction of random removal (A1) taking as many tokens as this fraction of the labs (B1)."""
    pool = (prediction_point(task), WINDOW_OF[model])
    matching = fraction * POOL_PERCENT[pool]["B1"] / POOL_PERCENT[pool]["A1"]
    return matching * TOKENS_GONE_LABS_OVER_RANDOM[pool]


def lab_fraction_matching_low_values(task, window, fraction):
    """Fraction of the labs (B1) that is as many tokens as this fraction of the valued labs (C2)."""
    pool = (prediction_point(task), window)
    return fraction * LOW_VALUE_POOL_PERCENT[pool] / POOL_PERCENT[pool]["B1"]


def interpolated_loss(sweeps, model, task, order, fraction):
    """Full-split loss of an order at any fraction, interpolated between the fractions run."""
    grid = [0.0] + REMOVED_FRACTIONS
    losses = [0.0] + [sweep_loss(sweeps, model, task, order, x) for x in REMOVED_FRACTIONS]
    return float(PchipInterpolator(grid, losses)(fraction))


def orders_in_paired_sample(task, aurocs, sweeps):
    """Per order: its loss at 90 % removed minus that of random removal, for every model and as
    the mean of the models (difference and equivalence test), also as a share of the mean loss
    under random removal on the full split."""
    sample = f"paired sample, {TASK_LABEL[task]}"
    random_loss = np.mean([sweep_loss(sweeps, m, task, "A1", 0.9) for m in MODELS])
    numbers = {}
    for order, label in ORDERS_AGAINST_RANDOM:
        extra_loss = {m: aurocs[(m, "A1", 0.9)] - aurocs[(m, order, 0.9)] for m in MODELS}
        mean = Estimate.mean(extra_loss.values())
        numbers[f"order_{order}"] = dict(
            n_models=len(MODELS),
            mean=patient_test(
                f"order-{task}-{order}",
                f"{label} minus random removal, loss at 90 % removed",
                sample,
                len(MODELS),
                mean,
                unit=MEAN_OF_MODELS,
                family="primary",
            ),
            equivalence=patient_test(
                f"order-{task}-{order}-equivalence",
                f"{label} equivalent to random removal at 90 % removed",
                sample,
                len(MODELS),
                mean,
                kind="equivalence",
                unit=MEAN_OF_MODELS,
                family="equivalence",
            ),
            per_model_ci_off_zero=int(
                sum(extra_loss[m].ci()[0] > 0 or extra_loss[m].ci()[1] < 0 for m in MODELS)
            ),
            per_model_range=[
                float(min(extra_loss[m].est for m in MODELS)),
                float(max(extra_loss[m].est for m in MODELS)),
            ],
            per_model={m: extra_loss[m].summary() for m in MODELS},
            models_positive=int(sum(extra_loss[m].est > 0 for m in MODELS)),
            share_of_random_loss=round(mean.est / random_loss, 3),
        )
    return numbers


def laboratory_share_by_outcome(labels, records, start, end):
    """Paired sample, complete records: laboratory tokens as a share of the content a 512- and a
    2,048-token window holds, among admissions with and without the outcome, and the share of
    that content which removing 90 % of the laboratory tokens takes."""
    shares = {}
    for window in (512, 2048):
        laboratory = tokens_in_window(records.laboratory_before, start, end, window)
        content = tokens_in_window(records.content_before, start, end, window)
        share = laboratory / np.maximum(content, 1)
        shares[str(window)] = dict(
            lab_share_of_content_y1=round(float(share[labels == 1].mean()), 3),
            lab_share_of_content_y0=round(float(share[labels == 0].mean()), 3),
            removed_share_of_content_under_labs_only_90_y1=round(
                float(0.9 * share[labels == 1].mean()), 3
            ),
            removed_share_of_content_under_labs_only_90_y0=round(
                float(0.9 * share[labels == 0].mean()), 3
            ),
        )
    return shares


def ranges_at_90(sweeps, task):
    """Full split at 90 % removed, the three orders that remove from the same pool: the range of
    the loss over the models (mean of the orders) and over the orders (mean of the models)."""
    losses = np.array(
        [[sweep_loss(sweeps, m, task, order, 0.9) for order in SAME_POOL] for m in MODELS]
    )
    by_model, by_order = losses.mean(1), losses.mean(0)
    return dict(
        model_range=round(float(by_model.max() - by_model.min()), 4),
        order_range=round(float(by_order.max() - by_order.min()), 4),
    )


def compare_over_models(test_id, claim, differences, half_width, note):
    """Record the Wilcoxon test of per-model differences; return its numbers."""
    wilcoxon = st.wilcoxon(differences, method="exact")
    mean = float(differences.mean())
    low, high = float(differences.mean() - half_width), float(differences.mean() + half_width)
    positive = int((differences > 0).sum())
    model_test(
        test_id,
        claim,
        mean,
        [low, high],
        f"W = {wilcoxon.statistic:.0f}; {positive}/{len(MODELS)} models above 0",
        wilcoxon.pvalue,
        WILCOXON,
        note=note,
    )
    return dict(
        mean=mean,
        min=float(differences.min()),
        max=float(differences.max()),
        models_positive=positive,
        ci_patient_conservative=[low, high],
        wilcoxon_p=float(wilcoxon.pvalue),
    )


def against_matched_removal(sweeps, loss_se, task, fraction, order, reference, matching_fraction):
    """Per model: loss of an order minus the reference order's at as many tokens; half width."""
    differences, standard_errors = [], []
    for m in MODELS:
        matched = matching_fraction(m)
        differences.append(
            sweep_loss(sweeps, m, task, order, fraction)
            - interpolated_loss(sweeps, m, task, reference, matched)
        )
        standard_errors.append(
            np.hypot(
                loss_se[(m, task, order, fraction)],
                max(
                    loss_se[(m, task, reference, x)]
                    for x in REMOVED_FRACTIONS
                    if abs(x - matched) <= 0.25
                ),
            )
        )
    return np.array(differences), 1.96 * float(np.mean(standard_errors))


def laboratory_tokens_only(sweeps, loss_se, task, fraction):
    """Laboratory tokens only (B1) minus random removal (A1) of as many tokens."""
    differences, half_width = against_matched_removal(
        sweeps,
        loss_se,
        task,
        fraction,
        "B1",
        "A1",
        lambda m: random_fraction_matching_labs(task, m, fraction),
    )
    percent = int(fraction * 100)
    return compare_over_models(
        f"laboratory-only-{task}-{percent}",
        f"{TASK_LABEL[task]}: laboratory tokens only minus random removal of as many tokens, {percent} % of labs",
        differences,
        half_width,
        CELLS_INDEPENDENT,
    )


def lowest_values_first(sweeps, loss_se, task, fraction):
    """Lowest laboratory values first (C2) minus laboratory tokens at random (B1): at as many
    tokens removed (tested), at the same fraction, which is the same share of the tokens that
    carry a value, and the bracket the two means span."""
    differences, half_width = against_matched_removal(
        sweeps,
        loss_se,
        task,
        fraction,
        "C2",
        "B1",
        lambda m: lab_fraction_matching_low_values(task, WINDOW_OF[m], fraction),
    )
    percent = int(fraction * 100)
    numbers = compare_over_models(
        f"lowest-values-first-{task}-{percent}",
        f"{TASK_LABEL[task]}: laboratory tokens with the lowest values first minus laboratory tokens at random, as many tokens, {percent} % of valued labs",
        differences,
        half_width,
        CELLS_INDEPENDENT,
    )
    same_share = np.array(
        [
            sweep_loss(sweeps, m, task, "C2", fraction)
            - sweep_loss(sweeps, m, task, "B1", fraction)
            for m in MODELS
        ]
    )
    numbers["at_same_fraction"] = dict(
        mean=round(float(same_share.mean()), 4),
        models_positive=int((same_share > 0).sum()),
        wilcoxon_p=float(f"{st.wilcoxon(same_share, method='exact').pvalue:.3g}"),
    )
    numbers["bracket"] = sorted([round(numbers["mean"], 4), numbers["at_same_fraction"]["mean"]])
    return numbers


def order_in_full_split(sweeps, loss_se, task, order, label):
    """An order minus random removal, loss at 90 % removed."""
    differences = np.array(
        [
            sweep_loss(sweeps, m, task, order, 0.9) - sweep_loss(sweeps, m, task, "A1", 0.9)
            for m in MODELS
        ]
    )
    half_width = 1.96 * float(
        np.mean(
            [
                np.hypot(loss_se[(m, task, order, 0.9)], loss_se[(m, task, "A1", 0.9)])
                for m in MODELS
            ]
        )
    )
    return compare_over_models(
        f"order-full-split-{task}-{order}",
        f"{TASK_LABEL[task]}: {label} minus random removal, loss at 90 % removed",
        differences,
        half_width,
        "interval: conservative patient-level bound",
    )


def order_and_kind_in_full_split(sweeps, loss_se):
    """The full-split comparisons of the orders: laboratory tokens only, lowest values first, the
    order of removal, and the range over orders against the range over models at 90 % removed."""
    fractions = (0.5, 0.9)
    return dict(
        laboratory_only={
            task: {str(x): laboratory_tokens_only(sweeps, loss_se, task, x) for x in fractions}
            for task in TASKS
        },
        lowest_values_first={
            task: {str(x): lowest_values_first(sweeps, loss_se, task, x) for x in fractions}
            for task in TASKS
        },
        order_full_split={
            f"{task}|{order}": order_in_full_split(sweeps, loss_se, task, order, label)
            for task in TASKS
            for order, label in ORDERS_AGAINST_RANDOM
        },
        ranges_at_90={task: ranges_at_90(sweeps, task) for task in TASKS},
    )
