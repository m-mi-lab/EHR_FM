"""The prefix test on complete records: what a demographic prefix swapped with another patient's,
or removed, costs the models, against what the swap and the removal cost the count model, with the
verdict on over-reliance for every model."""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.evaluation.bootstrap import Estimate
from src.evaluation.samples import count_model_prefix_file, prefix_test_file
from src.evaluation.statistical_tests import EQUIVALENCE_MARGIN, MEAN_OF_MODELS, patient_test
from src.evaluation.sweep_results import MODELS, TASK_LABEL, TASKS
from src.experiments.sample import load_sample


def stored_auroc(labels, stored):
    return Estimate(roc_auc_score(labels, stored["p"]), stored["boot"].astype(float))


def over_reliance_verdicts(swap, against_count):
    """Confirmed if the swap costs a model at least the margin and more than the count model."""
    verdict = {
        m: (
            "confirmed"
            if swap[m].est >= EQUIVALENCE_MARGIN and against_count[m].ci()[0] > 0
            else "refuted" if against_count[m].ci()[1] < EQUIVALENCE_MARGIN else "inconclusive"
        )
        for m in MODELS
    }
    return dict(
        refuted=sum(v == "refuted" for v in verdict.values()),
        confirmed=[m for m, v in verdict.items() if v == "confirmed"],
        inconclusive=[m for m, v in verdict.items() if v == "inconclusive"],
    )


def demographic_prefix_statistics():
    numbers, figures = {}, {}
    for task in TASKS:
        sample = load_sample(task)
        labels = np.asarray(sample["y"]).astype(int)

        def model_auroc(model, condition):
            return stored_auroc(labels, prefix_test_file(task, model, condition))

        def count_auroc(features, condition):
            return stored_auroc(labels, count_model_prefix_file(task, features, condition))

        intact = {m: model_auroc(m, "intact") for m in MODELS}
        swap = {m: intact[m] - model_auroc(m, "randomised") for m in MODELS}
        removed = {m: intact[m] - model_auroc(m, "removed") for m in MODELS}
        count_swapped = count_auroc("SR", "randomised")
        count_swap = count_auroc("SR", "intact") - count_swapped
        against_count = {m: swap[m] - count_swap for m in MODELS}
        swapped_minus_removed = {m: swap[m] - removed[m] for m in MODELS}
        sample_name = f"prefix test, {TASK_LABEL[task]}"
        mean_swap = Estimate.mean(swap.values())
        mean_against_count = Estimate.mean(against_count.values())
        swapped_worse = int(sum(swapped_minus_removed[m].ci()[0] > 0 for m in MODELS))
        removed_worse = int(sum(swapped_minus_removed[m].ci()[1] < 0 for m in MODELS))
        numbers[task] = dict(
            n_admissions=len(labels),
            n_patients=int(len(np.unique(sample["subject_id"]))),
            swap_loss_models=mean_swap.summary(),
            removed_loss_models=Estimate.mean(removed.values()).summary(),
            swap_loss_count_model=count_swap.summary(),
            models_minus_count=patient_test(
                f"prefix-{task}-count",
                "loss from a swapped prefix, mean of the models minus the count model, complete record",
                sample_name,
                len(MODELS),
                mean_against_count,
                unit=MEAN_OF_MODELS,
                family="primary",
            ),
            swapped_minus_removed=patient_test(
                f"prefix-{task}-swapped-minus-removed",
                "swapped prefix minus removed prefix, mean loss of the models, complete record",
                sample_name,
                len(MODELS),
                Estimate.mean(swapped_minus_removed.values()),
                unit=MEAN_OF_MODELS,
            ),
            over_reliance=over_reliance_verdicts(swap, against_count),
            models_with_swap_cost_lower_bound_above_margin=int(
                sum(swap[m].ci()[0] > EQUIVALENCE_MARGIN for m in MODELS)
            ),
            swapped_minus_removed_models=dict(
                models_ci_above_0=swapped_worse, models_ci_below_0=removed_worse
            ),
            swapped_minus_removed_count_model=(
                count_auroc("R", "removed") - count_swapped
            ).rounded(),
        )
        if task == "readmit_30d":
            numbers[task]["models_equivalent_to_count"] = patient_test(
                f"prefix-{task}-count-equivalence",
                "loss from a swapped prefix equivalent to the count model's, complete record",
                sample_name,
                len(MODELS),
                mean_against_count,
                kind="equivalence",
                unit=MEAN_OF_MODELS,
                family="equivalence",
            )
        figures[task] = dict(
            count=count_swap.with_ci(),
            models={m: dict(swap=swap[m].with_ci(), removed=removed[m].with_ci()) for m in MODELS},
            mean_swap=mean_swap.with_ci(),
        )
    return numbers, figures
