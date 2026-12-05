"""The paired sample with the window refilled after random removal, against the window cut before
removal: loss, lead over the count model, spread between the models and the shape of the curve.
A sensitivity analysis with its own family of tests, as fixed in plans/REFILL_PLAN.md. Also why a
cut window is not neutral: how well the never-removed tokens left in it predict each outcome."""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.evaluation.bootstrap import Estimate, heterogeneity
from src.evaluation.held_out_records import tokens_in_window
from src.evaluation.statistical_tests import FIXED_CHECKPOINTS, MEAN_OF_MODELS, patient_test
from src.evaluation.sweep_results import FAMILY_OF, MODELS, TASK_LABEL, TASKS

REFILLED_FAMILY = "sensitivity, refilled window"
STEEPER = "AUROC lost per 10 % removed, from 50 to 90 % minus from 0 to 50 % (the loss steepens beyond half)"


def window_density(records, histories):
    """Per task, on complete records of the full split: the AUROC of the number of never-removed
    tokens in a 512-token window, which a window cut before removal, and left short, gives away."""
    density = {}
    for task in TASKS:
        labels, start, end = histories[task]
        in_window = tokens_in_window(records.never_removed_before, start, end, 512)
        density[task] = {
            "n": int(len(labels)),
            "512": dict(auroc=float(roc_auc_score(labels, -in_window))),
        }
    return density


def at_fraction(task, fraction, count, cut, refilled, lost_cut, lost_refilled):
    """Loss and lead at one fraction removed, refilled against cut (AUROCs and losses by model)."""
    sample = f"paired sample, {TASK_LABEL[task]}, refilled window"
    key = str(fraction)
    percent = int(round(100 * fraction))
    mean_cut = Estimate.mean(lost_cut.values())
    mean_refilled = Estimate.mean(lost_refilled.values())
    lead_cut = Estimate.mean([cut[m] - count for m in MODELS])
    lead_refilled = Estimate.mean([refilled[m] - count for m in MODELS])

    def mistrals_minus_rest(lost):
        return Estimate.mean(
            [lost[m] for m in MODELS if FAMILY_OF[m] == "Mistral"]
        ) - Estimate.mean([lost[m] for m in MODELS if FAMILY_OF[m] != "Mistral"])

    def spread(lost):
        return Estimate(
            float(np.std([lost[m].est for m in MODELS], ddof=1)),
            np.std(np.stack([lost[m].resamples for m in MODELS]), axis=0, ddof=1),
        )

    return dict(
        loss_refilled=patient_test(
            f"refilled-loss-{task}-{key}",
            f"mean loss of the models at {percent} % removed, window refilled after removal",
            sample,
            len(MODELS),
            mean_refilled,
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        loss_cut=mean_cut.summary(),
        refilled_minus_cut=patient_test(
            f"refilled-vs-cut-{task}-{key}",
            f"loss at {percent} % removed, refilled minus cut window",
            sample,
            len(MODELS),
            mean_refilled - mean_cut,
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        lead_refilled=patient_test(
            f"refilled-lead-{task}-{key}",
            f"lead of the models over the count model at {percent} % removed, refilled window",
            sample,
            len(MODELS),
            lead_refilled,
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        lead_cut=lead_cut.summary(),
        models_lead_ci_above_zero=int(sum((refilled[m] - count).ci()[0] > 0 for m in MODELS)),
        heterogeneity=heterogeneity(list(lost_refilled.values())),
        per_model={m: lost_refilled[m].summary() for m in MODELS},
        mistral_minus_rest=patient_test(
            f"refilled-mistral-{task}-{key}",
            f"loss at {percent} % removed, refilled window: the two Mistrals minus the other {len(MODELS) - 2} models",
            sample,
            len(MODELS),
            mistrals_minus_rest(lost_refilled),
            unit=FIXED_CHECKPOINTS,
            family=REFILLED_FAMILY,
        ),
        mistral_refilled_minus_cut=patient_test(
            f"refilled-vs-cut-mistral-{task}-{key}",
            f"the two Mistrals minus the other models, loss at {percent} % removed: refilled minus cut window",
            sample,
            len(MODELS),
            mistrals_minus_rest(lost_refilled) - mistrals_minus_rest(lost_cut),
            unit=FIXED_CHECKPOINTS,
            family=REFILLED_FAMILY,
        ),
        sd_refilled_minus_cut=patient_test(
            f"refilled-vs-cut-sd-{task}-{key}",
            f"SD of the loss across the models at {percent} % removed: refilled minus cut window",
            sample,
            len(MODELS),
            spread(lost_refilled) - spread(lost_cut),
            unit=FIXED_CHECKPOINTS,
            family=REFILLED_FAMILY,
        ),
    )


def steeper_beyond_half(task, lost_cut, lost_refilled):
    """Loss per 10 % removed beyond half minus before half; lost_*[fraction][model] are losses."""

    def before_half(lost):
        return Estimate.mean([lost[0.5][m] / 5 for m in MODELS])

    def beyond_half(lost):
        return Estimate.mean([(lost[0.9][m] - lost[0.5][m]) / 4 for m in MODELS])

    return dict(
        cut=patient_test(
            f"curve-{task}",
            f"{STEEPER}, window cut",
            f"paired sample, {TASK_LABEL[task]}",
            len(MODELS),
            beyond_half(lost_cut) - before_half(lost_cut),
            unit=MEAN_OF_MODELS,
        ),
        refilled=patient_test(
            f"refilled-curve-{task}",
            f"{STEEPER}, window refilled",
            f"paired sample, {TASK_LABEL[task]}, refilled window",
            len(MODELS),
            beyond_half(lost_refilled) - before_half(lost_refilled),
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        per_10_before_half=dict(
            cut=before_half(lost_cut).summary(), refilled=before_half(lost_refilled).summary()
        ),
        per_10_beyond_half=dict(
            cut=beyond_half(lost_cut).summary(), refilled=beyond_half(lost_refilled).summary()
        ),
        models_steeper_refilled=int(
            sum(
                (
                    (lost_refilled[0.9][m] - lost_refilled[0.5][m]) / 4 - lost_refilled[0.5][m] / 5
                ).ci()[0]
                > 0
                for m in MODELS
            )
        ),
    )


def length_of_stay_minus_other_tasks(loss_at_90):
    """Refilled loss at 90 %: length of stay minus each other task (mean loss of the models)."""
    los = "los_gt_7d"
    return {
        other: patient_test(
            f"refilled-loss-los-minus-{other}-0.9",
            f"mean loss of the models at 90 % removed, refilled window: {TASK_LABEL[los]} minus {TASK_LABEL[other]}",
            f"paired samples, {TASK_LABEL[los]} and {TASK_LABEL[other]}, refilled window",
            len(MODELS),
            loss_at_90[los] - loss_at_90[other],
            unit=MEAN_OF_MODELS,
            note="two samples resampled independently; patients shared between them make the test conservative",
            family=REFILLED_FAMILY,
        )
        for other in loss_at_90
        if other != los
    }


def refilled_window_statistics(aurocs):
    numbers, loss_at_90 = {}, {}
    for task in TASKS:
        complete = {m: aurocs[task][(m, "A1", 0.0)] for m in MODELS}
        numbers[task] = {"n_models": len(MODELS)}
        lost_cut, lost_refilled = {}, {}
        for fraction in (0.5, 0.9):
            cut = {m: aurocs[task][(m, "A1", fraction)] for m in MODELS}
            refilled = {m: aurocs[task][(m, "refilled", fraction)] for m in MODELS}
            lost_cut[fraction] = {m: complete[m] - cut[m] for m in MODELS}
            lost_refilled[fraction] = {m: complete[m] - refilled[m] for m in MODELS}
            numbers[task][str(fraction)] = at_fraction(
                task,
                fraction,
                aurocs[task][("count", "A1", fraction)],
                cut,
                refilled,
                lost_cut[fraction],
                lost_refilled[fraction],
            )
        numbers[task]["steeper_beyond_half"] = steeper_beyond_half(task, lost_cut, lost_refilled)
        loss_at_90[task] = Estimate.mean(lost_refilled[0.9].values())
    numbers["los_gt_7d"]["0.9"]["minus_other_tasks"] = length_of_stay_minus_other_tasks(loss_at_90)
    return numbers
