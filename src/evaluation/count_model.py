"""Against the count model, which sees only the demographics and how many events of each kind the
record holds. Full held-out split: its AUROC at every fraction removed, and how much the standard
error of its loss grows when patients are resampled instead of admissions. Paired sample: the lead
of the models over it on complete and thinned records, and their lead over a count model refit on
thinned records and given the structure of the window that was cut before removal."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.evaluation.bootstrap import (
    Estimate,
    admission_resample_counts,
    auroc,
    patient_resample_counts,
)
from src.evaluation.cross_fitting import FOLDS, logit, patient_folds
from src.evaluation.held_out_records import tokens_in_window, window_body
from src.evaluation.samples import count_model_draws, count_model_file
from src.evaluation.statistical_tests import EXPLORATORY, MEAN_OF_MODELS, patient_test
from src.evaluation.sweep_results import MODELS, REMOVED_FRACTIONS, TASK_LABEL, TASKS, WINDOW_OF
from src.experiments.sample import seed_int

FULL_SPLIT_FRACTIONS = [0.0] + REMOVED_FRACTIONS + [1.0]
COMPLETE_AND_90 = (0.0, 0.9)


def count_model_on_full_split():
    """Per task: the AUROC of the count model at every fraction removed and of the demographics
    alone, and the standard error of its loss at 90 % with patients resampled over that with
    admissions resampled."""
    aurocs, clustering = {}, {}
    for task in TASKS:
        file = count_model_file(task)
        labels = file["y"].astype(int)
        by_patient = patient_resample_counts(file["sid"], 1)
        by_admission = admission_resample_counts(len(labels), 2)
        draws = {fraction: count_model_draws(file, fraction) for fraction in FULL_SPLIT_FRACTIONS}
        patient_level = {
            fraction: Estimate.mean(
                [auroc(labels, scores, by_patient) for scores in draws[fraction]]
            )
            for fraction in FULL_SPLIT_FRACTIONS
        }
        admission_level = {
            fraction: Estimate.mean(
                [auroc(labels, scores, by_admission) for scores in draws[fraction]]
            )
            for fraction in COMPLETE_AND_90
        }
        clustering[task] = (patient_level[0.0] - patient_level[0.9]).se() / (
            admission_level[0.0] - admission_level[0.9]
        ).se()
        demographics = auroc(labels, file["S"], by_patient)
        aurocs[task] = dict(
            fractions=list(FULL_SPLIT_FRACTIONS),
            auroc=[patient_level[fraction].est for fraction in FULL_SPLIT_FRACTIONS],
            demographics=demographics.est,
        )
    return aurocs, clustering


def lead_over_count_model(task, aurocs):
    """Paired sample: the lead of every model over the count model on complete records and at 50
    and 90 % removed with the test of their mean (primary at 90 %), the change of the mean lead
    from 0 to 90 %, and the count model's own AUROC at both ends."""
    numbers, mean_lead = {}, {}
    for fraction in (0.0, 0.5, 0.9):
        lead = {m: aurocs[(m, "A1", fraction)] - aurocs[("count", "A1", fraction)] for m in MODELS}
        where = "on the complete record" if fraction == 0 else f"at {int(fraction * 100)} % removed"
        mean_lead[fraction] = Estimate.mean(lead.values())
        numbers[f"lead_{fraction}"] = dict(
            n_models=len(MODELS),
            mean=patient_test(
                f"lead-{task}-{fraction}",
                f"mean lead of the models over the count model {where}",
                f"paired sample, {TASK_LABEL[task]}",
                len(MODELS),
                mean_lead[fraction],
                unit=MEAN_OF_MODELS,
                family="primary" if fraction == 0.9 else EXPLORATORY,
            ),
            per_model={m: lead[m].summary() for m in MODELS},
        )
    numbers["lead_change_0_to_90"] = (mean_lead[0.9] - mean_lead[0.0]).rounded()
    numbers["count_auroc"] = {str(x): aurocs[("count", "A1", x)].rounded() for x in COMPLETE_AND_90}
    return numbers


def refit_count_model(sample, structure, fold, fraction):
    """AUROC of a count model refit, on the other folds of patients, to its score at one fraction
    removed and the structure of the window; the mean over its removal draws."""
    estimates = []
    for scores in sample.count_draws[fraction]:
        features = np.c_[logit(scores), structure]
        refit = np.zeros(len(sample.labels))
        for k in range(FOLDS):
            train, test = fold != k, fold == k
            mean, sd = features[train].mean(0), features[train].std(0) + 1e-9
            model = LogisticRegression(C=1e4, max_iter=2000).fit(
                (features[train] - mean) / sd,
                sample.labels[train],
                sample_weight=sample.weights[train],
            )
            refit[test] = model.decision_function((features[test] - mean) / sd)
        estimates.append(auroc(sample.labels, refit, sample.counts))
    return Estimate.mean(estimates)


def lead_over_refit_count_model(task, sample, aurocs, records, start, end):
    """Is the lead only the structure of a window cut before removal? Such a window gives away how
    many never-removed tokens are left in it and whether the whole history fits. The lead of each
    model over the count model refit with that structure for the model's own window, on complete
    records and at 90 % removed, and the change of the mean lead between the two."""
    fold = patient_folds(sample.patients, FOLDS, seed_int(f"falsify|cue|{task}"))
    refit = {}
    for window in sorted(set(WINDOW_OF.values())):
        never_removed = tokens_in_window(records.never_removed_before, start, end, window)
        fits = end - start <= window_body(window)
        structure = np.c_[np.log1p(never_removed), never_removed == 0, fits].astype(float)
        for x in COMPLETE_AND_90:
            refit[(window, x)] = refit_count_model(sample, structure, fold, x)
    mean_lead = {
        x: Estimate.mean([aurocs[(m, "A1", x)] - refit[(WINDOW_OF[m], x)] for m in MODELS])
        for x in COMPLETE_AND_90
    }
    return dict(
        lead_over_refit_count_model={str(x): mean_lead[x].rounded() for x in COMPLETE_AND_90},
        lead_change_0_to_90_refit=(mean_lead[0.9] - mean_lead[0.0]).rounded(),
    )
