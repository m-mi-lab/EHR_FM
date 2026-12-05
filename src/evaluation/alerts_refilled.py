"""Risk estimates and alerts with the window refilled after removal, against the window cut before
removal. A sensitivity analysis in the refilled-window family of tests (plans/REFILL_PLAN.md).
"eo" is the expected over the observed number of events."""

from src.evaluation.alert_quantities import BUDGET, as_ratio, mean_over_models, percent
from src.evaluation.alerts_cut_window import drift_heterogeneity, reset_shares
from src.evaluation.refilled_window import REFILLED_FAMILY
from src.evaluation.statistical_tests import MEAN_OF_MODELS, patient_test
from src.evaluation.sweep_results import MODELS, TASK_LABEL


def refilled_alerts(task, quantities, fraction):
    """Drift of the risk and change in sensitivity at one fraction, refilled and against cut."""
    sample_name = f"paired sample, {TASK_LABEL[task]}, refilled window"
    key = str(fraction)
    thinned, complete = (BUDGET, fraction), (BUDGET, 0.0)

    def mean(pick):
        return mean_over_models(quantities, pick)

    def rate_change(q):
        return q.alert_rate_refilled[fraction] - q.alert_rate[complete]

    log_eo_change = mean(lambda q: q.log_eo_change_refilled[fraction])
    return dict(
        eo=patient_test(
            f"refilled-eo-{task}-{key}",
            f"risk estimates recalibrated on complete records: log E/O at {percent(fraction)} % removed minus on the complete record, refilled window",
            sample_name,
            len(MODELS),
            log_eo_change,
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        eo_ratio=as_ratio(log_eo_change),
        eo_refilled_minus_cut=patient_test(
            f"refilled-vs-cut-eo-{task}-{key}",
            f"log E/O at {percent(fraction)} % removed, refilled minus cut window",
            sample_name,
            len(MODELS),
            mean(lambda q: q.log_eo_change_refilled[fraction] - q.log_eo_change[fraction]),
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        sensitivity_change=patient_test(
            f"refilled-sensitivity-{task}-{key}",
            f"sensitivity of the alert set on complete records, {percent(fraction)} % removed minus the complete record, refilled window",
            sample_name,
            len(MODELS),
            mean(lambda q: q.sensitivity_refilled[fraction] - q.sensitivity[complete]),
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        sensitivity=mean(lambda q: q.sensitivity_refilled[fraction]).summary(),
        sensitivity_refilled_minus_cut=patient_test(
            f"refilled-vs-cut-sensitivity-{task}-{key}",
            f"alert sensitivity at {percent(fraction)} % removed, refilled minus cut window",
            sample_name,
            len(MODELS),
            mean(lambda q: q.sensitivity_refilled[fraction] - q.sensitivity[thinned]),
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        ),
        rate=mean(lambda q: q.alert_rate_refilled[fraction]).summary(),
        models_rate_lower=int(sum(rate_change(quantities[m]).ci()[1] < 0 for m in MODELS)),
        models_rate_higher=int(sum(rate_change(quantities[m]).ci()[0] > 0 for m in MODELS)),
        models_eo_below_one=int(
            sum(quantities[m].log_eo_change_refilled[fraction].ci()[1] < 0 for m in MODELS)
        ),
        models_eo_above_one=int(
            sum(quantities[m].log_eo_change_refilled[fraction].ci()[0] > 0 for m in MODELS)
        ),
        per_model={
            m: dict(
                eo_ratio=as_ratio(quantities[m].log_eo_change_refilled[fraction]),
                rate=quantities[m].alert_rate_refilled[fraction].summary(),
                sensitivity_change=(
                    quantities[m].sensitivity_refilled[fraction]
                    - quantities[m].sensitivity[complete]
                ).summary(),
            )
            for m in MODELS
        },
    )


def add_refilled_reset(numbers, task, quantities, thinned_shares):
    """The re-set threshold and the spread of the drift at 90 %; returns the shares recovered."""
    sample_name = f"paired sample, {TASK_LABEL[task]}, refilled window"
    shares = reset_shares(quantities, thinned_shares, "refilled")
    numbers["reset_shares"] = {key: share.summary() for key, share in shares.items()}
    numbers["reset_recovered"] = patient_test(
        f"refilled-reset-{task}-0.9",
        "sensitivity at the threshold re-set on refilled scores minus at the validated threshold, 90 % removed",
        sample_name,
        len(MODELS),
        mean_over_models(
            quantities, lambda q: q.sensitivity_reset_refilled[0.9] - q.sensitivity_refilled[0.9]
        ),
        unit=MEAN_OF_MODELS,
        family=REFILLED_FAMILY,
    )
    numbers["reset_contrast"] = {
        str(share): patient_test(
            f"refilled-reset-contrast-{task}-0.9-thinned{share}",
            f"share recovered by re-setting on scores, refilled window: every record thinned minus {percent(share)} % of the patients' records thinned, 90 % removed",
            sample_name,
            len(MODELS),
            shares["1.0"] - shares[str(share)],
            unit=MEAN_OF_MODELS,
            family=REFILLED_FAMILY,
        )
        for share in thinned_shares
    }
    numbers["eo_heterogeneity"] = drift_heterogeneity(
        f"refilled-eo-heterogeneity-{task}-0.9",
        [quantities[m].log_eo_change_refilled[0.9] for m in MODELS],
        0.9,
        sample_name,
        REFILLED_FAMILY,
    )
    return {key: share.with_ci() for key, share in shares.items()}
