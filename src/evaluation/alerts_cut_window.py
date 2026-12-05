"""Risk estimates and alerts with the window cut before removal. At one fraction removed: the drift
of the recalibrated risk (expected over observed events, E/O) and what the alert set on complete
records still catches; the log E/O change and the change in sensitivity are primary at 90 %.
At 90 % also the equivalence tests with the declared margins, the other alert budgets, the
threshold re-set on the site's own scores (every record thinned, or those of a share of the
patients) and the spread of the drift between the models."""

import numpy as np

from src.evaluation.alert_quantities import (
    BUDGET,
    BUDGETS,
    SCORERS,
    as_ratio,
    mean_over_models,
    percent,
)
from src.evaluation.bootstrap import Estimate, heterogeneity
from src.evaluation.statistical_tests import (
    EXPLORATORY,
    MEAN_OF_MODELS,
    heterogeneity_test,
    patient_test,
)
from src.evaluation.sweep_results import MODELS, TASK_LABEL

LOG_EO_MARGIN = float(np.log(1.1))
SENSITIVITY_MARGIN = 0.05
RISK_AND_ALERTS = "equivalence, risk and alerts"


def risk_estimates(task, quantities, fraction):
    """Drift of the recalibrated risk at one fraction removed; log E/O change primary at 90 %."""
    sample_name = f"paired sample, {TASK_LABEL[task]}"
    key = str(fraction)
    changes = [quantities[m].log_eo_change[fraction] for m in MODELS]
    return dict(
        log_ratio=patient_test(
            f"eo-{task}-{key}",
            f"risk estimates recalibrated on complete records: log E/O at {percent(fraction)} % removed minus on the complete record",
            sample_name,
            len(MODELS),
            Estimate.mean(changes),
            unit=MEAN_OF_MODELS,
            family="primary" if fraction == 0.9 else EXPLORATORY,
        ),
        ratio=as_ratio(Estimate.mean(changes)),
        range_models=[
            float(np.exp(min(change.est for change in changes))),
            float(np.exp(max(change.est for change in changes))),
        ],
        models_below_one=int(sum(change.ci()[1] < 0 for change in changes)),
        models_above_one=int(sum(change.ci()[0] > 0 for change in changes)),
        count_ratio=as_ratio(quantities["count"].log_eo_change[fraction]),
        risk_complete=mean_over_models(quantities, lambda q: q.risk[0.0]).summary(),
        risk=mean_over_models(quantities, lambda q: q.risk[fraction]).summary(),
        slope=mean_over_models(quantities, lambda q: q.calibration_slope[fraction]).summary(),
        per_model={scorer: quantities[scorer].eo[fraction].summary() for scorer in SCORERS},
        slope_change=patient_test(
            f"slope-{task}-{key}",
            f"calibration slope at {percent(fraction)} % removed minus on the complete record",
            sample_name,
            len(MODELS),
            mean_over_models(
                quantities, lambda q: q.calibration_slope[fraction] - q.calibration_slope[0.0]
            ),
            unit=MEAN_OF_MODELS,
        ),
    )


def alert_performance(task, quantities, fraction):
    """What the alert set on complete records catches at one fraction removed; primary at 90 %."""
    sample_name = f"paired sample, {TASK_LABEL[task]}"
    key = str(fraction)
    thinned, complete = (BUDGET, fraction), (BUDGET, 0.0)

    def mean(pick):
        return mean_over_models(quantities, pick)

    def change(q):
        return q.sensitivity[thinned] - q.sensitivity[complete]

    def rate_change(q):
        return q.alert_rate[thinned] - q.alert_rate[complete]

    sensitivity_change = mean(change)
    recovered = mean(lambda q: q.sensitivity_reset[thinned] - q.sensitivity[thinned])
    return dict(
        sensitivity_change=patient_test(
            f"sensitivity-{task}-{key}",
            f"sensitivity of an alert set on complete records to flag {percent(BUDGET)} % of admissions, {percent(fraction)} % removed minus the complete record",
            sample_name,
            len(MODELS),
            sensitivity_change,
            unit=MEAN_OF_MODELS,
            family="primary" if fraction == 0.9 else EXPLORATORY,
        ),
        sensitivity_complete=mean(lambda q: q.sensitivity[complete]).summary(),
        sensitivity=mean(lambda q: q.sensitivity[thinned]).summary(),
        sensitivity_reset=mean(lambda q: q.sensitivity_reset[thinned]).summary(),
        rate_complete=mean(lambda q: q.alert_rate[complete]).summary(),
        rate=mean(lambda q: q.alert_rate[thinned]).summary(),
        ppv_complete=mean(lambda q: q.ppv[complete]).summary(),
        ppv=mean(lambda q: q.ppv[thinned]).summary(),
        rate_change=patient_test(
            f"rate-{task}-{key}",
            f"alert rate at the validated threshold, {percent(fraction)} % removed minus the complete record",
            sample_name,
            len(MODELS),
            mean(rate_change),
            unit=MEAN_OF_MODELS,
        ),
        ppv_change=patient_test(
            f"ppv-{task}-{key}",
            f"positive predictive value of the alert, {percent(fraction)} % removed minus the complete record",
            sample_name,
            len(MODELS),
            mean(lambda q: q.ppv[thinned] - q.ppv[complete]),
            unit=MEAN_OF_MODELS,
        ),
        recovered_by_reset=patient_test(
            f"reset-{task}-{key}",
            f"sensitivity at the re-set threshold minus at the validated threshold, {percent(fraction)} % removed",
            sample_name,
            len(MODELS),
            recovered,
            unit=MEAN_OF_MODELS,
        ),
        share_recovered=Estimate(
            -recovered.est / sensitivity_change.est,
            -recovered.resamples / sensitivity_change.resamples,
        ).summary(),
        lost_with_discrimination=patient_test(
            f"lost-with-discrimination-{task}-{key}",
            f"sensitivity on the complete record minus at the re-set threshold, {percent(fraction)} % removed",
            sample_name,
            len(MODELS),
            mean(lambda q: q.sensitivity[complete] - q.sensitivity_reset[thinned]),
            unit=MEAN_OF_MODELS,
        ),
        models_ci_below_zero=int(sum(change(quantities[m]).ci()[1] < 0 for m in MODELS)),
        models_ci_above_zero=int(sum(change(quantities[m]).ci()[0] > 0 for m in MODELS)),
        count=dict(
            sensitivity_change=change(quantities["count"]).summary(),
            rate=quantities["count"].alert_rate[thinned].summary(),
        ),
        models_rate_lower=int(sum(rate_change(quantities[m]).ci()[1] < 0 for m in MODELS)),
        models_rate_higher=int(sum(rate_change(quantities[m]).ci()[0] > 0 for m in MODELS)),
        per_model={
            scorer: dict(
                sensitivity_change=change(quantities[scorer]).summary(),
                rate=quantities[scorer].alert_rate[thinned].summary(),
                rate_change=rate_change(quantities[scorer]).summary(),
                ppv_change=(
                    quantities[scorer].ppv[thinned] - quantities[scorer].ppv[complete]
                ).summary(),
                eo_ratio=as_ratio(quantities[scorer].log_eo_change[fraction]),
            )
            for scorer in SCORERS
        },
    )


def reset_shares(quantities, thinned_shares, design):
    """Share of the sensitivity lost at 90 % that a re-set threshold recovers, by share thinned."""

    def mean(pick):
        return mean_over_models(quantities, pick)

    def thinned(q):
        return q.sensitivity[(BUDGET, 0.9)] if design == "cut" else q.sensitivity_refilled[0.9]

    def reset(q):
        if design == "cut":
            return q.sensitivity_reset[(BUDGET, 0.9)]
        return q.sensitivity_reset_refilled[0.9]

    lost = mean(lambda q: q.sensitivity[(BUDGET, 0.0)] - thinned(q))
    shares = {"1.0": mean(lambda q: reset(q) - thinned(q)) / lost}
    for share in thinned_shares:
        site = (share, design)
        lost = mean(lambda q: q.mixed_site[site]["complete"] - q.mixed_site[site]["validated"])
        got = mean(lambda q: q.mixed_site[site]["reset"] - q.mixed_site[site]["validated"])
        shares[str(share)] = got / lost
    return shares


def drift_heterogeneity(test_id, changes, fraction, sample_name, family):
    """Do the models' risk estimates drift alike? Wald test on their log E/O changes."""
    spread = heterogeneity(changes)
    heterogeneity_test(
        test_id,
        f"the models' recalibrated risk estimates drift differently at {percent(fraction)} % removed (log E/O change)",
        sample_name,
        len(MODELS),
        spread,
        statistic=f"Wald chi2({spread['df']}) = {spread['wald']:.0f}",
        test_name="Wald test that all models drift alike, bootstrap covariance of the 14 log E/O changes",
        note=f"E/O change from x{np.exp(spread['min']):.2f} to x{np.exp(spread['max']):.2f}",
        family=family,
    )
    return spread


def add_declared_at_90(numbers, task, quantities, thinned_shares):
    sample_name = f"paired sample, {TASK_LABEL[task]}"
    thinned, complete = (BUDGET, 0.9), (BUDGET, 0.0)

    def mean(pick):
        return mean_over_models(quantities, pick)

    numbers["eo_0.9"]["equivalence"] = patient_test(
        f"eo-{task}-0.9-equivalence",
        "risk estimates unchanged within an E/O ratio of 0.9 to 1.1 at 90 % removed",
        sample_name,
        len(MODELS),
        mean(lambda q: q.log_eo_change[0.9]),
        kind="equivalence",
        unit=MEAN_OF_MODELS,
        family=RISK_AND_ALERTS,
        margin=LOG_EO_MARGIN,
    )
    numbers["alert_0.9"]["equivalence"] = patient_test(
        f"sensitivity-{task}-0.9-equivalence",
        f"alert sensitivity unchanged within ±{SENSITIVITY_MARGIN} at 90 % removed",
        sample_name,
        len(MODELS),
        mean(lambda q: q.sensitivity[thinned] - q.sensitivity[complete]),
        kind="equivalence",
        unit=MEAN_OF_MODELS,
        family=RISK_AND_ALERTS,
        margin=SENSITIVITY_MARGIN,
    )
    numbers["alert_0.9"]["budgets"] = {
        str(budget): patient_test(
            f"sensitivity-{task}-0.9-budget{percent(budget)}",
            f"sensitivity of an alert flagging {percent(budget)} % of admissions, 90 % removed minus the complete record",
            sample_name,
            len(MODELS),
            mean(lambda q: q.sensitivity[(budget, 0.9)] - q.sensitivity[(budget, 0.0)]),
            unit=MEAN_OF_MODELS,
        )
        for budget in BUDGETS
        if budget != BUDGET
    }
    shares = reset_shares(quantities, thinned_shares, "cut")
    numbers["alert_0.9"]["reset_shares"] = {key: share.summary() for key, share in shares.items()}
    numbers["alert_0.9"]["reset_contrast"] = {
        str(share): patient_test(
            f"reset-contrast-{task}-0.9-thinned{share}",
            f"share of the lost sensitivity recovered by re-setting on scores: every record thinned minus {percent(share)} % of the patients' records thinned, 90 % removed",
            sample_name,
            len(MODELS),
            shares["1.0"] - shares[str(share)],
            unit=MEAN_OF_MODELS,
        )
        for share in thinned_shares
    }
    numbers["eo_0.9"]["heterogeneity"] = drift_heterogeneity(
        f"eo-heterogeneity-{task}-0.9",
        [quantities[m].log_eo_change[0.9] for m in MODELS],
        0.9,
        sample_name,
        EXPLORATORY,
    )
