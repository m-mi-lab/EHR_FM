"""Risk estimates and alerts on thinned records, paired sample, as declared in plans/ALERTS_PLAN.md:
scores every model and the count model, then collects the numbers at 50 and 90 % removed, cut and
refilled windows, and the data of the alert figures. "eo" is the expected over the observed number
of events."""

import numpy as np

from src.evaluation.alert_quantities import (
    BUDGET,
    FRACTIONS,
    SCORERS,
    CrossFitted,
    mean_over_models,
)
from src.evaluation.alerts_cut_window import (
    LOG_EO_MARGIN,
    SENSITIVITY_MARGIN,
    add_declared_at_90,
    alert_performance,
    risk_estimates,
)
from src.evaluation.alerts_refilled import add_refilled_reset, refilled_alerts
from src.evaluation.cross_fitting import FOLDS
from src.evaluation.samples import REFILLED_FRACTIONS, sample_size
from src.evaluation.sweep_results import MODELS, TASKS


def declared_design():
    return dict(
        budget=BUDGET,
        folds=FOLDS,
        eo_margin_ratio=[float(np.exp(-LOG_EO_MARGIN)), float(np.exp(LOG_EO_MARGIN))],
        sensitivity_margin=SENSITIVITY_MARGIN,
    )


def score_every_scorer(task, sample):
    """Quantities of the fourteen models and the count model; who is thinned in a mixed site."""
    cross_fitted = CrossFitted(task, sample)
    quantities = {}
    for scorer in SCORERS:
        scores = {x: np.asarray(sample.predictions[(scorer, "A1", x)], float) for x in FRACTIONS}
        refilled = {
            x: np.asarray(sample.refilled[(scorer, x)], float)
            for x in REFILLED_FRACTIONS
            if (scorer, x) in sample.refilled
        }
        quantities[scorer] = cross_fitted.quantities(scores, refilled)
    return quantities, cross_fitted.thinned


def on_complete_records(sample, quantities):
    return dict(
        **sample_size(sample.labels, sample.patients),
        prevalence=float(np.average(sample.labels, weights=sample.weights)),
        eo_raw_complete=dict(
            models_min=float(min(quantities[m].eo_raw.est for m in MODELS)),
            models_max=float(max(quantities[m].eo_raw.est for m in MODELS)),
            count=quantities["count"].eo_raw.summary(),
            per_model={m: quantities[m].eo_raw.summary() for m in MODELS},
        ),
        eo_complete=mean_over_models(quantities, lambda q: q.eo[0.0]).summary(),
        slope_complete=mean_over_models(quantities, lambda q: q.calibration_slope[0.0]).summary(),
    )


def figure_data(quantities):
    """The models' mean sensitivity and alert rate on the complete record and, with the window
    refilled, at half and at 90 % removed."""

    def mean(pick):
        return mean_over_models(quantities, pick).with_ci()

    return dict(
        sensitivity=[mean(lambda q: q.sensitivity[(BUDGET, 0.0)])]
        + [mean(lambda q: q.sensitivity_refilled[x]) for x in REFILLED_FRACTIONS],
        rate=[mean(lambda q: q.alert_rate[(BUDGET, 0.0)])]
        + [mean(lambda q: q.alert_rate_refilled[x]) for x in REFILLED_FRACTIONS],
    )


def alerts_statistics(samples):
    """Numbers of the key alerts, figure data per task, the shares a re-set threshold recovers."""
    numbers = declared_design()
    figures, recovered = {}, {}
    for task in TASKS:
        quantities, thinned_shares = score_every_scorer(task, samples[task])
        task_numbers = on_complete_records(samples[task], quantities)
        for fraction in (0.5, 0.9):
            key = str(fraction)
            task_numbers[f"eo_{key}"] = risk_estimates(task, quantities, fraction)
            task_numbers[f"alert_{key}"] = alert_performance(task, quantities, fraction)
            task_numbers[f"refilled_{key}"] = refilled_alerts(task, quantities, fraction)
        add_declared_at_90(task_numbers, task, quantities, thinned_shares)
        recovered[task] = add_refilled_reset(
            task_numbers["refilled_0.9"], task, quantities, thinned_shares
        )
        numbers[task] = task_numbers
        figures[task] = figure_data(quantities)
    return numbers, figures, recovered
