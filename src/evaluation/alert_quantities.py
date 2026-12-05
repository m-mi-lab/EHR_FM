"""Risk estimates and alerts of one scorer on the paired sample, as declared in
plans/ALERTS_PLAN.md: the recalibration and the alert thresholds are fitted on complete records of
the other folds of patients and applied to thinned records. Rates are weighted to the held-out
cohort and resampled by patient. "eo" is the expected over the observed number of events."""

from dataclasses import dataclass

import numpy as np

from src.evaluation.bootstrap import RESAMPLES, Estimate
from src.evaluation.cross_fitting import (
    FOLDS,
    alert_threshold,
    fit_logistic,
    logit,
    patient_folds,
    recalibrate,
    thinned_in_mixed_site,
)
from src.evaluation.sweep_results import MODELS
from src.experiments.sample import seed_int

BUDGET = 0.10
BUDGETS = (0.05, 0.10, 0.20)
FRACTIONS = (0.0, 0.5, 0.9)
SCORERS = MODELS + ["count"]


@dataclass
class ScorerQuantities:
    """Estimates by fraction removed or by (alert budget, fraction); refilled ones by fraction."""

    eo: dict
    eo_raw: Estimate
    log_eo_change: dict
    calibration_slope: dict
    risk: dict
    sensitivity: dict
    alert_rate: dict
    ppv: dict
    sensitivity_reset: dict
    log_eo_change_refilled: dict
    sensitivity_refilled: dict
    alert_rate_refilled: dict
    sensitivity_reset_refilled: dict
    mixed_site: dict


def percent(share):
    return int(round(share * 100))


def as_ratio(log_estimate):
    """A log ratio and its interval, back on the ratio scale."""
    return [float(np.exp(log_estimate.est))] + [float(np.exp(v)) for v in log_estimate.ci()]


def mean_over_models(quantities, pick):
    """Mean over the fourteen models of the estimate that pick takes from a scorer's quantities."""
    return Estimate.mean([pick(quantities[m]) for m in MODELS])


class CrossFitted:
    """The paired sample of a task with its folds of patients, ready to score risk and alerts."""

    def __init__(self, task, sample):
        self.labels = sample.labels
        self.weights = sample.weights
        self.fold = patient_folds(sample.patients, FOLDS, seed_int(f"alerts|folds|{task}"))
        self.weighted_counts = sample.counts * sample.weights
        self.thinned = thinned_in_mixed_site(sample.patients, task)

    def rate(self, numerator, denominator):
        """Weighted total of the numerator over that of the denominator, in every resample."""
        return Estimate(
            np.sum(self.weights * numerator) / np.sum(self.weights * denominator),
            (self.weighted_counts @ numerator) / (self.weighted_counts @ denominator),
        )

    def calibration_slope(self, risk):
        z = logit(risk)
        return Estimate(
            fit_logistic(z, self.labels, self.weights)[1][0],
            np.concatenate(
                [
                    fit_logistic(z, self.labels, self.weighted_counts[start : start + 500])[1]
                    for start in range(0, RESAMPLES, 500)
                ]
            ),
        )

    def quantities(self, scores, refilled):
        """Every quantity of one scorer from its scores by fraction, window cut and refilled."""
        labels, weights, thinned = self.labels, self.weights, self.thinned
        n = len(labels)
        risk = {x: np.empty(n) for x in FRACTIONS}
        alert = {(budget, x): np.zeros(n) for budget in BUDGETS for x in FRACTIONS}
        alert_reset = {(budget, x): np.zeros(n) for budget in BUDGETS for x in FRACTIONS}
        risk_refilled = {x: np.empty(n) for x in refilled}
        alert_refilled = {x: np.zeros(n) for x in refilled}
        alert_reset_refilled = {x: np.zeros(n) for x in refilled}
        mixed = {
            (share, design): np.where(thinned[share] > 0, thinned_scores[0.9], scores[0.0])
            for share in thinned
            for design, thinned_scores in (("cut", scores), ("refilled", refilled))
            if 0.9 in thinned_scores
        }
        mixed_alert = {site: np.zeros(n) for site in mixed}
        mixed_alert_reset = {site: np.zeros(n) for site in mixed}
        for k in range(FOLDS):
            train, test = self.fold != k, self.fold == k
            intercept, slope = fit_logistic(
                logit(scores[0.0][train]), labels[train], weights[train]
            )
            validated = {
                budget: alert_threshold(scores[0.0][train], weights[train], budget)
                for budget in BUDGETS
            }
            for x in FRACTIONS:
                risk[x][test] = recalibrate(scores[x][test], intercept[0], slope[0])
                for budget in BUDGETS:
                    alert[(budget, x)][test] = scores[x][test] >= validated[budget]
                    alert_reset[(budget, x)][test] = scores[x][test] >= alert_threshold(
                        scores[x][train], weights[train], budget
                    )
            for x in refilled:
                risk_refilled[x][test] = recalibrate(refilled[x][test], intercept[0], slope[0])
                alert_refilled[x][test] = refilled[x][test] >= validated[BUDGET]
                alert_reset_refilled[x][test] = refilled[x][test] >= alert_threshold(
                    refilled[x][train], weights[train], BUDGET
                )
            for site in mixed:
                mixed_alert[site][test] = mixed[site][test] >= validated[BUDGET]
                mixed_alert_reset[site][test] = mixed[site][test] >= alert_threshold(
                    mixed[site][train], weights[train], BUDGET
                )
        everyone = np.ones(n)
        eo = {x: self.rate(risk[x], labels) for x in FRACTIONS}
        eo_refilled = {x: self.rate(risk_refilled[x], labels) for x in refilled}
        return ScorerQuantities(
            eo=eo,
            eo_raw=self.rate(scores[0.0], labels),
            log_eo_change={x: eo[x].map(np.log) - eo[0.0].map(np.log) for x in FRACTIONS},
            calibration_slope={x: self.calibration_slope(risk[x]) for x in FRACTIONS},
            risk={x: self.rate(risk[x], everyone) for x in FRACTIONS},
            sensitivity={at: self.rate(flag * labels, labels) for at, flag in alert.items()},
            alert_rate={at: self.rate(flag, everyone) for at, flag in alert.items()},
            ppv={at: self.rate(flag * labels, flag) for at, flag in alert.items()},
            sensitivity_reset={
                at: self.rate(flag * labels, labels) for at, flag in alert_reset.items()
            },
            log_eo_change_refilled={
                x: eo_refilled[x].map(np.log) - eo[0.0].map(np.log) for x in refilled
            },
            sensitivity_refilled={
                x: self.rate(alert_refilled[x] * labels, labels) for x in refilled
            },
            alert_rate_refilled={x: self.rate(alert_refilled[x], everyone) for x in refilled},
            sensitivity_reset_refilled={
                x: self.rate(flag * labels, labels) for x, flag in alert_reset_refilled.items()
            },
            mixed_site={
                site: self.sensitivity_among_thinned(
                    thinned[site[0]],
                    alert[(BUDGET, 0.0)],
                    mixed_alert[site],
                    mixed_alert_reset[site],
                )
                for site in mixed
            },
        )

    def sensitivity_among_thinned(self, thinned, complete, validated, reset):
        """Sensitivity among the thinned patients: complete, validated and re-set threshold."""
        events = self.labels * thinned
        return dict(
            complete=self.rate(complete * self.labels * thinned, events),
            validated=self.rate(validated * self.labels * thinned, events),
            reset=self.rate(reset * self.labels * thinned, events),
        )
