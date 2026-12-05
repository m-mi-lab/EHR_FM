"""Building blocks of what is fitted on other patients' records (the risk and alert analysis, the
refit count model): folds of patients, logistic recalibration, the alert threshold for a budget,
and the patients thinned in a mixed site."""

import numpy as np

from src.experiments.sample import seed_int

FOLDS = 5


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def patient_folds(patients, k, seed):
    """Fold of every admission; all admissions of a patient share a fold."""
    unique, inverse = np.unique(patients, return_inverse=True)
    fold = np.empty(len(unique), int)
    fold[np.random.default_rng(seed).permutation(len(unique))] = np.arange(len(unique)) % k
    return fold[inverse]


def thinned_in_mixed_site(patients, task):
    """By share of patients thinned (25 % and 50 %): 1.0 for the admissions of those patients."""
    unique, inverse = np.unique(patients, return_inverse=True)
    return {
        share: (
            np.random.default_rng(seed_int(f"falsify|mixed|{task}|{share}")).random(len(unique))
            < share
        )[inverse].astype(float)
        for share in (0.25, 0.5)
    }


def alert_threshold(scores, weights, budget):
    """The score above which a share budget of the weighted admissions falls."""
    order = np.argsort(-scores, kind="stable")
    cumulative_share = np.cumsum(weights[order]) / weights.sum()
    return float(
        scores[order][min(int(np.searchsorted(cumulative_share, budget)), len(scores) - 1)]
    )


def fit_logistic(z, y, weights):
    """Weighted logistic regression of y on z by Newton-Raphson, one fit per row of weights."""
    weights = np.atleast_2d(weights)
    intercept = np.zeros(len(weights))
    slope = np.ones(len(weights))
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(intercept[:, None] + slope[:, None] * z)))
        residual = weights * (y - mu)
        variance = weights * mu * (1 - mu)
        g0, g1 = residual.sum(1), residual @ z
        h00, h01, h11 = variance.sum(1), variance @ z, variance @ (z * z)
        det = h00 * h11 - h01**2
        step_intercept = (h11 * g0 - h01 * g1) / det
        step_slope = (h00 * g1 - h01 * g0) / det
        intercept += step_intercept
        slope += step_slope
        if max(np.abs(step_intercept).max(), np.abs(step_slope).max()) < 1e-9:
            return intercept, slope
    raise RuntimeError("logistic regression did not converge")


def recalibrate(scores, intercept, slope):
    """Risk after the logistic recalibration of the logit of the scores."""
    return 1 / (1 + np.exp(-(intercept + slope * logit(scores))))
