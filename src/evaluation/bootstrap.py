"""Bootstrap machinery shared by the statistics: an estimate with its value in every resample, resample
counts for patients or admissions, the AUROC of every resample at once, and the test that several
estimates are equal."""

import numpy as np
import scipy.stats as st
from sklearn.metrics import roc_auc_score

from src import config

RESAMPLES = config.study()["sample"]["resamples"]


class Estimate:
    """A point estimate (est) with its value in every bootstrap resample (resamples); arithmetic
    keeps the pairing."""

    def __init__(self, est, resamples):
        self.est = float(est)
        self.resamples = np.asarray(resamples, float)

    def __sub__(self, other):
        return type(self)(self.est - other.est, self.resamples - other.resamples)

    def __truediv__(self, other):
        if isinstance(other, Estimate):
            return type(self)(self.est / other.est, self.resamples / other.resamples)
        return type(self)(self.est / other, self.resamples / other)

    @classmethod
    def mean(cls, estimates):
        estimates = list(estimates)
        return cls(
            np.mean([e.est for e in estimates]), np.mean([e.resamples for e in estimates], axis=0)
        )

    @classmethod
    def of(cls, statistic, estimates):
        """A statistic of a dict of estimates: on the point estimates and on every resample."""
        return cls(
            statistic({key: e.est for key, e in estimates.items()}),
            [
                statistic({key: e.resamples[b] for key, e in estimates.items()})
                for b in range(RESAMPLES)
            ],
        )

    def map(self, function):
        """The estimate after a function, applied to the point estimate and to every resample."""
        return type(self)(function(self.est), function(self.resamples))

    def se(self):
        return float(self.resamples.std(ddof=1))

    def ci(self, level=95):
        tail = (100 - level) / 2
        return [
            float(np.percentile(self.resamples, tail)),
            float(np.percentile(self.resamples, 100 - tail)),
        ]

    def p(self):
        """Two-sided P from the bootstrap standard error (normal approximation)."""
        return float(2 * st.norm.sf(abs(self.est) / self.se())) if self.se() > 0 else float("nan")

    def p_equivalence(self, margin):
        """The larger P of the two one-sided tests that the estimate lies within the margin."""
        return float(
            max(
                st.norm.sf((margin - self.est) / self.se()),
                st.norm.sf((self.est + margin) / self.se()),
            )
        )

    def with_ci(self):
        return [self.est] + self.ci()

    def summary(self):
        return dict(
            est=self.est,
            ci=self.ci(),
            se=self.se(),
            z=self.est / self.se() if self.se() > 0 else None,
            p=self.p(),
        )

    def rounded(self, digits=4):
        """The estimate and its 95 % interval to a few digits, and P to three significant ones."""
        return dict(
            est=round(self.est, digits),
            ci=[round(bound, digits) for bound in self.ci()],
            p=float(f"{self.p():.3g}"),
        )


def patient_resample_counts(patients, seed):
    """counts[b, i]: copies of admission i when resample b draws patients with replacement."""
    unique, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
            for _ in range(RESAMPLES)
        ]
    ).astype(np.int16)[:, inverse]


def admission_resample_counts(n, seed):
    """counts[b, i]: copies of admission i when resample b draws admissions with replacement."""
    rng = np.random.default_rng(seed)
    return np.stack(
        [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(RESAMPLES)]
    ).astype(np.int16)


def auroc_terms(labels, scores, counts, chunk=250):
    """Numerator and denominator of the Mann-Whitney AUROC of every resample (ties count half)."""
    counts = np.atleast_2d(counts)
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    positive = np.asarray(labels)[order].astype(bool)
    starts_group = np.r_[True, sorted_scores[1:] != sorted_scores[:-1]]
    group = np.cumsum(starts_group) - 1
    first = np.flatnonzero(starts_group)
    last = np.r_[first[1:] - 1, len(sorted_scores) - 1]
    group_first, group_last = first[group], last[group]
    numerators, denominators = [], []
    for start in range(0, len(counts), chunk):
        copies = counts[start : start + chunk][:, order].astype(np.float64)
        negatives = np.cumsum(np.where(positive, 0.0, copies), axis=1)
        below = np.where(group_first > 0, negatives[:, np.maximum(group_first - 1, 0)], 0.0)
        tied = negatives[:, group_last] - below
        positives = np.where(positive, copies, 0.0)
        numerators.append((positives * (below + 0.5 * tied)).sum(1))
        denominators.append(positives.sum(1) * negatives[:, -1])
    return np.concatenate(numerators), np.concatenate(denominators)


def auroc(labels, scores, counts):
    """AUROC from scikit-learn with the Mann-Whitney AUROC of every resample."""
    numerators, denominators = auroc_terms(labels, scores, counts)
    return Estimate(roc_auc_score(labels, scores), numerators / denominators)


def wald_equal(estimates):
    """Wald chi-square that all estimates are equal, with the covariance of their resamples."""
    est = np.array([e.est for e in estimates])
    resamples = np.stack([e.resamples for e in estimates])
    k = len(estimates)
    contrasts = (np.eye(k) - 1.0 / k)[:-1]
    differences = contrasts @ est
    return float(
        differences @ np.linalg.solve(contrasts @ np.cov(resamples) @ contrasts.T, differences)
    )


def heterogeneity(estimates):
    """Spread between the models against the spread that patient sampling alone would give."""
    est = np.array([e.est for e in estimates])
    resamples = np.stack([e.resamples for e in estimates])
    observed = est.var(ddof=1)
    sampling = (resamples - est[:, None]).var(axis=0, ddof=1)
    wald = wald_equal(estimates)
    df = len(estimates) - 1
    return dict(
        n_models=len(estimates),
        min=float(est.min()),
        max=float(est.max()),
        ratio=float(est.max() / est.min()),
        sd_observed=float(np.sqrt(observed)),
        sd_from_patient_sampling=float(np.sqrt(sampling.mean())),
        sd_between_models=float(np.sqrt(max(observed - sampling.mean(), 0.0))),
        p_bootstrap=float((1 + np.sum(sampling >= observed)) / (RESAMPLES + 1)),
        wald=wald,
        df=df,
        p=float(st.chi2.sf(wald, df)),
    )
