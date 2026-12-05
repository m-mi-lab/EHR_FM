"""The list of statistical tests behind the report: how a test is recorded, the Holm correction
within each family of tests except the two exploratory ones, and the role of each test (primary,
equivalence or exploratory)."""

from statsmodels.stats.multitest import multipletests

from src.evaluation.bootstrap import RESAMPLES
from src.evaluation.sweep_results import MODELS

ALPHA = 0.05
EQUIVALENCE_MARGIN = 0.005
MEAN_OF_MODELS = "patients; mean of the models"
FIXED_CHECKPOINTS = "patients; fixed checkpoints"
EXPLORATORY = "exploratory"
MODELS_AS_UNIT = "exploratory, models as the unit"
TESTS = []


def patient_test(
    test_id,
    claim,
    sample,
    n,
    estimate,
    kind="difference",
    unit="patients",
    note="",
    family=EXPLORATORY,
    margin=EQUIVALENCE_MARGIN,
):
    """Record a difference or equivalence test on patient resamples; return the summary."""
    summary = estimate.summary()
    if kind == "difference" and summary["z"] is None:
        raise ValueError(f"test {test_id}: the bootstrap standard error is zero or undefined")
    equivalence = kind == "equivalence"
    TESTS.append(
        dict(
            id=test_id,
            claim=claim,
            sample=sample,
            unit=unit,
            n=n,
            family=family,
            kind=kind,
            est=summary["est"],
            ci=estimate.ci(90) if equivalence else summary["ci"],
            ci_level=90 if equivalence else 95,
            se=summary["se"],
            statistic=(
                f"z = {summary['z']:.2f}"
                if kind == "difference"
                else f"two one-sided tests, margin ±{margin:.3g}"
            ),
            test=f"paired patient bootstrap, {RESAMPLES:,} resamples",
            p=estimate.p_equivalence(margin) if equivalence else summary["p"],
            note=note,
        )
    )
    return summary


def heterogeneity_test(test_id, claim, sample, n, spread, statistic, test_name, note, family):
    """Record the Wald test that the models share one value (spread: result of heterogeneity)."""
    TESTS.append(
        dict(
            id=test_id,
            claim=claim,
            sample=sample,
            unit=FIXED_CHECKPOINTS,
            n=n,
            family=family,
            kind="heterogeneity",
            est=spread["sd_between_models"],
            ci=None,
            ci_level=95,
            se=None,
            statistic=statistic,
            test=test_name,
            p=spread["p"],
            note=note,
        )
    )


def model_test(test_id, claim, est, ci, statistic, p, test_name, note=""):
    """Record a test on the full split with the fourteen models as the unit."""
    TESTS.append(
        dict(
            id=test_id,
            claim=claim,
            sample="full split",
            unit="models",
            n=len(MODELS),
            family=MODELS_AS_UNIT,
            kind="difference",
            est=est,
            ci=ci,
            ci_level=95,
            se=None,
            statistic=statistic,
            test=test_name,
            p=float(p),
            note=note,
        )
    )


def correct_within_families():
    """Holm-correct the P values of each family and record its size; exploratory P stays as it is."""
    for family in sorted({test["family"] for test in TESTS} - {EXPLORATORY, MODELS_AS_UNIT}):
        members = [test for test in TESTS if test["family"] == family]
        corrected = multipletests([test["p"] for test in members], method="holm")[1]
        for test, p_holm in zip(members, corrected):
            test["p_holm"] = float(p_holm)
            test["family_size"] = len(members)


def assign_roles():
    for test in TESTS:
        if test["family"] == "primary":
            test["role"] = "primary"
        elif test["family"].startswith("equivalence"):
            test["role"] = "equivalence"
        else:
            test["role"] = "exploratory"
