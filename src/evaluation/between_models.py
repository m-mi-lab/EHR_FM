"""Which models lose more under random removal, and what could explain it. Paired sample: the
family means and their pairwise differences, the two Mistrals against the rest, the slope of the
loss on model size, 512 against 2,048 tokens, and the share of its AUROC a model keeps with all
content removed. Full split with the fourteen models as the unit: the mean loss by family and
against size; its permutation tests draw from one random generator, in the order of the code."""

import itertools

import numpy as np
import scipy.stats as st

from src.evaluation.bootstrap import Estimate
from src.evaluation.statistical_tests import (
    EQUIVALENCE_MARGIN,
    FIXED_CHECKPOINTS,
    model_test,
    patient_test,
)
from src.evaluation.sweep_results import (
    FAMILIES,
    FAMILY_OF,
    LOG_PARAMETERS,
    MODEL_LABEL,
    MODELS,
    TASK_LABEL,
    WINDOW_OF,
    mean_sweep_loss,
)

PERMUTATIONS = 20000
SEED = 20261123
DF_BETWEEN = len(FAMILIES) - 1
DF_WITHIN = len(MODELS) - len(FAMILIES)
DF_SLOPE = len(MODELS) - 2


def size_slope(values):
    """Least-squares slope of values (by model) per tenfold more parameters."""
    size = np.array([LOG_PARAMETERS[m] for m in values])
    centred = size - size.mean()
    return float((centred * np.array(list(values.values()))).sum() / (centred**2).sum())


def within_family_slope(values):
    """Slope of values (by model) per tenfold more parameters, both centred within each family."""
    relatives = {m: [k for k in values if FAMILY_OF[k] == FAMILY_OF[m]] for m in values}
    size = {
        m: LOG_PARAMETERS[m] - np.mean([LOG_PARAMETERS[k] for k in relatives[m]]) for m in values
    }
    centred = {m: values[m] - np.mean([values[k] for k in relatives[m]]) for m in values}
    return float(sum(size[m] * centred[m] for m in values) / sum(size[m] ** 2 for m in values))


def between_models(task, aurocs, fraction):
    """Paired sample at one fraction removed: families, size and window length."""
    sample = f"paired sample, {TASK_LABEL[task]}"
    key = str(fraction)
    percent = int(fraction * 100)
    loss = {m: aurocs[(m, "A1", 0.0)] - aurocs[(m, "A1", fraction)] for m in MODELS}
    family_mean = {
        family: Estimate.mean([loss[m] for m in members]) for family, members in FAMILIES
    }
    families = dict(
        n_models=len(MODELS),
        mean={family: family_mean[family].summary() for family in family_mean},
        pairs={
            f"{a} minus {b}": patient_test(
                f"family-{task}-{key}-{a}-{b}",
                f"loss at {percent} % removed, {a} minus {b} (means of their checkpoints)",
                sample,
                len(MODELS),
                family_mean[a] - family_mean[b],
                unit=FIXED_CHECKPOINTS,
                family=f"family pairs, {TASK_LABEL[task]}, {percent} %",
                note="a difference between these checkpoints on new patients; one training run each, so not yet a difference between architectures",
            )
            for a, b in itertools.combinations(family_mean, 2)
        },
        mistral_minus_rest=patient_test(
            f"mistral-{task}-{key}",
            f"loss at {percent} % removed, the two Mistrals minus the other {len(MODELS) - 2} models",
            sample,
            len(MODELS),
            family_mean["Mistral"]
            - Estimate.mean([loss[m] for m in MODELS if FAMILY_OF[m] != "Mistral"]),
            unit=FIXED_CHECKPOINTS,
        ),
    )
    size = dict(
        n_models=len(MODELS),
        slope_per_tenfold=patient_test(
            f"size-{task}-{key}",
            f"slope of the loss at {percent} % removed per tenfold more parameters, across all models",
            sample,
            len(MODELS),
            Estimate.of(size_slope, loss),
            unit=FIXED_CHECKPOINTS,
        ),
        within_family=patient_test(
            f"size-within-family-{task}-{key}",
            f"slope of the loss at {percent} % removed per tenfold more parameters, within families",
            sample,
            len(MODELS),
            Estimate.of(within_family_slope, loss),
            unit=FIXED_CHECKPOINTS,
        ),
    )
    short = [m for m in MODELS if WINDOW_OF[m] == 512]
    long = [m for m in MODELS if WINDOW_OF[m] == 2048]
    window = dict(
        n_512=len(short),
        n_2048=len(long),
        diff_512_minus_2048=(
            Estimate.mean([loss[m] for m in short]) - Estimate.mean([loss[m] for m in long])
        ).summary(),
        note="aliased with family: descriptive",
    )
    return {f"families_{key}": families, f"size_{key}": size, f"window_{key}": window}


def share_kept_without_content(aurocs):
    """Paired sample: the share of its AUROC above chance that each model keeps with all content
    removed, and its rank correlation with the model's loss at 90 % removed."""
    kept = {
        m: aurocs[(m, "A1", 1.0)].map(lambda v: v - 0.5)
        / aurocs[(m, "A1", 0.0)].map(lambda v: v - 0.5)
        for m in MODELS
    }
    loss = [(aurocs[(m, "A1", 0.0)] - aurocs[(m, "A1", 0.9)]).est for m in MODELS]
    return dict(
        per_model={MODEL_LABEL[m]: round(kept[m].est, 3) for m in MODELS},
        spearman_with_loss_90=round(
            float(st.spearmanr([kept[m].est for m in MODELS], loss).statistic), 3
        ),
    )


def family_differences(test_id, percent, losses, rng):
    """One-way ANOVA of the models' mean losses by family, with a permutation P."""
    model_family = np.array([FAMILY_OF[m] for m in MODELS])
    names = [family for family, _ in FAMILIES]
    groups = [losses[model_family == family] for family in names]
    f_statistic = st.f_oneway(*groups).statistic
    p_permutation = (
        1
        + sum(
            st.f_oneway(*[permuted[model_family == family] for family in names]).statistic
            >= f_statistic
            for permuted in (rng.permutation(losses) for _ in range(PERMUTATIONS))
        )
    ) / (PERMUTATIONS + 1)
    residuals = losses - np.array(
        [losses[model_family == family].mean() for family in model_family]
    )
    eta_squared = 1 - (residuals**2).sum() / ((losses - losses.mean()) ** 2).sum()
    model_test(
        test_id,
        f"mean loss differs between the five families, {percent} % removed (mean over tasks and removal orders)",
        float(eta_squared),
        None,
        f"F({DF_BETWEEN}, {DF_WITHIN}) = {f_statistic:.2f}; eta² = {eta_squared:.2f}",
        p_permutation,
        "one-way ANOVA F with a permutation P (20,000 permutations)",
        note="replicates within a family are different sizes, not repeated training runs",
    )
    return dict(
        means={family: float(group.mean()) for family, group in zip(names, groups)},
        n={family: len(group) for family, group in zip(names, groups)},
        F=float(f_statistic),
        df=[DF_BETWEEN, DF_WITHIN],
        p_permutation=float(p_permutation),
        eta2=float(eta_squared),
        within_family_sd=float(np.sqrt((residuals**2).sum() / DF_WITHIN)),
    )


def size_trend(test_id, percent, losses, rng):
    """Least-squares slope of the mean loss on log size, and Spearman's rho with a permutation P."""
    log_size = np.array([LOG_PARAMETERS[m] for m in MODELS])
    fit = st.linregress(log_size, losses)
    half_width = st.t.ppf(0.975, DF_SLOPE) * fit.stderr
    rho = st.spearmanr(log_size, losses).statistic
    p_permutation = (
        1
        + sum(
            abs(st.spearmanr(log_size, rng.permutation(losses)).statistic) >= abs(rho)
            for _ in range(PERMUTATIONS)
        )
    ) / (PERMUTATIONS + 1)
    p_equivalence = max(
        st.t.sf((fit.slope + EQUIVALENCE_MARGIN) / fit.stderr, DF_SLOPE),
        st.t.sf((EQUIVALENCE_MARGIN - fit.slope) / fit.stderr, DF_SLOPE),
    )
    half_width_90 = st.t.ppf(0.95, DF_SLOPE) * fit.stderr
    interval = [float(fit.slope - half_width), float(fit.slope + half_width)]
    model_test(
        test_id,
        f"mean loss against log parameter count, {percent} % removed",
        float(fit.slope),
        list(interval),
        f"Spearman rho = {rho:+.2f}",
        p_permutation,
        "Spearman correlation with a permutation P; least-squares slope per tenfold",
    )
    return dict(
        spearman=float(rho),
        p_permutation=float(p_permutation),
        slope_per_tenfold=float(fit.slope),
        ci=list(interval),
        ci90=[float(fit.slope - half_width_90), float(fit.slope + half_width_90)],
        p_equivalence=float(p_equivalence),
    )


def models_as_unit_statistics(sweeps):
    """Full split, each model's mean loss over the tasks and the removal orders."""
    rng = np.random.default_rng(SEED)
    numbers = {}
    for fraction in (0.5, 0.9):
        percent = int(fraction * 100)
        losses = np.array([mean_sweep_loss(sweeps, m, fraction) for m in MODELS])
        numbers[f"family_{fraction}"] = family_differences(
            f"family-models-{fraction}", percent, losses, rng
        )
        numbers[f"size_{fraction}"] = size_trend(f"size-models-{fraction}", percent, losses, rng)
    return numbers
