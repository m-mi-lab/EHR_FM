"""The window sample: the loss at 90 % removed of the long-window models at their own window and
cut to 512 tokens, against the four models whose own window is 512 tokens."""

from src import config
from src.evaluation.bootstrap import Estimate, auroc
from src.evaluation.samples import LONG_WINDOW, NATIVE_512, load_window_sample, sample_size
from src.evaluation.statistical_tests import FIXED_CHECKPOINTS, patient_test
from src.evaluation.sweep_results import MODEL_LABEL, TASK_LABEL, TASKS

LONGEST = ("mistrals", "mistral", "mambas", "mamba")
DRAWS = config.study()["removal"]["draws"]


def loss_at_90(sample, stored):
    """AUROC on the complete record minus the mean AUROC over the three removal draws at 90 %."""
    complete = auroc(sample.labels, stored["p_0.0_0"], sample.counts)
    return complete - Estimate.mean(
        [auroc(sample.labels, stored[f"p_0.9_{draw}"], sample.counts) for draw in range(DRAWS)]
    )


def each_model(task, own, cut, native):
    """Every long-window model: cut to 512 tokens against its own window and the native models."""
    sample_name = f"window sample, {TASK_LABEL[task]}"
    family = f"window per model, {TASK_LABEL[task]}"
    return {
        m: dict(
            own=own[m].summary(),
            cut=cut[m].summary(),
            cut_minus_own=patient_test(
                f"window-{task}-{m}-cut",
                f"{MODEL_LABEL[m]}: loss at 90 % removed, cut to 512 tokens minus own window ({window})",
                sample_name,
                1,
                cut[m] - own[m],
                unit="patients; one checkpoint",
                family=family,
            ),
            cut_minus_native=patient_test(
                f"window-{task}-{m}-native",
                f"{MODEL_LABEL[m]} cut to 512 tokens minus the four native 512-token models, loss at 90 % removed",
                sample_name,
                5,
                cut[m] - native,
                unit=FIXED_CHECKPOINTS,
                family=family,
            ),
        )
        for m, window in LONG_WINDOW.items()
    }


def pooled(task, own, cut, native):
    """The four 2,048-token models together; share of the Mistrals' advantage the cut removes."""
    sample_name = f"window sample, {TASK_LABEL[task]}"
    mistrals_cut = Estimate.mean([cut[m] for m in LONGEST[:2]])
    mambas_cut = Estimate.mean([cut[m] for m in LONGEST[2:]])
    mistrals_own = Estimate.mean([own[m] for m in LONGEST[:2]])
    return dict(
        own_minus_native=(Estimate.mean([own[m] for m in LONGEST]) - native).summary(),
        cut_minus_own=patient_test(
            f"window-{task}-cut-own",
            "the four 2,048-token models: loss at 90 % removed when cut to 512 tokens minus at their own window",
            sample_name,
            4,
            Estimate.mean([cut[m] - own[m] for m in LONGEST]),
            unit=FIXED_CHECKPOINTS,
        ),
        mistral_cut_minus_native=patient_test(
            f"window-{task}-mistral",
            "the two Mistrals cut to 512 tokens minus the four native 512-token models, loss at 90 % removed",
            sample_name,
            6,
            mistrals_cut - native,
            unit=FIXED_CHECKPOINTS,
        ),
        mamba_cut_minus_native=patient_test(
            f"window-{task}-mamba",
            "the two Mambas cut to 512 tokens minus the four native 512-token models, loss at 90 % removed",
            sample_name,
            6,
            mambas_cut - native,
            unit=FIXED_CHECKPOINTS,
        ),
        mistral_share_of_advantage_removed=(
            (mistrals_cut - mistrals_own) / (native - mistrals_own)
        ).summary(),
    )


def window_length_statistics():
    numbers = {}
    for task in TASKS:
        sample = load_window_sample(task)
        native = Estimate.mean([loss_at_90(sample, sample.scores[(m, 512)]) for m in NATIVE_512])
        own = {
            m: loss_at_90(sample, sample.scores[(m, window)]) for m, window in LONG_WINDOW.items()
        }
        cut = {m: loss_at_90(sample, sample.scores[(m, 512)]) for m in LONG_WINDOW}
        numbers[task] = dict(
            **sample_size(sample.labels, sample.patients),
            native_512_loss_90=native.summary(),
            models=each_model(task, own, cut, native),
            pooled=pooled(task, own, cut, native),
        )
    return numbers
