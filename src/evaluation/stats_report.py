"""Every number of the report, in one pass: reads the full-split sweeps and the stored predictions,
runs the blocks of the analysis, corrects the tests within their families, and writes
results/stats_report.json (numbers, tests, source data of the figures).
Run from the repository root: python -m src.evaluation.stats_report"""

import json
import warnings

from src import paths
from src.evaluation.alerts import alerts_statistics
from src.evaluation.between_models import (
    between_models,
    models_as_unit_statistics,
    share_kept_without_content,
)
from src.evaluation.cohort_and_settings import (
    full_split_units,
    inference_settings,
    model_table,
    readmission_label_sensitivity,
)
from src.evaluation.count_model import (
    count_model_on_full_split,
    lead_over_count_model,
    lead_over_refit_count_model,
)
from src.evaluation.demographic_prefix import demographic_prefix_statistics
from src.evaluation.held_out_records import (
    load_held_out_records,
    sample_histories,
    task_histories,
)
from src.evaluation.loss_by_amount import (
    full_split_statistics,
    loss_at_90,
    widened_standard_errors,
)
from src.evaluation.order_and_kind import (
    laboratory_share_by_outcome,
    order_and_kind_in_full_split,
    orders_in_paired_sample,
)
from src.evaluation.refilled_window import refilled_window_statistics, window_density
from src.evaluation.samples import load_paired_sample, paired_aurocs, sample_size
from src.evaluation.statistical_tests import TESTS, assign_roles, correct_within_families
from src.evaluation.sweep_results import TASK_LABEL, TASKS, load_full_split
from src.evaluation.window_length import window_length_statistics


def paired_sample_statistics(task, sample, aurocs, sweeps, records, history):
    """The paired sample of one task with the window cut before removal: loss, lead over the count
    model, differences between the models, and order and kind of removal."""
    start, end = sample_histories(history, sample)
    numbers = sample_size(sample.labels, sample.patients)
    numbers["loss_0.9"] = loss_at_90(task, aurocs)
    numbers.update(lead_over_count_model(task, aurocs))
    numbers.update(lead_over_refit_count_model(task, sample, aurocs, records, start, end))
    for fraction in (0.5, 0.9):
        numbers.update(between_models(task, aurocs, fraction))
    numbers["share_kept_without_content"] = share_kept_without_content(aurocs)
    numbers.update(orders_in_paired_sample(task, aurocs, sweeps))
    numbers["laboratory_share_by_outcome"] = laboratory_share_by_outcome(
        sample.labels, records, start, end
    )
    return numbers


def main():
    warnings.filterwarnings("ignore")
    sweeps = load_full_split()
    samples = {task: load_paired_sample(task) for task in TASKS}
    aurocs = {task: paired_aurocs(samples[task]) for task in TASKS}
    records = load_held_out_records()
    histories = {task: task_histories(records, task) for task in TASKS}
    numbers, figures = {}, {}

    numbers["units"] = full_split_units()
    numbers["count_model_full_split"], clustering = count_model_on_full_split()
    inflation = {task: max(1.0, clustering[task]) for task in TASKS}
    loss_se = widened_standard_errors(sweeps, inflation)
    numbers["full_split"] = full_split_statistics(sweeps, loss_se)
    numbers["paired"] = {
        task: paired_sample_statistics(
            task, samples[task], aurocs[task], sweeps, records, histories[task]
        )
        for task in TASKS
    }
    numbers["readmission_label"] = readmission_label_sensitivity(samples)
    numbers["window_density"] = window_density(records, histories)
    numbers["refilled"] = refilled_window_statistics(aurocs)
    numbers["window_length"] = window_length_statistics()
    numbers["prefix_test"], figures["prefix_test"] = demographic_prefix_statistics()
    numbers.update(order_and_kind_in_full_split(sweeps, loss_se))
    numbers["models_as_unit"] = models_as_unit_statistics(sweeps)
    numbers["alerts"], figures["alerts"], figures["reset_shares"] = alerts_statistics(samples)

    correct_within_families()
    assign_roles()
    numbers["settings"] = inference_settings(inflation)
    numbers["models"] = model_table()
    numbers["tasks"] = TASK_LABEL
    numbers["tests"] = TESTS
    numbers["figure_source_data"] = figures

    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    with open(paths.RESULTS / "stats_report.json", "w") as file:
        json.dump(numbers, file, indent=1)
    roles = [test["role"] for test in TESTS]
    print(len(TESTS), "tests:", {role: roles.count(role) for role in sorted(set(roles))})


if __name__ == "__main__":
    main()
