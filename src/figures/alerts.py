"""Figures 6 and 10: the alert and the risk estimates on records with content removed. "eo" is the
expected over the observed number of events."""

from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from src.figures.layout import (
    complete_and_removed_legend,
    legend_below,
    logarithmic_axis,
    single_panel,
    task_axis,
)
from src.figures.marks import (
    bar_with_interval,
    comparison_bracket,
    family_handles,
    in_percent,
    mean_handle,
    model_dots,
    note_above_task,
    p_label,
    p_on_tasks,
    record_values,
    tests_by_id,
    value_above,
)
from src.figures.style import BLACK, GREY_DARK, GREY_LIGHT, GREY_MEDIUM, GREY_PALE

RECORDS_INCOMPLETE = (
    ("1.0", GREY_DARK, "Every patient's record incomplete"),
    ("0.5", GREY_MEDIUM, "Half the patients' records"),
    ("0.25", GREY_LIGHT, "A quarter of them"),
)
AMOUNT_REMOVED = (
    (GREY_PALE, "Complete record"),
    (GREY_MEDIUM, "Half of the content removed"),
    (GREY_DARK, "90 % removed"),
)


def alert_by_amount(stats, task, measure):
    """The models' mean on the complete record, at half and at 90 % removed (window refilled)."""
    return stats["figure_source_data"]["alerts"][task][measure]


def fig6a_alerts_catch_fewer(stats):
    """Share of events the alert catches on the complete record and at 90 % removed (refilled)."""
    tests = tests_by_id(stats)
    figure, axes = single_panel(66, left=0.11, right=0.98, top=0.80, bottom=0.16)
    for position, task in enumerate(stats["tasks"]):
        caught = alert_by_amount(stats, task, "sensitivity")
        complete, removed = in_percent(caught[0]), in_percent(caught[2])
        for x, estimate, color in (
            (position - 0.19, complete, GREY_LIGHT),
            (position + 0.19, removed, GREY_DARK),
        ):
            bar_with_interval(axes, x, estimate, color, width=0.36)
            value_above(axes, x, estimate[2] + 1.5, f"{estimate[0]:.0f} %")
        comparison_bracket(
            axes,
            position - 0.19,
            position + 0.19,
            max(complete[2], removed[2]) + 9,
            p_label(tests[f"refilled-sensitivity-{task}-0.9"]["p_holm"]),
        )
    task_axis(axes, stats["tasks"], range(3), (-0.6, 2.6))
    axes.set_ylim(0, 105)
    axes.yaxis.set_major_locator(MultipleLocator(20))
    axes.set_ylabel("Patients with the outcome\nthat the alert flags (%)")
    axes.set_title(
        "An alert set on complete records to flag "
        f"{100 * stats['alerts']['budget']:.0f} % of admissions\n"
        "catches fewer events when 90 % of the record is missing",
        fontsize=7,
        pad=8,
        loc="left",
    )
    complete_and_removed_legend(axes)
    return figure


def fig6b_reset_threshold(stats):
    """Share of the lost catches that re-setting the threshold wins back, at 90 % removed."""
    tests = tests_by_id(stats)
    figure, axes = single_panel(72, left=0.11, right=0.98, top=0.80, bottom=0.24)
    axes.axhline(0, color=GREY_MEDIUM, lw=0.6, zorder=1)
    for position, task in enumerate(stats["tasks"]):
        won_back = stats["figure_source_data"]["reset_shares"][task]
        xs = [position + (index - 1) * 0.26 for index in range(3)]
        for x, (share, color, _) in zip(xs, RECORDS_INCOMPLETE):
            value, low, high = in_percent(won_back[share])
            bar_with_interval(axes, x, [value, low, high], color, width=0.24)
            axes.text(
                x,
                high + 1.5 if value >= 0 else low - 1.5,
                f"{value:.0f} %",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=6,
            )
        comparison_bracket(
            axes,
            xs[0],
            xs[1],
            max(0.0, 100 * max(won_back["1.0"][2], won_back["0.5"][2])) + 9,
            p_label(tests[f"refilled-reset-contrast-{task}-0.9-thinned0.5"]["p"]),
        )
    task_axis(axes, stats["tasks"], range(3), (-0.6, 2.6))
    axes.set_ylim(-25, 95)
    axes.yaxis.set_major_locator(MultipleLocator(20))
    axes.set_ylabel("Lost catches won back by\nre-setting the threshold (%)")
    axes.set_title(
        "Re-setting the alert threshold on the site's own scores\n"
        "helps only when every record is equally incomplete",
        fontsize=7,
        pad=8,
        loc="left",
    )
    handles = [Patch(fc=color, label=label) for _, color, label in RECORDS_INCOMPLETE]
    legend_below(figure, handles, ncol=3, handlelength=1.2, columnspacing=1.4)
    return figure


def fig6c_risk_drift(stats):
    """Predicted over observed events of each model at 90 % removed (refilled), on a log axis."""
    tests = tests_by_id(stats)
    tasks, models = stats["tasks"], stats["models"]
    figure, axes = single_panel(70, left=0.11, right=0.98, top=0.86, bottom=0.25)
    axes.axhspan(*stats["alerts"]["eo_margin_ratio"], color=GREY_PALE, lw=0, zorder=0)
    axes.axhline(1, color=GREY_MEDIUM, lw=0.6, zorder=1)
    for position, task in enumerate(tasks):
        drift = stats["alerts"][task]["refilled_0.9"]
        per_model = {model: drift["per_model"][model]["eo_ratio"][0] for model in models}
        model_dots(axes, position, per_model, drift["eo_ratio"], models)
        p_average = p_label(tests[f"refilled-eo-{task}-0.9"]["p_holm"])
        note_above_task(axes, position + 0.1, "average " + p_average)
    p_models_differ = [tests[f"refilled-eo-heterogeneity-{task}-0.9"]["p"] for task in tasks]
    axes.text(
        0.99,
        0.03,
        "The models differ from each other: " + p_on_tasks(p_models_differ),
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )
    axes.text(
        0.99,
        0.97,
        "predicts too many",
        transform=axes.transAxes,
        ha="right",
        va="top",
        fontsize=6,
        color=GREY_MEDIUM,
    )
    logarithmic_axis(axes, [0.5, 0.7, 1.0, 1.4, 2.0, 3.0])
    axes.set_ylim(0.45, 3.4)
    axes.set_ylabel("Predicted / observed events\n(1 = right on average)")
    task_axis(axes, tasks, [position + 0.1 for position in range(3)], (-0.5, 2.75))
    axes.set_title(
        "With 90 % of the record missing, each model's risk estimates drift; "
        "most predict too few events",
        fontsize=7,
        pad=14,
        loc="left",
    )
    handles = family_handles() + [
        mean_handle("Average of the 14 models, 95 % CI"),
        Patch(fc=GREY_PALE, ec="none", label="Declared tolerance (±10 %)"),
    ]
    legend_below(figure, handles, ncol=4, columnspacing=1.4, handletextpad=0.4, handlelength=1.4)
    return figure


def bars_by_amount(axes, stats, measure, label_gap):
    """Three bars per task (complete, half and 90 % removed): the mean of the models, labelled."""
    for position, task in enumerate(stats["tasks"]):
        by_amount = alert_by_amount(stats, task, measure)
        for index, (color, _) in enumerate(AMOUNT_REMOVED):
            estimate = in_percent(by_amount[index])
            x = position + (index - 1) * 0.27
            bar_with_interval(axes, x, estimate, color, width=0.25, line_zorder=4)
            value_above(axes, x, estimate[2] + label_gap, f"{estimate[0]:.0f} %")
    task_axis(axes, stats["tasks"], range(3), (-0.6, 2.6))


def amount_legend(figure):
    handles = [Patch(fc=color, ec="none", label=label) for color, label in AMOUNT_REMOVED]
    legend_below(figure, handles, ncol=3, columnspacing=1.6, handlelength=1.2)


def fig10a_alert_at_half(stats):
    """Share of events the alert catches on the complete record, at half and at 90 % removed."""
    tests = tests_by_id(stats)
    figure, axes = single_panel(70, left=0.11, right=0.98, top=0.80, bottom=0.22)
    bars_by_amount(axes, stats, "sensitivity", label_gap=1.2)
    for position, task in enumerate(stats["tasks"]):
        caught = alert_by_amount(stats, task, "sensitivity")
        comparison_bracket(
            axes,
            position - 0.27,
            position,
            100 * max(caught[0][2], caught[1][2]) + 8,
            p_label(tests[f"refilled-sensitivity-{task}-0.5"]["p_holm"]),
        )
    axes.set_ylim(0, 105)
    axes.yaxis.set_major_locator(MultipleLocator(20))
    axes.set_ylabel("Patients with the outcome\nthat the alert flags (%)")
    axes.set_title(
        "The alert already catches fewer events on every task\n"
        "when half of the record is missing",
        fontsize=7,
        pad=8,
        loc="left",
    )
    amount_legend(figure)
    return figure


def fig10b_alert_volume(stats):
    """Share of admissions the alert flags on the complete record, at half and at 90 % removed."""
    budget = 100 * stats["alerts"]["budget"]
    figure, axes = single_panel(70, left=0.11, right=0.98, top=0.80, bottom=0.22)
    bars_by_amount(axes, stats, "rate", label_gap=0.25)
    axes.axhline(budget, color=BLACK, lw=0.7, ls=(0, (1, 2)), zorder=5)
    record_values(axes, budget)
    axes.text(
        2.58,
        budget + 3.2,
        f"dotted: the {budget:.0f} % the alert was set to flag",
        ha="right",
        va="bottom",
        fontsize=6,
    )
    axes.set_ylim(0, 19)
    axes.yaxis.set_major_locator(MultipleLocator(5))
    axes.set_ylabel("Admissions the alert flags (%)")
    axes.set_title(
        "The alert fires less often on length of stay and readmission\n"
        "as content goes missing, but not on mortality",
        fontsize=7,
        pad=8,
        loc="left",
    )
    amount_legend(figure)
    return figure
