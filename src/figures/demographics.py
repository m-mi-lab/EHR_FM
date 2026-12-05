"""Figure 8a: what another patient's demographics cost the sequence models and the count model."""

from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from src.figures.layout import single_panel, task_axis
from src.figures.marks import (
    bar_with_interval,
    comparison_bracket,
    dot_column,
    marker_handle,
    p_label,
    tests_by_id,
)
from src.figures.style import GREY_DARK, GREY_LIGHT


def fig8a_prefix_swap_cost(stats):
    """AUROC lost with the demographics swapped: the models' mean, each model, the count model."""
    tests = tests_by_id(stats)
    figure, axes = single_panel(70, left=0.12, right=0.98, top=0.80, bottom=0.12)
    task_spacing, bar_width, bar_offset = 1.3, 0.38, 0.21
    for position, task in enumerate(stats["tasks"]):
        cost = stats["figure_source_data"]["prefix_test"][task]
        models_mean, count_model = cost["mean_swap"], cost["count"]
        per_model = [cost["models"][model]["swap"][0] for model in stats["models"]]
        x_models = task_spacing * position - bar_offset
        x_count = task_spacing * position + bar_offset
        for x, estimate, color in (
            (x_models, models_mean, GREY_LIGHT),
            (x_count, count_model, GREY_DARK),
        ):
            bar_with_interval(axes, x, estimate, color, bar_width, line_width=1.0, line_zorder=5)
        dot_column(axes, x_models, per_model, radius=0.002, step=0.034, color=GREY_DARK, size=2.2)
        axes.text(
            x_models - bar_width / 2 - 0.04,
            models_mean[0],
            f"{models_mean[0]:.3f}",
            ha="right",
            va="center",
            fontsize=6.5,
        )
        axes.text(
            x_count + bar_width / 2 + 0.04,
            count_model[0],
            f"{count_model[0]:.3f}",
            ha="left",
            va="center",
            fontsize=6.5,
        )
        comparison_bracket(
            axes,
            x_models,
            x_count,
            max(count_model[2], models_mean[2], max(per_model)) + 0.006,
            p_label(tests[f"prefix-{task}-count"]["p_holm"]),
            height=0.002,
            gap=0.001,
        )
    task_axis(
        axes,
        stats["tasks"],
        [task_spacing * position for position in range(3)],
        (-0.8, 2 * task_spacing + 0.8),
    )
    axes.set_ylim(0, 0.112)
    axes.yaxis.set_major_locator(MultipleLocator(0.02))
    axes.set_ylabel("AUROC lost when the demographics\nare swapped with another patient's")
    axes.set_title(
        "Another patient's demographics cost the models less than they cost\n"
        "a count model, on mortality and length of stay",
        fontsize=7,
        pad=8,
        loc="left",
    )
    axes.legend(
        handles=[
            Patch(fc=GREY_LIGHT, ec="none", label="Sequence models, mean of the 14"),
            marker_handle("One model", GREY_DARK, size=2.2),
            Patch(fc=GREY_DARK, ec="none", label="Count model"),
        ],
        loc="upper right",
        handlelength=1.2,
    )
    return figure
