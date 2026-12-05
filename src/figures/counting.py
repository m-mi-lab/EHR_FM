"""Figure 9: the lead of the sequence models over a count model refit on thinned records."""

from matplotlib.ticker import MultipleLocator

from src.figures.layout import complete_and_removed_legend, single_panel, task_axis
from src.figures.marks import (
    bar_with_interval,
    comparison_bracket,
    estimate_triple,
    p_label,
    value_above,
)
from src.figures.style import GREY_DARK, GREY_LIGHT


def fig9_lead_over_count_model(stats):
    """Mean AUROC lead over the refit count model: complete record and 90 % removed, window cut."""
    figure, axes = single_panel(66, left=0.11, right=0.98, top=0.80, bottom=0.16)
    for position, task in enumerate(stats["tasks"]):
        paired = stats["paired"][task]
        complete = estimate_triple(paired["lead_over_refit_count_model"]["0.0"])
        removed = estimate_triple(paired["lead_over_refit_count_model"]["0.9"])
        for x, lead, color in (
            (position - 0.19, complete, GREY_LIGHT),
            (position + 0.19, removed, GREY_DARK),
        ):
            bar_with_interval(axes, x, lead, color, width=0.36)
            value_above(axes, x, lead[2] + 0.002, f"{lead[0]:.3f}")
        comparison_bracket(
            axes,
            position - 0.19,
            position + 0.19,
            max(complete[2], removed[2]) + 0.011,
            p_label(paired["lead_change_0_to_90_refit"]["p"]),
            height=0.002,
            gap=0.001,
        )
    task_axis(axes, stats["tasks"], range(3), (-0.6, 2.6))
    axes.set_ylim(0, 0.14)
    axes.yaxis.set_major_locator(MultipleLocator(0.02))
    axes.set_ylabel("Lead of the sequence models\nover the count model (AUROC)")
    axes.set_title(
        "The models stay ahead of a count model when content is missing,\n"
        "but their lead does not grow",
        fontsize=7,
        pad=8,
        loc="left",
    )
    complete_and_removed_legend(axes)
    return figure
