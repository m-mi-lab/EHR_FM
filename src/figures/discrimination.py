"""Figures 7a and 7b: the AUROC the models lose, by the amount removed and model by model."""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from src.figures.layout import legend_below, single_panel, task_axis
from src.figures.marks import (
    estimate_triple,
    estimate_with_interval,
    family_handles,
    marker_handle,
    mean_handle,
    model_dots,
    note_above_task,
    p_label,
    p_on_tasks,
    record_values,
    tests_by_id,
)
from src.figures.style import (
    GREY_DARK,
    GREY_LIGHT,
    TASK_LABEL,
    TASK_STYLE,
    dot_offsets,
    model_colors,
)


def fig7a_loss_by_amount(stats):
    """AUROC lost by share removed: lines, full split with cut windows; open markers, refilled."""
    tests = tests_by_id(stats)
    tasks, full_split = stats["tasks"], stats["full_split"]
    figure, axes = single_panel(72, left=0.11, right=0.98, top=0.80, bottom=0.27)
    percent_removed = [0, 10, 25, 50, 75, 90]
    fractions = ("0.1", "0.25", "0.5", "0.75", "0.9")
    for task in tasks:
        style = TASK_STYLE[task]
        loss = full_split["loss_random"][task]
        mean = [0.0] + [loss[fraction]["mean"] for fraction in fractions]
        smallest = [0.0] + [loss[fraction]["min"] for fraction in fractions]
        largest = [0.0] + [loss[fraction]["max"] for fraction in fractions]
        axes.fill_between(
            percent_removed, smallest, largest, color=style["color"], alpha=0.15, lw=0, zorder=1
        )
        record_values(axes, *smallest, *largest)
        axes.plot(percent_removed, mean, lw=1.3, zorder=3, **style)
        record_values(axes, *mean)
        for x, fraction in ((50, "0.5"), (90, "0.9")):
            estimate_with_interval(
                axes,
                x + 2.2,
                estimate_triple(stats["refilled"][task][fraction]["loss_refilled"]),
                color=style["color"],
                marker=style["marker"],
                filled=False,
                size=3.4,
            )
    axes.set_xticks(percent_removed)
    axes.set_xlim(-3, 96)
    axes.spines["bottom"].set_bounds(0, 90)
    axes.set_xlabel("Clinical content removed (%)")
    axes.set_ylim(0, 0.17)
    axes.yaxis.set_major_locator(MultipleLocator(0.04))
    axes.set_ylabel("AUROC lost")
    p_steeper_beyond_half = [tests[f"curve-{task}"]["p"] for task in tasks]
    axes.text(
        0.02,
        0.96,
        "The loss rises with every step\n"
        f"in {full_split['monotone_random']} of {full_split['random_pairs']} model-task curves.\n\n"
        "Per 10 % removed, it is larger\n"
        "beyond half than before:\n" + p_on_tasks(p_steeper_beyond_half),
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=6,
    )
    axes.set_title(
        "Every model loses discrimination as clinical content goes missing:\n"
        "slowly up to half, steeply beyond",
        fontsize=7,
        pad=8,
        loc="left",
    )
    handles = [Line2D([], [], lw=1.3, label=TASK_LABEL[task], **TASK_STYLE[task]) for task in tasks]
    handles += [
        Patch(fc=GREY_LIGHT, ec="none", label="Range of the 14 models"),
        marker_handle("Window refilled, mean, 95 % CI", GREY_DARK, size=3.4, filled=False),
    ]
    legend_below(figure, handles, ncol=3, columnspacing=1.4, handletextpad=0.5, handlelength=1.8)
    return figure


def fig7b_loss_per_model(stats):
    """AUROC each model loses at 90 % removed (refilled), with the mean and the largest loss."""
    tests = tests_by_id(stats)
    tasks, models = stats["tasks"], stats["models"]
    colors, offsets = model_colors(models), dot_offsets(models)
    figure, axes = single_panel(74, left=0.11, right=0.98, top=0.80, bottom=0.22)
    for position, task in enumerate(tasks):
        refilled = stats["refilled"][task]["0.9"]
        loss = {model: refilled["per_model"][model]["est"] for model in models}
        mean = estimate_triple(refilled["loss_refilled"])
        model_dots(axes, position, loss, mean, models)
        axes.text(position + 0.47, mean[0], f"{mean[0]:.3f}", ha="left", va="center", fontsize=6)
        worst = max(loss, key=loss.get)
        axes.text(
            position + offsets[worst] + 0.05,
            loss[worst] + 0.004,
            f"{models[worst]['label']}, {loss[worst]:.3f}",
            ha="left",
            va="bottom",
            fontsize=6,
            color=colors[worst],
        )
        p_mean_loss = p_label(tests[f"refilled-loss-{task}-0.9"]["p_holm"])
        note_above_task(axes, position + 0.1, "mean loss, " + p_mean_loss)
    p_models_differ = [stats["refilled"][task]["0.9"]["heterogeneity"]["p"] for task in tasks]
    p_stay_loses_more = max(
        tests[f"refilled-loss-los-minus-{other}-0.9"]["p_holm"]
        for other in tasks
        if other != "los_gt_7d"
    )
    axes.text(
        0.99,
        0.03,
        f"Length of stay loses more than each other task: {p_label(p_stay_loses_more)}\n"
        "The models differ from each other: " + p_on_tasks(p_models_differ),
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
        linespacing=1.5,
    )
    task_axis(axes, tasks, [position + 0.1 for position in range(3)], (-0.5, 2.9))
    axes.set_ylim(0, 0.19)
    axes.yaxis.set_major_locator(MultipleLocator(0.04))
    axes.set_ylabel("AUROC lost at 90 % removed")
    axes.set_title(
        "At 90 % removed the models lose different amounts;\nlength of stay is hit hardest",
        fontsize=7,
        pad=14,
        loc="left",
    )
    legend_below(
        figure,
        family_handles() + [mean_handle("Mean of the 14 models, 95 % CI")],
        ncol=6,
        columnspacing=1.2,
        handletextpad=0.4,
        handlelength=1.4,
    )
    return figure
