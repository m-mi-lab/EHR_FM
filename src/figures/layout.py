"""The frame the figures share: one 120 mm panel, a tick per task, a logarithmic axis, legends."""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from src.figures.style import GREY_DARK, GREY_LIGHT, TASK_LABEL


def single_panel(height_mm, **margins):
    """A figure 120 mm wide with one panel; the margins are fractions of the figure."""
    figure, axes = plt.subplots(figsize=(120 / 25.4, height_mm / 25.4))
    figure.subplots_adjust(**margins)
    return figure, axes


def task_axis(axes, tasks, positions, limits):
    axes.set_xticks(positions)
    axes.set_xticklabels([TASK_LABEL[task] for task in tasks])
    axes.set_xlim(*limits)


def logarithmic_axis(axes, ticks):
    """A logarithmic y axis with plain numbers at the given ticks and no minor ticks."""
    axes.set_yscale("log")
    axes.yaxis.set_major_locator(FixedLocator(ticks))
    axes.yaxis.set_minor_locator(NullLocator())
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def legend_below(figure, handles, **spacing):
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005), **spacing)


def complete_and_removed_legend(axes):
    axes.legend(
        handles=[
            Patch(fc=GREY_LIGHT, label="Complete record"),
            Patch(fc=GREY_DARK, label="90 % of the content removed"),
        ],
        loc="upper right",
        ncol=2,
        handlelength=1.2,
        columnspacing=1.2,
    )
