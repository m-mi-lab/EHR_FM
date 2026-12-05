"""Draw the figures of the report into results/figures, each under the name of its function.

Run: python -m src.figures               all nine
     python -m src.figures fig6a fig9    only these, named in full or by their number
"""

import json
import sys

import matplotlib.pyplot as plt

from src import paths
from src.figures.alerts import (
    fig6a_alerts_catch_fewer,
    fig6b_reset_threshold,
    fig6c_risk_drift,
    fig10a_alert_at_half,
    fig10b_alert_volume,
)
from src.figures.counting import fig9_lead_over_count_model
from src.figures.demographics import fig8a_prefix_swap_cost
from src.figures.discrimination import fig7a_loss_by_amount, fig7b_loss_per_model
from src.figures.style import use_report_style

FIGURES = (
    fig6a_alerts_catch_fewer,
    fig6b_reset_threshold,
    fig6c_risk_drift,
    fig7a_loss_by_amount,
    fig7b_loss_per_model,
    fig8a_prefix_swap_cost,
    fig9_lead_over_count_model,
    fig10a_alert_at_half,
    fig10b_alert_volume,
)


def load_stats():
    with open(paths.RESULTS / "stats_report.json") as file:
        return json.load(file)


def check_values_inside(figure, name):
    for axes in figure.axes:
        low, high = sorted(axes.get_ylim())
        recorded = getattr(axes, "recorded_values", [])
        outside = [value for value in recorded if not low <= value <= high]
        if outside:
            raise ValueError(f"{name}: {outside} lie outside the y axis ({low:g} to {high:g})")


def save_figure(figure, name):
    """Write the figure under this name."""
    check_values_inside(figure, name)
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(paths.FIGURES / f"{name}.pdf")
    figure.savefig(paths.FIGURES / f"{name}.svg")
    figure.savefig(paths.FIGURES / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    figure.savefig(paths.FIGURES / f"{name}.png", dpi=300)
    plt.close(figure)
    print("wrote", name)


def chosen_figures(names):
    """The figures named on the command line, in full or by number ("fig6a"); all if none is."""
    if not names:
        return FIGURES
    chosen = []
    for name in names:
        matches = [draw for draw in FIGURES if name in (draw.__name__, draw.__name__.split("_")[0])]
        if not matches:
            known = ", ".join(draw.__name__ for draw in FIGURES)
            sys.exit(f"no figure is named {name}; the figures are: {known}")
        chosen += matches
    return chosen


def main():
    figures = chosen_figures(sys.argv[1:])
    use_report_style()
    stats = load_stats()
    for draw in figures:
        save_figure(draw(stats), draw.__name__)


if __name__ == "__main__":
    main()
