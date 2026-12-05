"""The look the figures share: 7 pt sans-serif, editable text, greys, a colour per model family."""

import matplotlib

RC_PARAMETERS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "lines.solid_capstyle": "butt",
}
BLACK = "#272727"
GREY_DARK = "#4D4D4D"
GREY_MEDIUM = "#767676"
GREY_LIGHT = "#CFCECE"
GREY_PALE = "#EBEBEB"
FAMILY_COLOR = {
    "BiLSTM": "#767676",
    "BERT": "#3775BA",
    "GPT-2": "#42949E",
    "Mistral": "#B64342",
    "Mamba": "#9A4D8E",
}
TASK_LABEL = {
    "mortality": "Mortality",
    "los_gt_7d": "Length of stay > 7 d",
    "readmit_30d": "Readmission",
}
TASK_STYLE = {
    "mortality": dict(color="#C28A26", marker="o", ms=3.2, mec="white", mew=0.4),
    "los_gt_7d": dict(color="#4E8040", marker="s", ms=3.2, mec="white", mew=0.4),
    "readmit_30d": dict(color="#5C3D1E", marker="^", ms=3.7, mec="white", mew=0.4),
}


def use_report_style():
    """The backend that only writes files, and the rc parameters of the report."""
    matplotlib.use("Agg")
    matplotlib.rcParams.update(RC_PARAMETERS)


def model_colors(models):
    return {model: FAMILY_COLOR[entry["family"]] for model, entry in models.items()}


def dot_offsets(models):
    """Sideways shift of each model's dot: the families side by side, a family's models by size."""
    families = list(FAMILY_COLOR)
    offsets = {}
    for model, entry in models.items():
        family = [other for other in models if models[other]["family"] == entry["family"]]
        rank = sorted(family, key=lambda other: models[other]["parameters_million"]).index(model)
        offsets[model] = (families.index(entry["family"]) - 2) * 0.115 + (rank - 1) * 0.032
    return offsets
