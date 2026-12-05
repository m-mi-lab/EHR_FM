"""The marks the figures share: estimates with intervals, bars, dots per model, brackets, labels."""

from matplotlib.lines import Line2D

from src.figures.style import BLACK, FAMILY_COLOR, dot_offsets, model_colors


def tests_by_id(stats):
    return {test["id"]: test for test in stats["tests"]}


def p_text(p):
    """A P value as printed after "P": "< 0.001", three decimals below 0.1, two from there on."""
    if not 0 <= p <= 1:
        raise ValueError(f"{p} is not a P value")
    if p < 0.001:
        return "< 0.001"
    return f"= {p:.3f}" if p < 0.0995 else f"= {p:.2f}"


def record_values(axes, *values):
    """Note what a panel shows on its y axis, so that save_figure can refuse a value outside it."""
    axes.recorded_values = getattr(axes, "recorded_values", []) + [float(value) for value in values]


def estimate_triple(entry):
    """An estimate stored as {"est", "ci"}, as the [value, low, high] that the marks take."""
    return [entry["est"], *entry["ci"]]


def in_percent(estimate):
    return [100 * value for value in estimate]


def marker_style(color, filled):
    """A filled marker has a thin white edge; an open one is white inside a coloured edge."""
    if filled:
        return dict(mfc=color, mec="white", mew=0.4)
    return dict(mfc="white", mec=color, mew=0.8)


def estimate_with_interval(axes, x, estimate, color=BLACK, marker="o", filled=True, size=3.8):
    value, low, high = estimate
    record_values(axes, value, low, high)
    axes.plot([x, x], [low, high], color=color, lw=1.0, zorder=4)
    axes.plot(x, value, marker, ms=size, zorder=5, **marker_style(color, filled))


def bar_with_interval(axes, x, estimate, color, width, line_width=0.9, line_zorder=3):
    value, low, high = estimate
    record_values(axes, value, low, high)
    axes.bar(x, value, width=width, color=color, zorder=2)
    axes.plot([x, x], [low, high], color=BLACK, lw=line_width, zorder=line_zorder)


def model_dots(axes, x, values, mean, models):
    """A dot per model in its family's colour and, right of them in black, the mean with its CI."""
    record_values(axes, *values.values())
    colors, offsets = model_colors(models), dot_offsets(models)
    for model, value in values.items():
        dot = dict(ms=2.9, mfc=colors[model], mec="white", mew=0.3, zorder=3, clip_on=False)
        axes.plot(x + offsets[model], value, "o", **dot)
    estimate_with_interval(axes, x + 0.40, mean)


def dot_column(axes, x, values, radius, step, color, size):
    """A dot per value in a compact column at x: a dot moves sideways only to clear those placed."""
    record_values(axes, *values)
    dot = dict(ms=size, mfc=color, mec="white", mew=0.3, zorder=3, clip_on=False)
    placed = []
    for value in sorted(values):
        column = 0
        while any(abs(value - other) < radius and taken == column for other, taken in placed):
            column += 1
        placed.append((value, column))
        shift = ((column + 1) // 2) * step * (1 if column % 2 else -1)
        axes.plot(x + shift, value, "o", **dot)


def comparison_bracket(axes, left, right, base, text, height=2.0, gap=0.8):
    """A bracket joining two bars, the P of their comparison above it; sizes in y-axis units."""
    top = base + height
    record_values(axes, base, top)
    axes.plot([left, left, right, right], [base, top, top, base], color=BLACK, lw=0.6, zorder=4)
    axes.text((left + right) / 2, top + gap, text, ha="center", va="bottom", fontsize=6)


def value_above(axes, x, y, text):
    axes.text(x, y, text, ha="center", va="bottom", fontsize=6.5)


def note_above_task(axes, x, text):
    """A note just above the panel, centred on the position of a task."""
    above = dict(transform=axes.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
    axes.text(x, 1.03, text, **above)


def family_handles():
    return [
        Line2D([], [], marker="o", ls="", ms=4, mfc=color, mec="white", mew=0.3, label=family)
        for family, color in FAMILY_COLOR.items()
    ]


def mean_handle(label):
    style = marker_style(BLACK, filled=True)
    return Line2D([], [], marker="o", ms=3.8, color=BLACK, lw=1.0, label=label, **style)


def marker_handle(label, color, size, filled=True):
    return Line2D([], [], marker="o", ls="", ms=size, label=label, **marker_style(color, filled))


def p_label(p):
    return "P " + p_text(p)


def p_on_tasks(p_values):
    """The P of one test on each task, in one phrase when every one is below 0.001."""
    if all(p < 0.001 for p in p_values):
        return "P < 0.001 on every task"
    return ", ".join(p_label(p) for p in p_values)
