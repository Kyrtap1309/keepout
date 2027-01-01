"""The chart of an event's Pc against the days to TCA, for the reports'
pages.

``tools/risk_report.py`` and ``tools/iridium_cosmos_report.py`` draw it with
matplotlib from a :class:`keepout.figures.TrendFigure`; this module only
draws what they share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from matplotlib.figure import Figure

from keepout.figures import (
    DECISION_POINT_COLOUR,
    FIT_COLOUR,
    RISK_COLOURS,
    THRESHOLD_LABELS,
)
from keepout.units import DAY, HOUR

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes

    from keepout._types import FloatArray
    from keepout.figures import TrendFigure


def trend_chart(
    figure: TrendFigure,
    draw: Callable[[Axes, FloatArray], None],
    *,
    decision_point: float,
    height: float,
) -> Figure:
    """The Pc against the days to TCA on a log axis: the line joining the
    points, what ``draw`` adds, the thresholds and the decision point.

    Parameters
    ----------
    figure
        The trend.
    draw
        Draws the points, given the axes and the days to TCA of each, and
        sets the axes' limits, labels and title.
    decision_point
        The decision point [s before TCA].
    height
        The chart's height [in].
    """
    days: FloatArray = figure.hours_to_tca * HOUR / DAY
    drawing = Figure(figsize=(8.5, height))
    axes = drawing.subplots()
    axes.set_yscale("log")
    if len(figure.pc) >= 2:
        axes.plot(days, figure.pc, color=FIT_COLOUR, linewidth=1.0, zorder=1)
    draw(axes, days)
    for value, level in reversed(figure.thresholds):
        axes.axhline(
            value,
            color=RISK_COLOURS[level],
            linestyle="--",
            label=f"{THRESHOLD_LABELS[level]} {value:.0e}",
        )
    axes.axvline(
        decision_point / DAY,
        color=DECISION_POINT_COLOUR,
        linestyle=":",
        label="decision point",
    )
    axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="small")
    axes.grid(visible=True, which="major", alpha=0.3)
    drawing.tight_layout()
    return drawing
