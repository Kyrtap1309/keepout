"""The event page's data, without Streamlit: an event read from the store
and assessed, and the figures of its Pc trend, encounter plane and geometry
at TCA drawn with Plotly (``tools/dashboard_benchmark.py`` times them).

Nothing here computes a Pc: the page shows the Pc the store has.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from keepout.dashboard import plots
from keepout.figures import encounter_figure, geometry_figure, trend_figure
from keepout.risk import DEFAULT_DECISION_CONFIG
from keepout.units import HOUR

if TYPE_CHECKING:
    from collections.abc import Mapping

    import plotly.graph_objects as go

    from keepout.conjunction import Conjunction
    from keepout.figures import GeometryFigure, TrendFigure
    from keepout.risk import Assessment, PcObservation
    from keepout.settings import Settings
    from keepout.store import EventDetail, Store

__all__ = [
    "EventView",
    "encounter_plot",
    "event_view",
    "geometry_of",
    "geometry_plot",
    "is_max_pc",
    "latest_conjunction",
    "trend_of",
    "trend_plot",
]


@dataclass(frozen=True, slots=True)
class EventView:
    """What the event page shows of an event.

    ``detail`` is the event as the store has it. ``observations`` holds the
    cached Pc observation of each CDM that has one, by ``MESSAGE_ID``.
    ``assessment`` is the event's risk, ``None`` unless every Pc is computed.
    """

    detail: EventDetail
    observations: Mapping[str, PcObservation]
    assessment: Assessment | None


def event_view(store: Store, event_id: str, settings: Settings) -> EventView | None:
    """An event read in one transaction, assessed with the settings'
    thresholds only when every Pc is computed, as the events list does;
    ``None`` if there is no such event.

    Raises
    ------
    StoreError
        If the store cannot be read.
    CdmParseError, EventError
        If its stored CDMs no longer parse or make an event.
    """
    detail = store.detail(event_id, settings)
    if detail is None:
        return None
    observations: dict[str, PcObservation] = {
        message_id: item for message_id, item in detail.observations if item is not None
    }
    return EventView(detail, observations, detail.assessment(settings.thresholds))


def trend_of(view: EventView) -> TrendFigure | None:
    """The event's Pc trend with its assessment's thresholds; ``None`` until
    it is assessed."""
    if view.assessment is None:
        return None
    return trend_figure(view.assessment)


def trend_plot(figure: TrendFigure) -> go.Figure:
    """The Pc trend drawn with Plotly, with the decision point."""
    hours = DEFAULT_DECISION_CONFIG.decision_point / HOUR
    return plots.trend(figure, decision_point_hours=hours)


def latest_conjunction(view: EventView, settings: Settings) -> Conjunction:
    """The latest CDM's conjunction with the settings' hard-body radius (or
    the CDM's) and policy, its encounter plane built.

    Raises
    ------
    HardBodyRadiusError
        If neither the settings nor the CDM give a hard-body radius.
    GeometryError
        If there is no encounter plane at TCA.
    KeepoutError
        If the CDM's states or covariances cannot be used otherwise.
    """
    conjunction = view.detail.event.latest.conjunction(
        combined_hard_body_radius=settings.combined_hard_body_radius,
        policy=settings.policy,
    )
    _ = conjunction.plane  # Built and cached here, or GeometryError.
    return conjunction


def is_max_pc(view: EventView, conjunction: Conjunction) -> bool:
    """Whether the latest Pc is a maximum Pc, or both covariances are
    unknown: no ellipse is drawn then."""
    observation = view.observations.get(view.detail.event.latest.message_id)
    if observation is not None and observation.kind == "upper_bound":
        return True
    return len(conjunction.unknown_covariance) == 2


def encounter_plot(conjunction: Conjunction, *, max_pc: bool) -> go.Figure:
    """The encounter plane drawn with Plotly; ``max_pc`` leaves out the
    covariance ellipses (:func:`is_max_pc`)."""
    figure = encounter_figure(conjunction.plane, conjunction.combined_hard_body_radius)
    return plots.encounter(figure, covariance=not max_pc)


def geometry_of(conjunction: Conjunction) -> GeometryFigure:
    """The relative geometry at TCA of a conjunction.

    Raises
    ------
    GeometryError
        If the primary's RTN frame is undefined (its position zero or along
        its velocity).
    """
    return geometry_figure(conjunction, conjunction.combined_hard_body_radius)


def geometry_plot(figure: GeometryFigure, *, max_pc: bool) -> go.Figure:
    """The geometry at TCA drawn with Plotly; ``max_pc`` leaves out the
    covariance ellipsoid (:func:`is_max_pc`)."""
    return plots.geometry(figure, covariance=not max_pc)
