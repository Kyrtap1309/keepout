"""Screening: finding the close approaches of primaries with a catalog.

:func:`screen` does it all for element sets. It returns a
:class:`ScreeningResult` of close approaches (:class:`CloseApproach`, in
GCRF) and the element sets it left out (:class:`SkippedObject`, with a
:class:`SkipReason`). :class:`ScreeningVolume` is the region around a
primary inside which an approach is reported.

Its steps can be used alone: :func:`apogee_perigee_filter` rules out pairs
before anything is propagated, and :class:`ApproachSearch` finds every local
minimum of the range of the others on a time grid (:func:`time_grid`), as a
:class:`SearchResult` of :class:`RangeMinimum`.

The guide: ``docs/screening.md``.
"""

from keepout.screening.filters import apogee_perigee_filter
from keepout.screening.pipeline import DEFAULT_DURATION, MAX_AGE, MAX_LEAD, screen
from keepout.screening.result import (
    CloseApproach,
    ScreeningResult,
    ScreeningRole,
    SkippedObject,
    SkipReason,
)
from keepout.screening.search_result import (
    ObjectFailure,
    RangeMinimum,
    SearchResult,
)
from keepout.screening.tca import ApproachSearch, time_grid
from keepout.screening.volume import (
    DEFAULT_VOLUME,
    SFS_HANDBOOK_VOLUMES,
    ScreeningVolume,
    SfsRegime,
    VolumeRule,
    sfs_regime,
    volume_for,
)

__all__ = [
    "DEFAULT_DURATION",
    "DEFAULT_VOLUME",
    "MAX_AGE",
    "MAX_LEAD",
    "SFS_HANDBOOK_VOLUMES",
    "ApproachSearch",
    "CloseApproach",
    "ObjectFailure",
    "RangeMinimum",
    "ScreeningResult",
    "ScreeningRole",
    "ScreeningVolume",
    "SearchResult",
    "SfsRegime",
    "SkipReason",
    "SkippedObject",
    "VolumeRule",
    "apogee_perigee_filter",
    "screen",
    "sfs_regime",
    "time_grid",
    "volume_for",
]
