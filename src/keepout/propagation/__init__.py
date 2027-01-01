"""Propagation of many objects at once.

:class:`Propagator` is the interface screening relies on: states of N
objects at T times as an :class:`Ephemeris`, and bounds on each object's
distance from the Earth's centre (:class:`RadiusBounds`). Three classes
implement it:

- :class:`Sgp4Propagator`: SGP4 for OMM element sets, in TEME;
- :class:`CowellPropagator`: numerical integration under a
  :class:`ForceModel` in GCRF;
- :class:`ManeuveredPropagator`: any propagator of one object plus the
  effect of a burn, for the re-screen of a planned burn.

:func:`integrate` carries many states through one integration;
:mod:`keepout.maneuver` uses it for a whole grid of burns.
:func:`propagate_in_chunks` walks a long time grid in bounded memory, and
:func:`pair_states` gives the states of single pairs.
"""

from keepout.propagation.base import (
    CHUNK_STATES,
    DECAYED,
    ERROR_MESSAGES,
    NO_ERROR,
    Ephemeris,
    ErrorArray,
    Propagator,
    RadiusBounds,
    States,
    describe_error,
    pair_sampler,
    propagate_in_chunks,
    time_offsets,
)
from keepout.propagation.cowell import CowellPropagator, integrate
from keepout.propagation.forces import EARTH_RADIUS, ForceModel, earth_pole
from keepout.propagation.maneuvered import ManeuveredPropagator
from keepout.propagation.sgp4_prop import (
    MAX_SATREC_NUMBER,
    PairStates,
    Sgp4Propagator,
    Sgp4Shape,
    pair_states,
    satrec_of,
    sgp4_shape,
)

__all__ = [
    "CHUNK_STATES",
    "DECAYED",
    "EARTH_RADIUS",
    "ERROR_MESSAGES",
    "MAX_SATREC_NUMBER",
    "NO_ERROR",
    "CowellPropagator",
    "Ephemeris",
    "ErrorArray",
    "ForceModel",
    "ManeuveredPropagator",
    "PairStates",
    "Propagator",
    "RadiusBounds",
    "Sgp4Propagator",
    "Sgp4Shape",
    "States",
    "describe_error",
    "earth_pole",
    "integrate",
    "pair_sampler",
    "pair_states",
    "propagate_in_chunks",
    "satrec_of",
    "sgp4_shape",
    "time_offsets",
]
