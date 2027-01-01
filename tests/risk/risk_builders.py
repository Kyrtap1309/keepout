"""Builders and strategies for the risk tests."""

from typing import TypedDict, Unpack

from builders import at, b1_text, set_keyword
from hypothesis import strategies as st

import keepout.cdm
from keepout.cdm import Cdm
from keepout.risk import PcObservation

pcs = st.one_of(st.just(0.0), st.floats(1e-12, 1.0))
"""Probabilities across the levels, including exactly 0."""

days = st.one_of(st.sampled_from([3.0, 2.0, 1.0, 0.0, -0.1]), st.floats(-0.5, 7.0))
"""Times before TCA [d]; the few fixed ones make simultaneous observations
likely."""


@st.composite
def observations(draw: st.DrawFn) -> PcObservation:
    """Any observation: also failed ones, ones issued after TCA, upper bounds,
    ones with diagnostics or a Monte Carlo interval."""
    when = draw(days)
    if draw(st.booleans()):
        return at(when, None)
    pc = draw(pcs)
    return at(
        when,
        pc,
        kind=draw(st.sampled_from(["estimate", "upper_bound"])),
        diagnostics=draw(st.sampled_from([(), ("covariance repaired",)])),
        ci_high=draw(st.one_of(st.none(), st.floats(pc, 1.0))),
    )


class B1Changes(TypedDict, total=False):
    """Optional changes of :func:`~builders.b1_text`."""

    created: str
    tca: str
    secondary: str
    conjunction_id: str | None


def b1_cdm(
    message_id: str = "B1-1",
    *,
    reported_pc: str = "4.835E-05",
    assumed_covariance: bool = False,
    **changes: Unpack[B1Changes],
) -> Cdm:
    """The CDM of :func:`~builders.b1_text`; with ``assumed_covariance``, the
    secondary's covariance is assumed (``COVARIANCE_METHOD = DEFAULT``)."""
    text = b1_text(message_id, **changes)
    text = set_keyword(text, "COLLISION_PROBABILITY", reported_pc)
    if assumed_covariance:
        head, keyword, secondary_part = text.rpartition("COVARIANCE_METHOD")
        text = head + set_keyword(keyword + secondary_part, keyword, "DEFAULT")
    return keepout.cdm.loads(text)
