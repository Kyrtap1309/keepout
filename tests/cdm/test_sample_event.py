"""The sample event in ``tests/cdm/data/event/``: three CDMs of one
encounter, built from ``tracss_v2.kvn``, which the examples of
``docs/risk.md`` read.

Run this file as a script to write the CDMs again::

    uv run python tests/cdm/test_sample_event.py
"""

import dataclasses
from pathlib import Path
from typing import Final

from astropy.time import Time

from keepout.cdm import Cdm, ObjectMetadata, kvn, load, make_cdm
from keepout.conjunction import Conjunction
from keepout.covariance import make_covariance
from keepout.objects import ObjectState

REPO: Final = Path(__file__).parents[2]
SAMPLE: Final = REPO / "tests" / "cdm" / "data" / "tracss_v2.kvn"
EVENT: Final = REPO / "tests" / "cdm" / "data" / "event"

UPDATES: Final = (
    ("2025-05-29T08:00:00.000", 1000.0),
    ("2025-05-30T20:00:00.000", 25.0),
    ("2025-06-01T12:00:00.000", 1.0),
)
"""Each CDM's creation date and the factor its covariances are multiplied by:
the covariances shrink as the TCA nears, so the Pc rises."""

HARD_BODY_RADIUS: Final = 10.0
"""Each object's ``HBR`` [m]: 20 m combined."""


def sample_event() -> list[Cdm]:
    """The three CDMs, oldest first.

    Both objects' states are those of ``tracss_v2.kvn`` (in GCRF), with its
    covariances multiplied by the factors of :data:`UPDATES` and an ``HBR``
    of 10 m each.
    """
    source = load(SAMPLE)
    primary, secondary = source.object_states()
    metadata = [
        ObjectMetadata(
            item.name,
            item.international_designator,
            maneuverable=item.maneuverable,
        )
        for item in (source.object1, source.object2)
    ]

    def scaled(item: ObjectState, factor: float) -> ObjectState:
        covariance = item.covariance
        assert covariance is not None
        matrix = covariance.matrix * factor
        return dataclasses.replace(
            item,
            covariance=make_covariance(matrix, "GCRF", covariance.epoch),
            hard_body_radius=HARD_BODY_RADIUS,
        )

    return [
        make_cdm(
            Conjunction(
                scaled(primary, factor),
                scaled(secondary, factor),
                2 * HARD_BODY_RADIUS,
            ),
            *metadata,
            created=Time(created, scale="utc", precision=3),
            comments=("keepout sample event, built from tracss_v2.kvn",),
        )
        for created, factor in UPDATES
    ]


def write_sample_event() -> None:
    """Write :func:`sample_event` to :data:`EVENT`, one KVN file per CDM."""
    EVENT.mkdir(exist_ok=True)
    for message in sample_event():
        kvn.dump(message, EVENT / f"{message.message_id}.kvn")


def test_the_committed_cdms_are_the_sample_event() -> None:
    committed = sorted(EVENT.glob("*.kvn"))
    built = sample_event()
    assert [path.stem for path in committed] == [cdm.message_id for cdm in built]
    for path, message in zip(committed, built, strict=True):
        assert path.read_text(encoding="utf-8") == kvn.dumps(message)


if __name__ == "__main__":
    write_sample_event()
