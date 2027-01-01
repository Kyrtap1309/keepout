"""CDMs for the store tests: the CCSDS annex example with its header, TCA
and secondary object changed; settings, row counts and jobs."""

from pathlib import Path
from typing import TypedDict, Unpack

import astropy.units as u
from builders import EPOCH, b1_text, known
from sqlalchemy import delete, func, select

import keepout.cdm
from keepout._types import JsonValue
from keepout.cdm import Cdm
from keepout.pc import computation
from keepout.settings import Settings
from keepout.store import CdmInput, Job, JobQueue, Store, models
from keepout.store.codec import result_key
from keepout.store.planning import run_refresh_job

TCA = EPOCH
"""The example's TCA."""

FOSTER = Settings(compute=computation("foster"), combined_hard_body_radius=20.0)
"""Settings of a fast Pc, with the HBR the example lacks."""


class CdmChanges(TypedDict, total=False):
    """Optional changes of :func:`cdm_text`."""

    tca: float
    created: float
    secondary: str
    conjunction_id: str | None


def cdm_text(
    message_id: str,
    *,
    tca: float = 0.0,
    created: float = -86_400.0,
    secondary: str = "30337",
    conjunction_id: str | None = None,
) -> str:
    """The KVN of the example as ``message_id``, its TCA ``tca`` seconds
    after the example's and created ``created`` seconds from that TCA."""
    when = TCA + tca * u.s
    return b1_text(
        message_id,
        created=(when + created * u.s).isot,
        tca=when.isot,
        secondary=secondary,
        conjunction_id=conjunction_id,
    )


def cdm(message_id: str, **changes: Unpack[CdmChanges]) -> Cdm:
    """The CDM of :func:`cdm_text`."""
    return keepout.cdm.loads(cdm_text(message_id, **changes))


def message(message_id: str, **changes: Unpack[CdmChanges]) -> CdmInput:
    """The CDM of :func:`cdm_text`, to ingest."""
    return CdmInput.of(cdm(message_id, **changes), origin="test")


def written(path: Path, text: str) -> Path:
    """``path`` with ``text`` written to it."""
    path.write_text(text, encoding="utf-8")
    return path


def count_rows(store: Store, table: type[models.Base]) -> int:
    """How many rows ``table`` of ``store`` has."""
    with store.read() as session:
        return session.scalar(select(func.count()).select_from(table)) or 0


def drop_result(store: Store, message_id: str, settings: Settings) -> None:
    """Forget the Pc of a CDM cached for ``settings``."""
    with store.write() as session:
        session.execute(
            delete(models.Result).where(
                models.Result.message_id == message_id,
                models.Result.key == result_key(settings),
            )
        )


def missing_pc(store: Store, event_id: str, settings: Settings) -> tuple[str, ...]:
    """The CDMs of a stored event whose Pc is not cached for ``settings``,
    oldest first."""
    return known(store.detail(event_id, settings)).missing


def submit_job(queue: JobQueue, event_id: str, settings: Settings = FOSTER) -> Job:
    """The job of the event's plan for ``settings``, queued or found."""
    return known(queue.submit(event_id, settings).job)


def submit_refresh(queue: JobQueue, event_id: str, settings: Settings = FOSTER) -> Job:
    """The job of the event's refresh for ``settings``, queued or found."""
    return known(queue.submit_refresh(event_id, settings).job)


def claim_job(queue: JobQueue, worker: str = "w1") -> Job:
    """The job ``worker`` claims; the test fails if it gets none."""
    return known(queue.claim(worker))


def refreshed(path: str, job: Job) -> dict[str, JsonValue]:
    """The observations of a refresh job (:func:`run_refresh_job`), its
    batches as one result."""
    observations: dict[str, JsonValue] = {}
    for batch in run_refresh_job(path, job, None):
        found = batch["observations"]
        assert isinstance(found, dict)
        observations.update(found)
    return {"observations": observations}
