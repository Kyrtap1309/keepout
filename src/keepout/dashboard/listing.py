"""The events list's data, without Streamlit: a page of the store's events
as the events page reads it (``tools/dashboard_benchmark.py`` times it)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from astropy.time import Time

    from keepout.settings import Settings
    from keepout.store import Store, SummaryPage

__all__ = ["PAGE_SIZE", "page_of"]

PAGE_SIZE: Final = 25
"""Events on a page of the list."""


def page_of(
    store: Store,
    settings: Settings,
    *,
    as_of: Time,
    include_past: bool = False,
    offset: int = 0,
) -> SummaryPage:
    """The page of the events list at ``offset`` (how many events come before
    it), moved back to the last page if the list has become shorter: the page's
    own ``offset`` is where it was read.

    Events whose latest TCA is before ``as_of`` are past, and listed only with
    ``include_past``. ``settings`` are those of the cached Pc, and their
    thresholds.

    Raises
    ------
    StoreError
        If the store cannot be read.
    """

    def read(start: int) -> SummaryPage:
        return store.summaries(
            settings,
            as_of=as_of,
            include_past=include_past,
            offset=start,
            limit=PAGE_SIZE,
        )

    page = read(offset)
    if not page.items and page.total and offset:
        page = read((page.total - 1) // PAGE_SIZE * PAGE_SIZE)
    return page
