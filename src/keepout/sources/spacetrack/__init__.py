"""Space-Track.org: the full GP catalog and the public CDM summaries, within
the site's published limits.

:func:`fetch_catalog` downloads the element sets of every tracked object in
orbit, about 32 000 (:data:`CATALOG`), as the same
:class:`~keepout.sources.catalog.Catalog` as CelesTrak's client.
:func:`fetch_public_cdms` downloads the public summaries of the approaches
still to come (:data:`PUBLIC_CDMS`) as :class:`PublicCdm` rows.
:class:`SpaceTrackClient` is the session underneath, for both in one login or
for other queries.

Space-Track needs a free account: :class:`Credentials` come only from the
environment, and are never shown. It suspends accounts that query too often, so
the client enforces the published limits itself (:class:`Throttle`,
:data:`CLASS_INTERVALS`). A query it may not send yet raises
:class:`~keepout.errors.RateLimited` without contacting Space-Track. The time
of each class's last query is kept in the cache directory, so processes sharing
one share the limits.

GP element sets may be redistributed with citation (USSPACECOM/18 SDS via
Space-Track.org); other classes, ``cdm_public`` among them, not without
approval.

The guide: ``docs/spacetrack.md``.
"""

from keepout.sources.spacetrack._client import (
    SpaceTrackClient,
    fetch_catalog,
    fetch_public_cdms,
    read_catalog,
)
from keepout.sources.spacetrack._credentials import (
    HIDDEN,
    IDENTITY_VARIABLE,
    PASSWORD_VARIABLE,
    Credentials,
)
from keepout.sources.spacetrack._query import (
    BASE_URL,
    CATALOG,
    CLASS_INTERVALS,
    LOGIN_URL,
    LOGOUT_URL,
    PUBLIC_CDMS,
    QUERY_URL,
    Query,
    RequestClass,
)
from keepout.sources.spacetrack._throttle import PER_HOUR, PER_MINUTE, Throttle
from keepout.sources.spacetrack._transport import (
    Request,
    Response,
    Transport,
    UrllibTransport,
)
from keepout.sources.spacetrack.public_cdm import (
    PUBLIC_CDM_COLUMNS,
    PublicCdm,
    PublicCdmObject,
    PublicCdms,
    read_public_cdms,
)

__all__ = [
    "BASE_URL",
    "CATALOG",
    "CLASS_INTERVALS",
    "HIDDEN",
    "IDENTITY_VARIABLE",
    "LOGIN_URL",
    "LOGOUT_URL",
    "PASSWORD_VARIABLE",
    "PER_HOUR",
    "PER_MINUTE",
    "PUBLIC_CDMS",
    "PUBLIC_CDM_COLUMNS",
    "QUERY_URL",
    "Credentials",
    "PublicCdm",
    "PublicCdmObject",
    "PublicCdms",
    "Query",
    "Request",
    "RequestClass",
    "Response",
    "SpaceTrackClient",
    "Throttle",
    "Transport",
    "UrllibTransport",
    "fetch_catalog",
    "fetch_public_cdms",
    "read_catalog",
    "read_public_cdms",
]
