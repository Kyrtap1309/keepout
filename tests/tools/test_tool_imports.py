"""What the tools may import of keepout, and the timing files of anything.

import-linter checks the package's own imports, not ``tools/`` (not a
package), so these tests read every tool's imports themselves:

- A private module (``keepout._x`` or ``keepout.y._x``) is the package's to
  change; a tool that needs one of its names says why in :data:`ALLOWED`, and
  anything else goes through the public API.
- ``tools/dashboard_timing.py`` and ``tools/screening_timing.py`` run with the
  Python environment of an older tree (the benchmarks' ``compare``), so they
  import nothing from ``tools/`` and, of keepout, only :data:`MINIMAL_API`:
  names there since keepout had what the file times. Adding one means the
  benchmark can no longer time trees from before it, so check that first.
"""

import ast
from pathlib import Path
from typing import Final

import pytest
from generated import REPO

TOOLS: Final = sorted((REPO / "tools").glob("*.py"))

ALLOWED: Final = {
    # Plain-text helpers, so the pages word numbers, times and plurals as
    # the CLI does.
    ("keepout._text", "isot"),
    ("keepout._text", "minute"),
    ("keepout._text", "pc_text"),
    ("keepout._text", "plural"),
    ("keepout._text", "utc"),
    # The CLI's default of --workers and the one-thread environment, so the
    # tools screen and time as the CLI does.
    ("keepout._workers", "DEFAULT_WORKERS"),
    ("keepout._workers", "ONE_THREAD"),
    ("keepout._workers", "process_pool"),
    ("keepout._workers", "resolve_workers"),
    # The check a command-line radius gets, worded as the library words it.
    ("keepout._validation", "require_positive"),
    # The type of the figures' arrays, and the JSON value type the snapshot
    # manifests are written as.
    ("keepout._types", "FloatArray"),
    ("keepout._types", "JsonValue"),
    # The source clients' download, digest and atomic write, so the snapshot
    # tools save bodies as the clients' caches do.
    ("keepout.sources._http", "Downloader"),
    ("keepout.sources._http", "http_download"),
    ("keepout.sources._store", "sha256_of"),
    ("keepout.sources._store", "store_bytes"),
    ("keepout.sources._store", "store_json"),
}
"""Each private (module, name) a tool may import, grouped by why."""


MINIMAL_API: Final = {
    # Since keepout.dashboard; of the store, only Store.ingest and
    # Store.cache are called, and of keepout.dashboard.event_data the event
    # page's data path (event_view, trend_of, trend_plot, latest_conjunction,
    # is_max_pc, encounter_plot, geometry_of, geometry_plot).
    "dashboard_timing.py": {
        ("keepout.cdm", "Cdm"),
        ("keepout.cdm", "ObjectMetadata"),
        ("keepout.cdm", "make_cdm"),
        ("keepout.conjunction", "Conjunction"),
        ("keepout.covariance", "Covariance"),
        ("keepout.dashboard", "event_data"),
        ("keepout.dashboard.context", "open_existing"),
        ("keepout.dashboard.listing", "page_of"),
        ("keepout.objects", "ObjectState"),
        ("keepout.orbits", "EARTH_MU"),
        ("keepout.propagation.forces", "EARTH_RADIUS"),
        ("keepout.risk", "PcObservation"),
        ("keepout.settings", "Settings"),
        ("keepout.state", "StateVector"),
        ("keepout.store", "CdmInput"),
        ("keepout.store", "Store"),
        ("keepout.store", "open_store"),
    },
    # Since keepout.screening.
    "screening_timing.py": {
        ("keepout.omm", "Omm"),
        ("keepout.omm", "load"),
        ("keepout.screening", "ScreeningResult"),
        ("keepout.screening", "ScreeningVolume"),
        ("keepout.screening", "VolumeRule"),
        ("keepout.screening", "screen"),
        ("keepout.screening.volume", "SOCRATES_RADIUS"),
        ("keepout.units", "DAY"),
    },
}
"""The keepout (module, name) pairs each timing file may import."""


def imports(path: Path) -> set[tuple[str, str]]:
    """The (module, name) pairs ``path`` imports; ``*`` for a whole module."""
    found: set[tuple[str, str]] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {(alias.name, "*") for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found |= {(node.module or ".", alias.name) for alias in node.names}
    return found


def private(module: str) -> bool:
    """Whether ``module`` is a private keepout module."""
    parts = module.split(".")
    return parts[0] == "keepout" and any(part.startswith("_") for part in parts)


def private_imports(path: Path) -> set[tuple[str, str]]:
    """The private keepout (module, name) pairs ``path`` imports; ``*`` for a
    whole module, however it is imported."""
    found: set[tuple[str, str]] = set()
    for module, name in imports(path):
        if private(module):
            found.add((module, name))
        elif private(f"{module}.{name}"):
            found.add((f"{module}.{name}", "*"))
    return found


@pytest.mark.parametrize("path", TOOLS, ids=lambda path: path.name)
def test_a_tool_imports_only_allowed_private_names(path: Path) -> None:
    assert private_imports(path) - ALLOWED == set()


def test_every_allowed_private_name_is_used() -> None:
    used = set().union(*(private_imports(path) for path in TOOLS))
    assert ALLOWED - used == set()


def test_a_private_module_is_found_however_it_is_imported(tmp_path: Path) -> None:
    path = tmp_path / "tool.py"
    path.write_text(
        "import keepout._a\n"
        "from keepout import _b\n"
        "from keepout.c._d import e\n"
        "from keepout.f import g\n",
        encoding="utf-8",
    )
    assert private_imports(path) == {
        ("keepout._a", "*"),
        ("keepout._b", "*"),
        ("keepout.c._d", "e"),
    }


@pytest.mark.parametrize("name", sorted(MINIMAL_API))
def test_a_timing_file_imports_only_the_minimal_api(name: str) -> None:
    imported = imports(REPO / "tools" / name)
    of_keepout = {pair for pair in imported if pair[0].split(".")[0] == "keepout"}
    assert of_keepout <= MINIMAL_API[name]


@pytest.mark.parametrize("name", sorted(MINIMAL_API))
def test_a_timing_file_imports_nothing_from_the_tools(name: str) -> None:
    modules = {module.split(".")[0] for module, _ in imports(REPO / "tools" / name)}
    assert modules & {path.stem for path in TOOLS} == set()
