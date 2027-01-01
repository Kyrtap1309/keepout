"""The Python examples of the README and the guides, run as written: a page's
examples in order, in one namespace, each printing the ``text`` block right
after it."""

import contextlib
import io
import re
import shutil
from pathlib import Path
from typing import Final, NamedTuple

import pytest

REPO: Final = Path(__file__).parents[1]

SKIPPED: Final = {
    "fetch_catalog().omms": "downloads CelesTrak's catalog",
    "SpaceTrackClient()": "needs a Space-Track account",
}
"""Examples not run, by a piece of their code, and why."""

SLOW: Final = frozenset(
    {"maneuver.md", "pc-3d.md", "risk.md", "screening.md", "synthetic.md"}
)
"""Pages whose examples take more than a few seconds (Monte Carlo, burn
grids, a week's screening)."""


class Example(NamedTuple):
    """A ``python`` block of a page."""

    line: int
    code: str
    shown: str | None
    """The ``text`` block right after it: what it prints."""


def examples(page: Path) -> list[Example]:
    """The ``python`` blocks of ``page``, in order."""
    text = page.read_text(encoding="utf-8")
    blocks = list(re.finditer(r"^```(\w*)\n(.*?)^```$", text, re.DOTALL | re.MULTILINE))
    following = [*blocks[1:], None][: len(blocks)]
    return [
        Example(
            text.count("\n", 0, block.start()) + 2,
            block[2],
            after[2] if after is not None and after[1] == "text" else None,
        )
        for block, after in zip(blocks, following, strict=True)
        if block[1] == "python"
    ]


def is_skipped(example: Example) -> bool:
    return any(piece in example.code for piece in SKIPPED)


PAGES: Final = [
    page
    for page in (REPO / "README.md", *sorted((REPO / "docs").glob("*.md")))
    if not all(is_skipped(example) for example in examples(page))
]


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The current folder, as a reader has it in a clone: the repository's
    files, and the ``catalog.csv`` and ``cdms/`` the examples name as the
    reader's own. What an example writes stays in it."""
    for folder in ("examples", "tests"):
        (tmp_path / folder).symlink_to(REPO / folder)
    fixture = REPO / "tests/screening/data/celestrak-fixture.csv"
    (tmp_path / "catalog.csv").symlink_to(fixture)
    shutil.copytree(REPO / "examples/dashboard/cdms", tmp_path / "cdms")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_lists_name_examples_of_the_pages() -> None:
    code = "".join(
        example.code
        for page in (REPO / "docs").glob("*.md")
        for example in examples(page)
    )
    assert all(piece in code for piece in SKIPPED)
    assert {page.name for page in PAGES} > SLOW


@pytest.mark.usefixtures("clone")
@pytest.mark.parametrize(
    "guide",
    [
        pytest.param(
            page, id=page.name, marks=[pytest.mark.slow] if page.name in SLOW else []
        )
        for page in PAGES
    ],
)
def test_the_examples_of_a_page_print_what_it_shows(guide: Path) -> None:
    # As __main__: the examples with workers call their main() only then.
    namespace: dict[str, object] = {"__name__": "__main__"}
    for example in examples(guide):
        if is_skipped(example):
            continue
        # The code's line numbers are the page's, for a traceback.
        source = "\n" * (example.line - 1) + example.code
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(source, str(guide), "exec"), namespace)  # noqa: S102
        if example.shown is not None:
            assert printed.getvalue() == example.shown, f"line {example.line}"
