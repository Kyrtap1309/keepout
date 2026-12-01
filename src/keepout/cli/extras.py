"""The extras the commands need, and the line that says how to install one.

Imports neither Typer nor the numerical libraries: :func:`keepout.cli.main`
uses it before it knows that the ``cli`` extra is there.
"""

from collections.abc import Collection

from keepout._distribution import DISTRIBUTION

__all__ = ["install_hint", "missing_extra"]


def install_hint(*extras: str) -> str:
    """The command that installs keepout with ``extras``:
    ``pip install "keepout-ca[cli,store]"``."""
    return f'pip install "{DISTRIBUTION}[{",".join(extras)}]"'


def missing_extra(exc: ModuleNotFoundError, modules: Collection[str]) -> bool:
    """Whether ``exc`` is about one of ``modules`` (top-level packages of an
    extra), or a module of one."""
    return (exc.name or "").partition(".")[0] in modules
