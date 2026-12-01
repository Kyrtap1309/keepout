"""keepout's distribution name: what pip installs, as opposed to the
``keepout`` package it imports.

Standard library only: :mod:`keepout.cli.extras` reads it before it knows
that the ``cli`` extra is installed.
"""

from typing import Final

__all__ = ["DISTRIBUTION"]

DISTRIBUTION: Final = "keepout-ca"
"""keepout's name on PyPI (another project holds ``keepout``)."""
