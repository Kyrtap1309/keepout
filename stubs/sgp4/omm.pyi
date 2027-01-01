import csv
from collections.abc import Mapping
from typing import IO

from sgp4.api import Satrec

def parse_csv(file: IO[str]) -> csv.DictReader[str]: ...
def initialize(
    sat: Satrec, fields: Mapping[str, str], gravconst: int = ...
) -> None: ...
