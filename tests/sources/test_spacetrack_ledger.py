"""The Space-Track request ledger's lock: one process reserves at a time."""

import errno
import fcntl
import threading
from pathlib import Path

import pytest

from keepout.errors import SourceFormatError
from keepout.sources.spacetrack._ledger import LOCK_SUFFIX, RequestLedger


def test_the_ledger_lock_makes_a_second_holder_wait(tmp_path: Path) -> None:
    # flock locks an open file, not a process: a second open in another
    # thread waits as another process would.
    ledger = RequestLedger(tmp_path / "spacetrack" / "requests.json")
    entered = threading.Event()

    def second() -> None:
        with RequestLedger(ledger.path).locked():
            entered.set()

    with ledger.locked():
        thread = threading.Thread(target=second)
        thread.start()
        assert not entered.wait(0.3)
    thread.join(5.0)
    assert entered.is_set()
    assert (tmp_path / "spacetrack" / f"requests.json{LOCK_SUFFIX}").exists()


def test_the_ledger_lock_keeps_the_record(tmp_path: Path) -> None:
    ledger = RequestLedger(tmp_path / "requests.json")
    with ledger.locked():
        ledger.write({"gp": 1.5})
    with ledger.locked():
        assert ledger.read() == {"gp": 1.5}


def test_a_file_system_without_locks_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", refuse)
    ledger = RequestLedger(tmp_path / "requests.json")
    with (
        pytest.raises(SourceFormatError, match=r"cannot lock .*No locks available"),
        ledger.locked(),
    ):
        raise AssertionError("locked")
