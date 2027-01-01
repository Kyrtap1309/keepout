"""What an outcome says in words, shared by the command line and the dashboard."""

from dataclasses import replace

import astropy.units as u
from astropy.time import Time
from builders import leo_crossing

from keepout.maneuver import ManeuverOption, RescreenResult, plan_event
from keepout.maneuver.wording import event_line, merged_notes, notes_of
from keepout.pc import computation

START = Time("2026-10-06T00:00:00", scale="utc")


def rescreen_without_the_event() -> RescreenResult:
    """A re-screen that screened the event's secondary and found it nowhere
    near the event's TCA."""
    option = ManeuverOption(
        burn_lead=3600.0,
        delta_v=0.1,
        pc=0.0,
        range_at_tca=0.0,
        method="foster",
        meets_target=True,
    )
    return RescreenResult(
        option=option,
        new_approaches=(),
        closer_approaches=(),
        event_returns=(),
        event_range=None,
        window=(START, START + 7 * u.day),
        catalog_objects=10,
        secondary_screened=True,
        skipped_objects=0,
    )


def test_event_line_gives_the_tca_tolerance_the_rescreen_used() -> None:
    line = event_line(rescreen_without_the_event(), "47826", 300.0)
    assert line.endswith("no approach within 5 min of the CDM's TCA after the burn.")


def test_a_note_of_the_baseline_and_burns_is_said_once_naming_them() -> None:
    notes = [
        "2-D Pc may be off",
        "drag is off",
        "prograde: 2-D Pc may be off",
        "retrograde: 2-D Pc may be off",
        "retrograde: slow encounter",
    ]
    assert merged_notes(notes) == [
        "2-D Pc may be off (baseline, prograde, retrograde)",
        "drag is off",
        "retrograde: slow encounter",
    ]


def test_a_note_with_a_colon_of_its_own_is_kept() -> None:
    assert merged_notes(["drag: off"]) == ["drag: off"]


def test_the_notes_of_a_burn_of_ones_own_are_shown_with_the_event_s() -> None:
    outcome = plan_event(
        leo_crossing(), compute=computation("foster"), burn=(6 * 3600.0, 0.01)
    )
    (burn,) = outcome.burns
    noted = replace(burn, option=replace(burn.option, notes=("the Pc may be off",)))
    assert notes_of(replace(outcome, burns=(noted,))) == [
        *outcome.notes,
        "prograde: the Pc may be off",
    ]
