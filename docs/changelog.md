# Changelog

Every change to keepout, by version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and keepout follows
[semantic versioning](https://semver.org/) from 1.0.0: what that covers,
and how a name is deprecated before it goes, is in [Stability](stability.md).

`keepout.__version__` gives the version installed.

## [Unreleased]

### Added

- The guide [From your CDMs to a decision](operators.md), for an operator
  who already receives CDMs.
- `load_settings` takes a path as a string too.

### Changed

- The dashboard puts what to act on first: the events list starts with the
  risk, the time until TCA and the latest Pc, and the event and planner
  pages say how far the TCA is. The 3-D geometry is drawn to scale within
  its frame, each page names its browser tab, and the planner gives each
  burn's re-screen a box of its own, its verdict first.
- `keepout maneuver` prints a note shared by the event and its burns once.
- Messages give an encounter's duration in plain digits: `2515 s`, not
  `2.51e+03 s`.
- Faster: reading a CDM (by over a third), refreshing a whole store (each
  CDM is parsed once), planning manoeuvres, and re-screening a burn against
  objects that fly along. A plan's Pc may differ from the seventh digit on.
- keepout says what it runs on: Linux and macOS, and Windows through WSL
  ([Supported systems](stability.md#supported-systems)). Its untested code for
  Windows is gone.
- The API reference shows types in the signatures.

### Fixed

- `keepout maneuver --burn-before --dv` prints the burn's own notes, which
  only `--json` gave.
- The README's links and images work on PyPI.
- A worker's log says what was wrong with a job's result of another type.

## [1.0.1] - 2026-12-01

### Added

- keepout is on PyPI as `keepout-ca` (another project holds `keepout`):
  `pip install "keepout-ca[cli,store]"`. The package and the command are
  still `keepout`; the install hints name the new distribution.
- Python 3.14 is supported and tested.

### Changed

- `--workers 0` is refused with keepout's own message, "must be at least 1,
  got 0", whatever Click's version.

### Fixed

- A download refused with an HTTP error closes the server's answer instead
  of leaving it to the garbage collector.

## [1.0.0] - 2026-11-27

The first release. Everything is new in it; the development versions before
it were never released, so their changes are not listed. A store made by a
development version is migrated with `keepout store upgrade`
([Upgrading](store.md#upgrading)).

### Added

- **Conjunction data messages.** CDM reading and writing (CCSDS 508.0-B-1
  and TraCSS CDM 2.0, KVN and XML), covariance checks and repairs, frames
  and the encounter plane ([Working with CDMs](cdm.md)).
- **Probability of collision.** 2-D Pc (Foster, Elrod), 3-D Pc (Hall
  3D-Nc), Monte Carlo with a confidence interval, and maximum Pc (Frisbee,
  dilution, Alfano), each validated against NASA CARA's reference cases
  ([2-D](pc-2d.md), [3-D, Monte Carlo and maximum Pc](pc-3d.md),
  [validation](validation.md)).
- **Risk assessment** of conjunction events: risk levels, trend and the
  recommended action at a decision point ([Risk assessment](risk.md)),
  shown on ESA's Kelvins data ([report](risk-kelvins.md)).
- **Screening.** Element sets (OMM, CelesTrak CSV and JSON, TLE), batched
  SGP4 and screening against a catalog, compared with CelesTrak's SOCRATES
  ([Screening](screening.md)); clients for CelesTrak and Space-Track.org
  within their published limits ([Space-Track data](spacetrack.md)).
- **Synthetic operator.** CDMs for a fleet from public GP data with an
  assumed covariance model ([Synthetic operator](synthetic.md),
  [Assumptions](assumptions.md)).
- **Manoeuvre planning.** Along-track burns over a grid of size and time,
  with a Cowell propagator, and the re-screen of a planned burn against the
  catalog ([Manoeuvre planning](maneuver.md)).
- **Command line.** `keepout fetch`, `screen`, `assess`, `maneuver`,
  `validate`, `store`, `jobs`, `worker` and `dashboard`, with `--json`
  output ([Command line](cli.md), [JSON output](cli-json.md)).
- **Conjunction store** with stable event ids, background jobs and a worker
  ([The conjunction store](store.md)).
- **Dashboard.** Events, Pc trends, the manoeuvre planner and CDM uploads
  on a local store ([The dashboard](dashboard.md)); `docker compose up`
  runs it with a worker on a demo store ([Deployment](deployment.md)).
- **Case study.** The Iridium 33 – Cosmos 2251 collision of 2009 on the
  element sets public then: screening, synthetic CDMs, Pc, decision, rank,
  manoeuvre and re-screen ([case study](case-study-iridium-cosmos.md)), and
  its dashboard (`docker compose --profile iridium up`).

[Unreleased]: https://github.com/Kyrtap1309/keepout/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/Kyrtap1309/keepout/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Kyrtap1309/keepout/releases/tag/v1.0.0
