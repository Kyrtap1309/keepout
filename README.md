# keepout

keepout assesses spacecraft conjunctions. It is for small satellite teams
without their own flight dynamics group: give it your Conjunction Data
Messages (CDMs) and it computes the probability of collision (Pc), follows
the trend and says what to do. It also screens a fleet against the public
catalog and plans avoidance manoeuvres. Use it as a Python library, a
command line or a dashboard.

> **Status:** 1.0. The Python API, the command line, its JSON output and the
> store's schema follow semantic versioning ([Stability](https://kyrtap1309.github.io/keepout/stability/)).
> keepout is not an operational service: do not decide on a real satellite
> with it alone.

## Install

keepout needs Python 3.11 or later, on Linux or macOS (on Windows, use WSL).
It is on PyPI as `keepout-ca`; it installs the `keepout` package and command
(`pip install keepout` installs another project):

```bash
pip install "keepout-ca[cli,store]"
```

[Install](https://kyrtap1309.github.io/keepout/#install) lists the extras: `cli`, `store`, `dashboard` and
`validation`.

## Assess a CDM

```bash
keepout assess your.cdm --hbr 20   # the combined hard-body radius [m]
```

For the repository's
[sample CDM](https://github.com/Kyrtap1309/keepout/blob/main/tests/cdm/data/tracss_v2.kvn) it prints:

```text
Conjunction events
Event         TCA (UTC)         Objects        Miss (m)  CDMs        Pc  Level  Action
────────────────────────────────────────────────────────────────────────────────────────
5ede3a14c345  2025-06-02 08:15  12345 / 30337       412     1  4.50e-02  red    maneuver
1 event from 1 CDM: 1 maneuver.
5ede3a14c345: maneuver (latest Pc 4.50e-02 is red, 0.84 d before TCA; trend undetermined; within the decision point (2.00 d before TCA))
  diagnostic: states are 300 m from closest approach along the relative velocity; 2-D Pc uses the straight-line closest approach
At least one event needs a maneuver (exit status 3).
```

[From your CDMs to a decision](https://kyrtap1309.github.io/keepout/operators/) is the next step: keep every
CDM in a store, follow each event's trend and plan a burn.

The same Pc from Python:

```python
import keepout.cdm
from keepout import compute_pc

# Any CDM 1.0 or 2.0, KVN or XML, works.
cdm = keepout.cdm.load("tests/cdm/data/tracss_v2.kvn")
conjunction = cdm.conjunction(combined_hard_body_radius=20.0)  # [m]
result = compute_pc(conjunction)  # picks Foster, Hall 3D-Nc or a maximum Pc
print(result.method, f"{result.value:.2e}")
```

```text
hall3d 4.50e-02
```

## Dashboard

Events, Pc trends and the manoeuvre planner in the browser. From a clone,
with Docker: `docker compose up`, then http://127.0.0.1:8501
([Deployment](https://kyrtap1309.github.io/keepout/deployment/)).

![The dashboard: events list, manoeuvre planner, a CDM uploaded and the event's Pc trend rising to red](https://raw.githubusercontent.com/Kyrtap1309/keepout/main/docs/img/dashboard/dashboard.gif)

## Validated against NASA CARA

Every Pc method is implemented from the published literature and checked
against every applicable test case of the
[NASA CARA Analysis Tools](https://github.com/nasa/CARA_Analysis_Tools)
([full report](https://kyrtap1309.github.io/keepout/validation/)). keepout is not affiliated with NASA. CARA
files are downloaded on demand and never redistributed.

<!-- validation-summary:start -->
| Suite | Method | Cases passed | Worst relative error |
|---|---|---|---|
| Alfano (2009) | foster | 11 / 11 | 8.9e-08 |
| Alfano (2009) | elrod | 11 / 11 | 8.9e-08 |
| Alfano (2009), 3-D | hall3d | 12 / 12 | 5.5e-04 |
| CARA Pc method test set | foster | 53 / 53 | 2.7e-08 |
| CARA Pc method test set | elrod | 53 / 53 | 2.7e-08 |
| CARA Pc method test set, 3-D | hall3d | 53 / 53 | 2.1e-03 |
| CARA unit tests | foster | 3 / 3 | 3.7e-08 |
| CARA unit tests | elrod | 3 / 3 | 3.7e-08 |
| CARA unit tests | hall3d | 2 / 2 | 7.1e-04 |
| CARA unit tests, maximum Pc | frisbee | 2 / 2 | - |
| CARA unit tests, maximum Pc | dilution | 4 / 4 | 1.0e-03 |
<!-- validation-summary:end -->

## Documentation

- [Getting started](https://kyrtap1309.github.io/keepout/) and [Concepts](https://kyrtap1309.github.io/keepout/concepts/), which explains the
  workflow and every term.
- [Command line](https://kyrtap1309.github.io/keepout/cli/) and [the dashboard](https://kyrtap1309.github.io/keepout/dashboard/).
- [Working with CDMs in Python](https://kyrtap1309.github.io/keepout/cdm/) and the
  [API reference](https://kyrtap1309.github.io/keepout/reference/).
- [Screening](https://kyrtap1309.github.io/keepout/screening/) and [manoeuvre planning](https://kyrtap1309.github.io/keepout/maneuver/).
- [Reports](https://kyrtap1309.github.io/keepout/reports/): keepout on public data, such as the
  [Iridium 33 and Cosmos 2251 collision](https://kyrtap1309.github.io/keepout/case-study-iridium-cosmos/).
- [Contributing](https://github.com/Kyrtap1309/keepout/blob/main/CONTRIBUTING.md): development, tests and checks.

## Licence

MIT ([`LICENSE`](https://github.com/Kyrtap1309/keepout/blob/main/LICENSE)). The third-party data committed for tests is
not covered:

- the CelesTrak data in [`tests/screening/data/`](https://github.com/Kyrtap1309/keepout/tree/main/tests/screening/data)
  (GP data: USSPACECOM/18 SDS via Space-Track.org, retrieved from CelesTrak
  on 2026-10-06; see its `NOTICE`);
- the Space-Track data in
  [`tests/screening/spacetrack-data/`](https://github.com/Kyrtap1309/keepout/tree/main/tests/screening/spacetrack-data)
  (retrieved from Space-Track.org on 2026-10-15; see its `NOTICE`);
- the Space-Track data in
  [`tests/case_study/data/iridium-cosmos/`](https://github.com/Kyrtap1309/keepout/tree/main/tests/case_study/data/iridium-cosmos)
  (from Space-Track.org's 2009 bulk TLE file; see its `NOTICE`);
- the Kelvins excerpt in [`tests/sources/data/`](https://github.com/Kyrtap1309/keepout/tree/main/tests/sources/data) (see
  its `README.md`).

[Data and licences](https://kyrtap1309.github.io/keepout/#data-and-licences) gives the data's sources, and
[Citing keepout](https://kyrtap1309.github.io/keepout/#citing-keepout) how to cite keepout.
