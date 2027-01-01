# keepout

keepout assesses spacecraft conjunctions in Python and on the command line.
Give it your Conjunction Data Messages (CDMs): it computes each probability
of collision (Pc), follows the trend and says what to do. It also screens a
fleet against the public catalog and plans collision-avoidance manoeuvres.

!!! note "Stable"
    Since 1.0.0 the Python API, the command line, its JSON output and the
    store's schema follow semantic versioning ([Stability](stability.md)).

## Quickstart

Install keepout with its command line (Python 3.11 or later, on Linux or
macOS; on Windows, use WSL):

```bash
pip install "keepout-ca[cli,store]"
```

Assess a CDM of your own, here with a combined hard-body radius of 20 m:

```bash
keepout assess your.cdm --hbr 20
```

It prints the event's Pc, its risk level and the action to take. It ends
with exit status 3 when the event needs a manoeuvre. [From your CDMs to a
decision](operators.md) goes on from here.

No CDM at hand? Use the repository's sample,
[`tests/cdm/data/tracss_v2.kvn`](https://github.com/Kyrtap1309/keepout/blob/main/tests/cdm/data/tracss_v2.kvn):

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

The same from Python:

```python
import keepout.cdm
from keepout import ConjunctionEvent, assess

cdms = [keepout.cdm.load("tests/cdm/data/tracss_v2.kvn")]  # every CDM of one event
event = ConjunctionEvent.from_cdms(cdms)
assessment = assess(event.observations(combined_hard_body_radius=20.0))  # [m]
print(f"{event.event_id}: {assessment.decision.action.label}")
for reason in assessment.decision.reasons:
    print("-", reason)
```

```text
5ede3a14c345: maneuver
- latest Pc 4.50e-02 is red, 0.84 d before TCA
- trend undetermined
- within the decision point (2.00 d before TCA)
- diagnostic: states are 300 m from closest approach along the relative velocity; 2-D Pc uses the straight-line closest approach
```

## Where to start

- **You receive CDMs?** [From your CDMs to a decision](operators.md).
- **New to conjunction assessment?** [Concepts](concepts.md) explains the
  workflow and every term (Pc, TCA, HBR, CDM, ...) on one page.
- **Only public data?** [Screening](screening.md), then the
  [synthetic operator](synthetic.md), which makes CDMs from it with assumed
  covariances.
- **Prefer a terminal?** [Command line](cli.md) walks through a week of a
  synthetic operator.
- **Prefer a browser?** [The dashboard](dashboard.md) shows events, trends
  and manoeuvre plans. `docker compose up` starts it with demo data
  ([Deployment](deployment.md)).
- **Writing Python?** [Working with CDMs](cdm.md), then
  [2-D Pc](pc-2d.md) and [3-D, Monte Carlo and maximum Pc](pc-3d.md),
  [Risk assessment](risk.md) and [Manoeuvre planning](maneuver.md).
- **Stuck?** [FAQ and troubleshooting](faq.md).

## Install

keepout is on PyPI as `keepout-ca`. It installs the `keepout` package and
command (`pip install keepout` installs another project). It needs Python
3.11 or later. The extras add optional parts; without them you get the
library only:

| Extra | Adds | Needed for |
|---|---|---|
| `cli` | Typer and Rich | the `keepout` command |
| `store` | SQLAlchemy and Alembic | the [conjunction store](store.md): `--store`, `keepout store`, `keepout jobs`, `keepout worker` |
| `dashboard` | Streamlit and Plotly, and the `store` extra | the [dashboard](dashboard.md): `keepout dashboard` |
| `validation` | openpyxl and xlrd | `keepout validate` and the [validation report](validation.md): reading CARA's spreadsheets |

Give several extras as `keepout-ca[cli,store]`.

### From a clone

The examples on the other pages read files committed to the repository:
sample CDMs, a fleet file and frozen catalogs. To run them as written, work
in a clone. It needs [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/Kyrtap1309/keepout && cd keepout
uv sync --all-extras
uv run keepout assess tests/cdm/data/tracss_v2.kvn --hbr 20
```

`uv sync` installs keepout and the locked versions of its dependencies into
the clone's `.venv`. `uv run` runs a command there.

## Validation

Every Pc algorithm in keepout is implemented from the published literature
and validated against the public test cases of the
[NASA CARA Analysis Tools](https://github.com/nasa/CARA_Analysis_Tools).
keepout is not affiliated with NASA. CARA files are downloaded on demand
from a pinned commit and verified by SHA-256. They are never redistributed
with keepout.

- The [validation report](validation.md) compares every Pc method with
  every applicable CARA case.
- The [Monte Carlo validation report](validation-monte-carlo.md), checked
  nightly, compares keepout's Monte Carlo with CARA's.
- [Screening against SOCRATES](screening-socrates.md) compares `screen`
  with CelesTrak's SOCRATES.

## Citing keepout

keepout has no paper yet. Cite the repository, with the version
(`keepout.__version__`) or the commit you used:

> Niczke, P. *keepout: spacecraft conjunction assessment in Python*,
> version 1.0.1, 2026. <https://github.com/Kyrtap1309/keepout>

Cite the data as well, as below.

## Data and licences

keepout is under the MIT licence. The third-party data committed for its
tests is not covered by it:

- **GP data.** USSPACECOM/18 SDS via Space-Track.org. The frozen public
  catalog in `tests/screening/data/` was retrieved from CelesTrak
  (celestrak.org) on 2026-10-06. The frozen full catalog in
  `tests/screening/spacetrack-data/` was retrieved from Space-Track.org on
  2026-10-15. The excerpt of Space-Track.org's 2009 bulk TLE file in
  `tests/case_study/data/iridium-cosmos/` is the case study's. See their
  `NOTICE` files.
- **Kelvins data.** ESA, *Collision Avoidance Challenge dataset*, Zenodo,
  2021, [doi:10.5281/zenodo.4463683](https://doi.org/10.5281/zenodo.4463683);
  © ESA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
  excerpt in `tests/sources/data/` has its own `README.md`.
- **CARA test CDMs.** NASA CARA Analysis Tools (NASA Open Source
  Agreement), downloaded on demand. Only numbers derived from them and the
  manoeuvre report's figure are committed.

Development commands (tests, reports, linting) are in
[`CONTRIBUTING.md`](https://github.com/Kyrtap1309/keepout/blob/main/CONTRIBUTING.md).
