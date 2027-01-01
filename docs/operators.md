# From your CDMs to a decision

This page is for a satellite operator who already receives Conjunction Data
Messages (CDMs). It goes from the files you get to a decision: ignore the
event, watch it, or plan a manoeuvre. You need a terminal, no Python. New
terms are explained in [Concepts](concepts.md).

## 1. Get your CDMs

A conjunction assessment service sends CDMs to the operator of each
satellite: 18 SDS under an SSA sharing agreement, or TraCSS. Save each
delivery in one folder, here `cdms/`. keepout reads KVN and XML, CDM 1.0 and
2.0, gzipped or not.

Space-Track's *public* CDMs are summaries without states or covariances.
keepout cannot compute a Pc from them
([Public CDMs](spacetrack.md#public-cdms)).

## 2. Install keepout and write your settings

```bash
pip install "keepout-ca[cli,store,dashboard]"
```

Put your settings in `settings.toml`:

```toml
[pc]
hbr_m = 20.0          # both objects' radii added [m]

[risk]
green_below = 1e-7    # below: ignore
red_from = 1e-4       # from here: act

[maneuver]
target_pc = 1e-5      # what a burn must bring the Pc below
```

`hbr_m` is the combined hard-body radius: the radius of your satellite plus
that of the other object. It replaces the radii in the CDMs. Leave it out
if your CDMs give `HBR` for both objects. The other values are keepout's
defaults. [Settings](cli.md#settings) lists every key.

## 3. Add every delivery to a store

```bash
keepout store add cdms/*.kvn --settings settings.toml --store keepout.db
```

Run the same command after each delivery. A CDM already stored is not added
again. CDMs of the same encounter become one event, so keepout can follow
its trend.

This is the output for the repository's sample event,
`tests/cdm/data/event/`, after its third CDM:

```text
Conjunction events
Event         TCA (UTC)         Objects        Miss (m)  CDMs        Pc  Level  Action
────────────────────────────────────────────────────────────────────────────────────────
4f4ae3491c9e  2025-06-02 08:15  12345 / 30337       316     3  4.50e-02  red    maneuver
1 event in the store for the 3 CDMs read: 1 maneuver.
1 CDM added to keepout.db (2 already stored), 0 new events.
4f4ae3491c9e: maneuver (latest Pc 4.50e-02 is red, 0.84 d before TCA; trend rising (+0.90 decades per day); within the decision point (2.00 d before TCA))
  diagnostic: states are 300 m from closest approach along the relative velocity; 2-D Pc uses the straight-line closest approach
At least one event needs a maneuver (exit status 3).
```

## 4. Read the table

Each row is one event. **Pc** is the probability of collision of its latest
CDM, **Level** compares it with your thresholds, and **Action** says what to
do:

| Action | What to do |
|---|---|
| `ignore` | Nothing. |
| `monitor` | Wait for the next CDM. |
| `prepare maneuver` | The Pc is red, but more than 2 days remain. Plan a burn and wait for the next CDM. |
| `maneuver` | The Pc is red and at most 2 days remain. Decide now. |

The lines under the table give the reasons. A `diagnostic` is a doubt about
the Pc itself: read it before you trust the number. [Risk
assessment](risk.md) has the exact rules.

The command ends with exit status 3 when at least one event needs a
manoeuvre now, so a scheduled script can send you an alert. `prepare
maneuver` alone does not give status 3. [JSON output](cli-json.md) is there
for scripts that need more.

## 5. Plan a manoeuvre

```bash
keepout maneuver --event 4f4ae3491c9e --settings settings.toml --store keepout.db
```

```text
Event 4f4ae3491c9e: 12345 / 30337, TCA 2025-06-02 08:15 UTC, target Pc 1.00e-05.
Burns of the primary
Option      Before TCA (h)  Δv (m/s)        Pc  Range (m)  Method  Target
─────────────────────────────────────────────────────────────────────────
no burn                  -         -  4.50e-02        316  hall3d  missed
prograde              18.9  +0.00398  9.63e-06        583  hall3d  met
retrograde            17.1  -0.00631  8.46e-06        580  hall3d  met
```

It takes tens of seconds and shows the smallest burn each way that meets
your target. Notes follow the table. Add `--burn-before 12 --dv 0.01` to
check one burn of your own.

A burn can also bring your satellite close to something else. Add
`--source celestrak` to screen each burn against the public catalog
([Re-screen](maneuver.md#re-screen)).

## 6. Look at it in the browser

```bash
keepout worker --store keepout.db                              # in a second terminal
keepout dashboard --store keepout.db --settings settings.toml  # http://127.0.0.1:8501
```

[The dashboard](dashboard.md) shows the events to come, the Pc trend of each
and its manoeuvre plan. It also takes new CDM files. It has no login, so
keep it on your own machine.

## What keepout does not do

- It does not replace your conjunction assessment service. Before a burn,
  send the planned orbit to the service and have it screened.
- It does not determine orbits. A Pc is only as good as the covariances in
  the CDM.
- It does not check what your satellite can do: power, attitude, thruster
  limits or ground contacts.
- Its risk rules are simple and open, not an operational standard. Do not
  decide on a real satellite with keepout alone.
