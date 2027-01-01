# The conjunction store

A conjunction is assessed again with every new CDM, over days. The
conjunction store keeps each event's history in one SQLite file, so the
next CDM adds to it instead of starting again. It holds the CDMs, the Pc
keepout computed from them and the catalog a screening used. It also
holds manoeuvre plans, computed in the command or by a background worker.
The command line uses it with `--store FILE` (see
[`keepout store`](cli.md#store)). The library uses `keepout.store`.

It needs the `store` extra ([Install](index.md#install)), which adds
[SQLAlchemy](https://www.sqlalchemy.org/) and
[Alembic](https://alembic.sqlalchemy.org/); `keepout-ca[store]` alone is
enough to use the store from Python, `keepout-ca[cli,store]` adds the
command. `import keepout` loads neither, and neither does
`keepout --help`. Without the extra, a command given `--store` prints the
line to install it and exits with status 1.

The store needs SQLite 3.35 or newer, for `UPDATE … RETURNING`, which the
job queue uses. This is the SQLite Python's `sqlite3` module is built
with (`sqlite3.sqlite_version`). With an older one, opening a store is an
error naming its version.

## What it keeps

- **CDMs**, as their original text, KVN or XML, with the file they were
  read from (or `screen`). A CDM is stored once, by its `MESSAGE_ID`. The
  same message given again, in KVN or in XML, is reported as already
  stored. A different message under a stored `MESSAGE_ID` is an error,
  never a silent replacement.
- **Events.** Each CDM joins the stored event it belongs to, or starts a
  new one, by the rule of `keepout assess` and `group_events` (see
  [Events and observations](risk.md#events-and-observations)), applied one
  CDM at a time as they arrive. A CDM that fits two stored events is an
  error naming both, never a silent merge.
- **Pc observations**, one per CDM and per way of computing Pc: the
  method, the covariance policy, the hard-body radius and keepout's
  version. So a new release computes the Pc again. Settings that differ only
  in risk thresholds or target share the same Pc: the risk level, trend and
  action are decided again on every read.
- **Catalogs.** A CDM that `keepout screen --store` issued keeps a
  reference to the catalog it was screened against: each file's name,
  URL, retrieval time and SHA-256.
- **Manoeuvre plans.** A plan is cached on the CDM it was planned from.
  There is one per settings, catalog and keepout version.
  `keepout maneuver --event ID` and [background jobs](#background-jobs)
  both write them. After a newer CDM, the event is planned again.
- **Jobs**: the manoeuvre plans and Pc refreshes queued for a worker, and
  how far each got.

### Event ids

An event's id is the first 12 lowercase hexadecimal characters of the
SHA-256 of its first CDM's `MESSAGE_ID` (the oldest by `CREATION_DATE`),
such as `3befe6f1305d`. The same CDMs give the same id with a store or
without, on any machine. A stored event keeps its id however many CDMs
follow. So a CDM created before the event's first one, stored later, does
not change it, while `assess` on the files alone then names the event
after that older CDM. In the rare case that another stored event already
has the id, the new event takes the next free one. To see the ids again,
run `keepout store add` on the same files: it stores nothing new and
prints the ids row by row.

### The catalog copies

The catalog files themselves are copied beside the store file, in
`<store file>.catalogs/` (`keepout.db.catalogs/` for `keepout.db`), each
named by its SHA-256. A later download that replaces the cached catalog
does not change them, so a stored event is always re-screened against the
catalog it was found with (`keepout maneuver --event ID`, see
[Stored events](cli.md#stored-events)). The store refers to them by paths
relative to its own directory: the store file and its `.catalogs`
directory together are self-contained, and can be moved or copied
elsewhere as a pair. Every `screen --store` against a refreshed catalog
adds a copy of a few MB, and only `keepout store purge` removes them.

## Settings

`keepout store add` and `keepout store rebuild` compute Pc with the
[operator settings](cli.md#settings) of `--settings FILE`; `assess
--store` and `screen --store` cache it with the settings they compute
with.

The CDMs are stored before their Pc is computed. If the Pc fails, e.g.
`assess --store` on a CDM without `HBR`, the CDMs stay stored, and the
same command run again (with `--hbr`) computes their Pc. `keepout store
rebuild` without `hbr_m` in the [settings file](cli.md#settings) (it has
no `--hbr`) skips the CDMs without `HBR`, computes the rest
and says how many it skipped.

## Upgrading

The store's schema is versioned (Alembic migrations shipped with
keepout). A keepout opens only a store at its own schema revision:

- a store made by an older keepout is refused with `... was made by an
  older keepout: run keepout store upgrade`. `keepout store upgrade
  --store FILE` migrates it in one transaction;
- a store made by a newer keepout is refused, and the file is left as it
  is: no downgrade.

Back the store up before upgrading it.

## Deleting old events

`keepout store purge --before TIME --store FILE` deletes the events whose
latest TCA is before `TIME`, with their CDMs, Pc, manoeuvre plans and
jobs, the catalog references no remaining CDM needs and their copies. A
worker computing a job of a purged event drops what it computed. It asks
first, with the number of events, unless given `--yes`. Nothing else
ever deletes from the store.

## Background jobs

Planning an event takes tens of seconds, or minutes with a re-screen or a
slow Pc method. A job leaves that work to a worker: a second process on the
same store. There are two kinds of job:

- **`maneuver`**: the manoeuvre plan of an event. `keepout maneuver --event
  ID --queue` queues it, and so does the [dashboard](dashboard.md#jobs)'s
  planner.
- **`refresh`**: the Pc an event's CDMs lack for the settings. The dashboard
  queues it after an upload and with its **Compute** button.

```bash
keepout maneuver --event 3befe6f1305d --store keepout.db --queue   # Job 1 queued
keepout worker --store keepout.db --until-idle   # or leave it running; Ctrl+C stops it
keepout jobs list --store keepout.db             # succeeded?
keepout maneuver --event 3befe6f1305d --store keepout.db   # the plan, at once
```

Give the last command the same options as the queued one: a plan is cached
for its CDM, its settings and keepout's version.
[`jobs`](cli.md#jobs) runs these commands on the walk-through's store.

### Queueing a job

- A job works on the event as it is when queued. A CDM stored later does not
  change a plan. A plan whose CDM came from a screening is re-screened
  against the store's copy of that catalog.
- Queueing twice does no harm. If the result is cached already, nothing is
  queued. If the same job is queued or running, that job is named instead.
- An event has at most one queued refresh for the same settings. If a new
  CDM arrives, the queued refresh covers it too. If a refresh is already
  running, one more is queued after it.

### Running a worker

`keepout worker --store FILE` takes the oldest queued job, computes it, then
takes the next. It runs until stopped, or until the queue is empty with
`--until-idle`. Its log goes to standard error.

Ctrl+C or SIGTERM stops the worker. Its job goes back to the queue, and the
exit status is 0.

Several workers can share a store: each job is taken by one of them. Each
job runs in a child process of the worker. So in a container, run the worker
under an init process (Docker's `init: true`, or `docker run --init`), which
cleans up the child processes the worker stops.

### How a job ends

`keepout jobs list --store FILE` shows the jobs, the newest first. A job is
`queued`, then `running`, then one of these:

- `succeeded`: its result is cached, as if the command had computed it. If
  both computed it, the first result is kept.
- `failed`: `jobs list` shows the error. The job is not tried again, since
  it would fail the same way. An error that is not keepout's own is shown as
  `internal error`, with the details in the worker's log.
- `cancelled`: by `keepout jobs cancel ID --store FILE` or the dashboard's
  **Cancel**. What a running plan computed is dropped.

Two limits apply:

- A job may compute for 10 minutes. Then it fails with `stopped at the time
  limit of 10 minutes`. A refresh keeps the Pc it has computed by then, and
  the next one computes the rest.
- When a worker dies, its job is queued again after 60 s. The second time,
  the job fails with `the worker stopped twice without an answer`.

The [reference](reference/store.md#keepout.store.worker) explains how
workers hold their jobs.

## Concurrent use and backups

The store uses SQLite's write-ahead log (WAL): readers do not wait for
the writer, and two writers queue, each waiting up to 30 s for the other.
A long Pc computation runs outside any transaction, so it does not hold
the others up. The Pc computed are written every 100 CDMs or every second,
so an interrupted `store rebuild` keeps nearly all it computed. While the
store is in use, the files `keepout.db-wal` and `keepout.db-shm` are beside
`keepout.db`, and the latest writes may be in the `-wal` file only.

So do not copy the store with `cp` while anything uses it: the copy can
miss writes or be inconsistent. Use SQLite's online backup, which is
consistent at any time, and copy the catalogs directory with it:

```bash
sqlite3 keepout.db ".backup backup/keepout.db"
cp -r keepout.db.catalogs backup/
```

Copy the catalogs after the database: a copy of a newer catalog does no
harm, while a missing one makes its events fail to re-screen.

## From Python

This adds the CDMs in `cdms/`, the folder the
[synthetic operator's run](cli.md#a-week-of-a-synthetic-operator) writes
(`keepout screen ... --cdm-dir cdms`), to a store and assesses their events:

```python
from pathlib import Path

from keepout.settings import Settings
from keepout.store import CdmInput, open_store

with open_store("keepout.db") as store:
    report = store.ingest([CdmInput.read(path) for path in Path("cdms").glob("*.kvn")])
    for item in store.assess(report.events, Settings()):
        print(item.event.event_id, item.assessment.decision.action.label)
```

`assess` computes and caches the Pc the store lacks for the settings
(`refresh`), then judges each event from all its stored CDMs. `cache`
keeps Pc computed elsewhere, as `screen --store` does with the Pc of its
screening; the [reference](reference/store.md) has the rest.

`JobQueue(store).submit(event_id, settings)` queues a plan,
`submit_refresh(event_id, settings)` the missing Pc of an event, and
`keepout.store.worker.run_worker(path)` runs a worker, as the commands do
(see the [reference](reference/store.md#keepout.store.worker)).

The dashboard reads the store through methods that compute nothing, so
a page never waits for a Pc; the [reference](reference/store.md) lists
them.
