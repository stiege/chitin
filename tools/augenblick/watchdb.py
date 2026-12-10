"""Alert-group store shared by watch.py (writer of groups and lines) and alerts.py (verdicts).

sqlite in WAL mode, so the daemon and the CLI can both open it.

  groups   one row per alert group: what first crossed the threshold, the
           sections that drove it, the delta text the model saw, the context
           gathered at triage, Claude's proposed verdict and the final verdict.
  lines    the changed lines a group owns. watch.py renders every grouped line
           as known from then on, so one change alerts once.
"""

import json
import sqlite3
from pathlib import Path

CHITIN = Path(__file__).resolve().parents[2]
WATCH = CHITIN / "training" / "augenblick" / "watch"

SCHEMA = """
CREATE TABLE IF NOT EXISTS groups (
  id INTEGER PRIMARY KEY,
  host TEXT NOT NULL,
  opened TEXT NOT NULL,          -- capture timestamp of the first alerting state
  last_seen TEXT NOT NULL,       -- latest state still showing any of its lines
  hits INTEGER NOT NULL DEFAULT 1,
  p REAL NOT NULL,               -- p(malicious) of the first alerting state
  p_residual REAL NOT NULL,      -- p with the group's sections hidden
  sections TEXT NOT NULL,        -- JSON list, in attribution order
  delta TEXT NOT NULL,           -- model input of the first alerting state
  status TEXT NOT NULL DEFAULT 'open',   -- open | benign | malicious
  context TEXT,                  -- triage: package ownership and history, gathered by code
  claude TEXT,                   -- triage: JSON {verdict, reason, note} proposed by Claude
  verdict_by TEXT,
  note TEXT,                     -- trusted note recorded with the verdict
  decided TEXT
);
CREATE TABLE IF NOT EXISTS lines (
  group_id INTEGER NOT NULL REFERENCES groups(id),
  host TEXT NOT NULL,
  section TEXT NOT NULL,
  key TEXT NOT NULL,             -- DeltaTracker key: normalised, digits masked
  sign TEXT NOT NULL,
  line TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS lines_host ON lines(host);
"""


def connect(db: Path) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def group_lines(con: sqlite3.Connection, gid: int) -> list[sqlite3.Row]:
    return con.execute("SELECT * FROM lines WHERE group_id=? ORDER BY rowid", (gid,)).fetchall()


def as_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for k in ("sections", "claude"):
        if d.get(k):
            d[k] = json.loads(d[k])
    return d
