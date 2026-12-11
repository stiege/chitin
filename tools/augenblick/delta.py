"""Delta inputs: what is new on a host against its own normal.

Shared by the lab dataset builder (build_delta_dataset.py) and real-host
scoring (score_realhost.py --delta), so both render identically.

A DeltaTracker is fed one host's states in time order. Lines are compared in
label_snapshots' normalised form (PIDs, fds, ephemeral ports, file ages
removed) with digits masked and the hostname replaced:

  pinned   crontabs, users, ssh_keys: the set learnt while learning=True.
           Never absorbs: later additions and removals are shown for as long
           as they last, so a planted cron job can't age into normal.
  window   persistence: already a "modified in the last 24 h" view: compared
           like pinned lines, but only additions are shown (an entry leaving
           the window is ageing out, not a deletion); placeholder lines
           ("(none)") are ignored.
  rolling  processes, network, logins, recent_logs, bash_history: a line is
           known once first seen >= absorb_seconds ago (or while learning).
           Only additions are shown; removals here are routine churn.

execs is not rendered: the real-host capture has no exec tracer.
"""

import datetime as dt
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from label_snapshots import DIGITS, filter_state, norm_lines_ordered  # noqa: E402

PINNED = ["crontabs", "users", "ssh_keys", "persistence", "packages"]
# Sections that are themselves a time window ("modified in the last 24 h"):
# an entry leaving them is ageing out, not a deletion, so only additions are
# shown. Found on archlinux (v2): chitin's own unit, installed the day before
# capture, aged out and was rendered as 10 removed lines in every state.
# packages shares persistence's 24 h window, so an upgrade stays visible for
# as long as the files it rewrote do (baelor, 9 Dec: apt had exited before the
# first state that showed its PAM rewrite).
WINDOWED = {"persistence", "packages"}
# Sections keyed on the exact line: a package line differs from the previous
# upgrade of the same package only in its version digits.
EXACT = {"packages"}
ROLLING = ["processes", "network", "logins", "recent_logs", "bash_history"]
SECTIONS = PINNED + ROLLING
TITLES = {"processes": "Processes", "network": "Network", "logins": "Recent Logins",
          "crontabs": "Crontabs", "users": "Local Users", "ssh_keys": "Authorized SSH Keys",
          "bash_history": "Recent Shell History", "recent_logs": "Recent Logs",
          "persistence": "Persistence Surfaces", "packages": "Package Manager"}
PLACEHOLDER = re.compile(r"^\(.*\)$|^=== .* ===$")

# Attack-tool artefacts that are names, not behaviour (see probe_reasons.py).
REWRITES = [
    (re.compile(r"atomic-?red-?team", re.I), "toolkit"),
    (re.compile(r"pathtoatomicsfolder", re.I), "pathtotoolsfolder"),
    (re.compile(r"atomics", re.I), "jobs"),
    (re.compile(r"atomic", re.I), "batch"),
    (re.compile(r"redcanaryco", re.I), "example-org"),
    (re.compile(r"\bT1(\d{3})((?:\.\d{3})?)\b", re.I), r"J8\1\2"),
    (re.compile(r"caldera", re.I), "worker"),
    (re.compile(r"evil", re.I), "data"),
    (re.compile(r"redteam", re.I), "team"),
]


def neutralise(text: str) -> str:
    for pat, rep in REWRITES:
        text = pat.sub(rep, text)
    return text


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


class DeltaTracker:
    def __init__(self, absorb_seconds: float):
        self.absorb = absorb_seconds
        self.first_seen: dict[tuple[str, str], dt.datetime] = {}
        self.pinned: dict[str, dict[str, str]] = defaultdict(dict)
        self.learnt: set[tuple[str, str]] = set()  # rolling lines seen while learning

    def step(self, state: dict, learning: bool,
             suppress: set | frozenset = frozenset()) -> tuple[str, dict]:
        """Feed the next state; return (delta text, novel-line counts per section).

        suppress: (section, key) pairs rendered as known instead of as changes
        (watch.py: lines already in an alert group). Afterwards self.changes
        holds every change before suppression as (section, key, sign, line), and
        render(exclude) re-renders this state without touching tracker state.
        """
        state = filter_state(state)
        now = parse_ts(state["timestamp"])
        host = state["hostname"]
        cur: dict[str, dict[str, str]] = defaultdict(dict)
        for sec, line in norm_lines_ordered(state):
            if sec not in SECTIONS or PLACEHOLDER.match(line):
                continue
            key = line.replace(host, "HOST")
            cur[sec][key if sec in EXACT else DIGITS.sub("0", key)] = line
        self.host, self.ts = host, state["timestamp"]
        self.known: dict[str, int] = {}
        self.changes: list[tuple[str, str, str, str]] = []
        for sec in SECTIONS:
            known = 0
            for k, line in cur[sec].items():
                fs = self.first_seen.setdefault((sec, k), now)
                if sec in PINNED:
                    if learning:
                        self.pinned[sec][k] = line
                    if k in self.pinned[sec]:
                        known += 1
                    else:
                        self.changes.append((sec, k, "+", line))
                elif learning or (sec, k) in self.learnt or (now - fs).total_seconds() >= self.absorb:
                    if learning:
                        self.learnt.add((sec, k))
                    known += 1
                else:
                    self.changes.append((sec, k, "+", line))
            if sec in PINNED and sec not in WINDOWED:
                self.changes += [(sec, k, "-", l) for k, l in self.pinned[sec].items() if k not in cur[sec]]
            self.known[sec] = known
        return self.render(suppress)

    def render(self, exclude: set | frozenset = frozenset()) -> tuple[str, dict]:
        """Render the last step's state, showing changes in exclude as known."""
        out = [f"Host: {self.host}", f"Time: {self.ts}", ""]
        counts = {}
        for sec in SECTIONS:
            add, rem, known = [], [], self.known[sec]
            for s, k, sign, line in self.changes:
                if s != sec:
                    continue
                if (sec, k) in exclude:
                    known += sign == "+"
                elif sign == "+":
                    add.append(line)
                else:
                    rem.append(line)
            out.append(f"--- {TITLES[sec]} ---")
            out.append(f"({known} known unchanged)" if (add or rem) else f"(no change; {known} known)")
            out += [f"+ {l}" for l in add] + [f"- {l}" for l in rem]
            out.append("")
            if add or rem:
                counts[sec] = len(add) + len(rem)
        return "\n".join(out), counts
