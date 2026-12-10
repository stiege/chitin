# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13"]
# ///
"""chitin watch: score live captures in real time and group alerts by cause.

Follows /var/lib/chitin/snapshots.jsonl on each host (ssh for remote hosts, a
local tail for this one): the latest rotated file first, then the live file, so
the delta baseline is rebuilt from history on every start. States older than
the start are replayed into the tracker without scoring.

Each new state:
  1. DeltaTracker renders what is new against the host's own normal, with
     every line already owned by an alert group rendered as known.
  2. p = mean p(malicious) over the 4 wordings, temperatures from the eval
     JSON. An unchanged delta is not re-scored.
  3. p >= --threshold: attribute it. Hide whole changed sections, the one that
     lowers p most first, until p < threshold; the changes in those sections
     become a new group (watchdb.py). If p stays high with every change hidden,
     the group holds them all and records p_residual.
  4. From then on the group's lines are known: one PAM rewrite opens one
     group, not an alert every few minutes, and anything new still alerts on
     its own. Later states that still show the lines bump hits/last_seen.
  5. A new group starts `alerts.py triage <id>` in the background: context
     from the package manager, gathered by code, and a verdict proposed by
     Claude. Verdicts are recorded with alerts.py.

--replay HOST=FILE scores a saved capture as if live, into its own db, to
check the grouping against data already scored offline.

Usage:
  uv run tools/augenblick/watch.py                       # live, archlinux + baelor
  uv run tools/augenblick/watch.py --replay baelor=training/augenblick/realhost/baelor.jsonl
"""

import argparse
import datetime as dt
import json
import queue
import socket
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from briefing import with_briefing  # noqa: E402
from build_questions import WORDINGS  # noqa: E402
from delta import DeltaTracker, neutralise, parse_ts  # noqa: E402
from watchdb import CHITIN, WATCH, connect  # noqa: E402

EVAL = CHITIN / "training" / "augenblick" / "eval"
CAPTURE = "/var/lib/chitin/snapshots.jsonl"
# Latest rotated file (if any), then follow the live one from its first line.
# copytruncate rotation at midnight: tail -F notices the truncation and carries on.
FOLLOW = (f"f=$(ls -1 {CAPTURE}-* 2>/dev/null | tail -n 1); "
          f'if [ -n "$f" ]; then cat "$f"; fi; exec tail -n +1 -F {CAPTURE}')
EOF = object()


def log(msg: str) -> None:
    print(f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def follow(host: str, q: queue.Queue) -> None:
    """Feed (host, line) into q forever, reconnecting if ssh or tail exits."""
    me = socket.gethostname()
    cmd = ["bash", "-c", FOLLOW] if host == me else \
        ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", host, FOLLOW]
    seen = None  # timestamp of the last state passed on: a reconnect re-reads history
    while True:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            try:
                ts = json.loads(line)["timestamp"]
            except (json.JSONDecodeError, KeyError) as e:
                log(f"{host}: unreadable capture line ({e}): {line[:120]!r}")
                continue
            if seen is None or ts > seen:
                seen = ts
                q.put((host, line))
        log(f"{host}: follow exited with {p.wait()}; reconnecting in 30 s")
        threading.Event().wait(30)


def replay(host: str, path: Path, q: queue.Queue) -> None:
    with open(path) as f:
        for line in f:
            q.put((host, line))
    q.put((host, EOF))


class Watcher:
    def __init__(self, args):
        from eval_scorer import LogprobScorer, softmax

        ev = json.loads((EVAL / f"{args.name}.json").read_text())
        self.temp = ev["temperatures"]["noul"]
        self.softmax = softmax
        self.scorer = LogprobScorer(args.model, args.batch_size, ev.get("adapter"), args.device)
        self.qs = [{"primitive": "noul", "question": w, "question_key": "malicious"}
                   for w in WORDINGS["malicious"]]
        self.args = args
        self.briefings = {h: Path(f).read_text().strip() for h, f in (b.split("=", 1) for b in args.briefing)}
        self.con = connect(args.db)
        self.trackers: dict[str, DeltaTracker] = {}
        self.t0: dict[str, dt.datetime] = {}
        self.last: dict[str, tuple[str, float]] = {}  # host -> (delta without Time line, p)
        self.scores = open(args.db.with_suffix(".scores.jsonl"), "a")

    # ---------------------------------------------------------------- scoring
    def p_malicious(self, host: str, texts: list[str]) -> list[float]:
        brief = self.briefings.get(host)
        items = [(neutralise(with_briefing(t, brief)), q) for t in texts for q in self.qs]
        logits = self.scorer.logits(items)
        n = len(self.qs)
        return [float(np.mean([self.softmax(z, self.temp)[1] for z in logits[i * n:(i + 1) * n]]))
                for i in range(len(texts))]

    def owned(self, host: str) -> dict[tuple[str, str], int]:
        rows = self.con.execute("SELECT section, key, group_id FROM lines WHERE host=?", (host,))
        return {(r["section"], r["key"]): r["group_id"] for r in rows}

    # ---------------------------------------------------------------- per state
    def step(self, host: str, raw: str) -> None:
        s = json.loads(raw)
        now = parse_ts(s["timestamp"])
        tr = self.trackers.setdefault(host, DeltaTracker(self.args.absorb_hours * 3600))
        t0 = self.t0.setdefault(host, now)
        learning = (now - t0).total_seconds() < self.args.warmup_hours * 3600
        live = now >= self.args.since
        owned = self.owned(host) if live and not learning else {}
        text, counts = tr.step(s, learning=learning, suppress=set(owned))
        if learning or not live:
            return
        self.touch(tr, owned)

        body = text.split("\n", 2)[2]  # without Host/Time: identical deltas aren't re-scored
        if host in self.last and self.last[host][0] == body:
            p = self.last[host][1]
        else:
            n_tok = len(self.scorer.tok.encode(text))
            if n_tok > self.args.max_tokens:
                log(f"{host} {s['timestamp']}: delta is {n_tok} tokens (> --max-tokens "
                    f"{self.args.max_tokens}); not scored")
                self.record(s["timestamp"], host, None, counts, None)
                return
            p = self.p_malicious(host, [text])[0]
            self.last[host] = (body, p)
        gid = None
        if p >= self.args.threshold:
            gid = self.open_group(host, tr, owned, text, p)
        self.record(s["timestamp"], host, p, counts, gid)

    def touch(self, tr: DeltaTracker, owned: dict) -> None:
        """Groups whose lines are still on show: bump hits and last_seen."""
        gids = {owned[(c[0], c[1])] for c in tr.changes if (c[0], c[1]) in owned}
        for g in gids:
            self.con.execute("UPDATE groups SET hits=hits+1, last_seen=? WHERE id=?", (tr.ts, g))
        if gids:
            self.con.commit()

    def open_group(self, host: str, tr: DeltaTracker, owned: dict, text: str, p0: float) -> int:
        new = [c for c in tr.changes if (c[0], c[1]) not in owned]
        hidden, order, p = set(owned), [], p0
        remaining = sorted({c[0] for c in new})
        while p >= self.args.threshold and remaining:
            trial = {sec: hidden | {(c[0], c[1]) for c in new if c[0] == sec} for sec in remaining}
            ps = dict(zip(remaining, self.p_malicious(host, [tr.render(trial[sec])[0] for sec in remaining])))
            best = min(ps, key=ps.get)
            order.append(best)
            remaining.remove(best)
            hidden, p = trial[best], ps[best]
        lines = [c for c in new if c[0] in order]
        cur = self.con.execute(
            "INSERT INTO groups (host, opened, last_seen, p, p_residual, sections, delta) "
            "VALUES (?,?,?,?,?,?,?)", (host, tr.ts, tr.ts, p0, p, json.dumps(order), text))
        gid = cur.lastrowid
        self.con.executemany(
            "INSERT INTO lines (group_id, host, section, key, sign, line) VALUES (?,?,?,?,?,?)",
            [(gid, host, *c) for c in lines])
        self.con.commit()
        log(f"{host} {tr.ts}: group {gid} opened, p {p0:.3f} -> {p:.3f} with "
            f"{', '.join(order) or '(no changes)'} hidden ({len(lines)} lines)")
        if self.args.triage:
            subprocess.Popen(["uv", "run", str(Path(__file__).parent / "alerts.py"),
                              "--db", str(self.args.db), "triage", str(gid)],
                             stdout=subprocess.DEVNULL, start_new_session=True)
        return gid

    def record(self, ts: str, host: str, p, counts: dict, gid) -> None:
        self.scores.write(json.dumps({"timestamp": ts, "host": host, "p_malicious": p,
                                      "novel": counts, "group": gid}) + "\n")
        self.scores.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hosts", nargs="+", default=["archlinux", "baelor"])
    ap.add_argument("--replay", nargs="+", metavar="HOST=FILE",
                    help="score saved captures as if live (no follow, no triage)")
    ap.add_argument("--name", default="v3drh-qwen2.5-3b", help="eval name: adapter and temperatures")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--warmup-hours", type=float, default=12)
    ap.add_argument("--absorb-hours", type=float, default=6)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    ap.add_argument("--briefing", nargs="*", default=[], metavar="HOST=FILE",
                    help="host briefing (briefing.py) rendered above that host's delta; "
                         "for models trained with briefings (v4)")
    ap.add_argument("--db", type=Path, help="default watch/watch.db (live) or watch/replay.db")
    ap.add_argument("--no-triage", dest="triage", action="store_false")
    args = ap.parse_args()

    q: queue.Queue = queue.Queue(maxsize=10000)
    if args.replay:
        args.db = args.db or WATCH / "replay.db"
        args.since = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
        args.triage = False
        sources = [(h, Path(f)) for h, f in (r.split("=", 1) for r in args.replay)]
        if args.db.exists():
            raise SystemExit(f"{args.db} exists: remove it to replay from scratch")
        for h, f in sources:
            threading.Thread(target=replay, args=(h, f, q), daemon=True).start()
    else:
        args.db = args.db or WATCH / "watch.db"
        args.since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=2)
        sources = [(h, None) for h in args.hosts]
        for h, _ in sources:
            threading.Thread(target=follow, args=(h, q), daemon=True).start()

    w = Watcher(args)
    log(f"watching {', '.join(h for h, _ in sources)} with {args.name}, threshold {args.threshold}, db {args.db}")
    open_hosts = len(sources)
    while open_hosts:
        host, raw = q.get()
        if raw is EOF:
            open_hosts -= 1
            continue
        w.step(host, raw)


if __name__ == "__main__":
    main()
