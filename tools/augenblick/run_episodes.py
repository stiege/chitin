# /// script
# requires-python = ">=3.11"
# dependencies = ["requests"]
# ///
"""Run Caldera episodes and capture Chitin snapshots for AUGENBLICK.

Each episode:
  1. fresh target container (random OS, realistic hostname) on the internal
     lab network, with its own sandcat group so parallel episodes never share
     an operation;
  2. a `chitin snapshot` sidecar sharing the target's PID and network
     namespaces, writing SystemState JSON every --interval-ms;
  3. --baseline-secs of quiet state, then an operation built from sampled
     abilities (kind attack, benign or mixed), then --tail-secs after it ends;
  4. the operation (chain with per-link status and timestamps) and report are
     saved next to the snapshots, and everything is torn down.

Labels are not assigned here: label_snapshots.py derives them from evidence
in the snapshots plus the chain. Episode failures are written to the episode
dir as error.json and counted in the run summary; the run aborts if more than
--max-fail-rate of episodes fail.

Usage:
  uv run tools/augenblick/run_episodes.py --episodes 40 --workers 4
"""

import argparse
import datetime as dt
import json
import random
import string
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

CHITIN = Path(__file__).resolve().parents[2]
CALDERA_DIR = CHITIN / "infra" / "caldera"
POOL = CHITIN / "training" / "augenblick" / "ability-pool.json"
EPISODES_ROOT = CHITIN / "training" / "augenblick" / "episodes"

CALDERA = "http://localhost:8888"
KEY = {"KEY": "chitin-red-api-key"}
LAB_NETWORK = "caldera_caldera-lab"
EXEC_LOG_DIR = CALDERA_DIR / "exec-log"
TRACER = "chitin-exec-tracer"

OS_IMAGES = {
    "ubuntu": ("chitin-target-ubuntu:latest", "entrypoint-apt.sh", "bash"),
    "debian": ("chitin-target-debian:latest", "entrypoint-apt.sh", "bash"),
    "alpine": ("chitin-target-alpine:latest", "entrypoint-apk.sh", "sh"),
}
ROLES = ["web", "db", "api", "app", "cache", "worker", "bastion", "ci", "mail", "mon", "files", "vpn"]
ENVS = ["prod", "stg", "dev", "int"]
# idle: no operation at all. Quiet benign state, and the background churn the
# labeller must not attribute to abilities.
KINDS = [("attack", 0.45), ("benign", 0.25), ("mixed", 0.2), ("idle", 0.1)]
IDLE_SECS = 60


class EpisodeError(RuntimeError):
    pass


def caldera(method: str, path: str, **kw) -> requests.Response:
    r = requests.request(method, f"{CALDERA}{path}", headers=KEY, timeout=30, **kw)
    if r.status_code >= 400:
        raise EpisodeError(f"caldera {method} {path} -> {r.status_code}: {r.text[:300]}")
    return r


def docker(*args: str) -> str:
    p = subprocess.run(["docker", *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise EpisodeError(f"docker {' '.join(args[:3])}... failed: {p.stderr.strip()[:300]}")
    return p.stdout.strip()


def sample_plan(rng: random.Random, pool: dict, attack_range: tuple[int, int]) -> tuple[str, list[dict]]:
    kind = rng.choices([k for k, _ in KINDS], weights=[w for _, w in KINDS])[0]
    by_tactic: dict[str, list[dict]] = {}
    for a in pool["attack"]:
        if a.get("weight", 1.0) <= 0:  # never succeeded in earlier runs
            continue
        for t in a["tactics"]:
            by_tactic.setdefault(t, []).append(a)
    tactics = sorted(by_tactic)

    def attacks(n: int) -> list[dict]:
        chosen: dict[str, dict] = {}
        while len(chosen) < n:
            options = by_tactic[rng.choice(tactics)]  # tactic-balanced
            a = rng.choices(options, weights=[o.get("weight", 1.0) for o in options])[0]
            chosen[a["ability_id"]] = a
        return list(chosen.values())

    if kind == "attack":
        plan = attacks(rng.randint(*attack_range))
    elif kind == "benign":
        plan = rng.sample(pool["benign"], rng.randint(2, 5))
    elif kind == "idle":
        plan = []
    else:
        plan = attacks(rng.randint(2, 4)) + rng.sample(pool["benign"], rng.randint(1, 3))
        rng.shuffle(plan)
    return kind, plan


def run_episode(eid: str, out: Path, plan_kind: str, plan: list[dict], os_name: str,
                hostname: str, args: argparse.Namespace) -> dict:
    image, entry, shell = OS_IMAGES[os_name]
    group = "aug" + eid.replace("-", "")
    target, snap = f"aug-{eid}", f"aug-{eid}-snap"
    out.mkdir(parents=True)
    meta = {
        "episode_id": eid, "kind": plan_kind, "os": os_name, "hostname": hostname,
        "group": group, "interval_ms": args.interval_ms,
        "planned": [{k: a[k] for k in ("ability_id", "name", "technique_id", "tactics")} for a in plan],
    }
    op_id = adv_id = paw = None
    try:
        docker("run", "-d", "--name", target, "--hostname", hostname,
               "--network", LAB_NETWORK, "-e", f"SANDCAT_GROUP={group}",
               "--cpus", "1", "--memory", "768m", "--pids-limit", "1024",
               "-v", f"{CALDERA_DIR}/payloads/sandcat.go-linux:/tmp/sandcat:ro",
               "-v", f"{CALDERA_DIR}/{entry}:/entrypoint.sh:ro",
               image, shell, "/entrypoint.sh")
        exec_args = []
        if args.exec_log:
            exec_args = ["-v", f"{EXEC_LOG_DIR}:/var/log/chitin:ro",
                         "-e", "CHITIN_EXEC_LOG=/var/log/chitin/execs.tsv"]
        docker("run", "-d", "--name", snap, "--gpus", "all",
               "--pid", f"container:{target}", "--network", f"container:{target}",
               "--cap-add", "SYS_PTRACE", "-v", f"{out}:/out", *exec_args,
               "--entrypoint", "/chitin/chitin", args.sidecar_image,
               "snapshot", "/out/snapshots.jsonl", str(args.interval_ms), hostname)

        deadline = time.time() + 90
        while paw is None:
            agents = [a for a in caldera("GET", "/api/v2/agents").json() if a.get("group") == group]
            if agents:
                paw = agents[0]["paw"]
            elif time.time() > deadline:
                raise EpisodeError("sandcat did not register within 90s")
            else:
                time.sleep(2)
        meta["paw"] = paw
        meta["baseline_start"] = dt.datetime.now(dt.timezone.utc).isoformat()
        time.sleep(args.baseline_secs)

        if not plan:  # idle episode
            meta["operation_start"] = dt.datetime.now(dt.timezone.utc).isoformat()
            time.sleep(IDLE_SECS)
            meta["operation_end"] = dt.datetime.now(dt.timezone.utc).isoformat()
            time.sleep(args.tail_secs)
            meta["status"] = "ok"
            return meta

        adv = caldera("PUT", "/api/rest", json={
            "index": "adversaries", "name": f"aug-{eid}", "description": f"AUGENBLICK {plan_kind}",
            "atomic_ordering": [{"ability_id": a["ability_id"]} for a in plan],
        }).json()[0]
        adv_id = adv["adversary_id"]
        op = caldera("PUT", "/api/rest", json={
            "index": "operations", "name": f"aug-{eid}", "adversary_id": adv_id,
            "group": group, "planner": "atomic", "auto_close": True, "jitter": args.jitter,
        }).json()[0]
        op_id = op["id"]
        meta["operation_id"] = op_id
        meta["operation_start"] = dt.datetime.now(dt.timezone.utc).isoformat()

        deadline = time.time() + 60 + 75 * len(plan)
        while True:
            state = caldera("GET", f"/api/v2/operations/{op_id}").json()
            members = sorted(h["paw"] for h in state.get("host_group", []))
            if members and members != [paw]:
                raise EpisodeError(f"operation host_group {members} is not just this episode's agent {paw}")
            if state["state"] == "finished":
                break
            if time.time() > deadline:
                caldera("PATCH", f"/api/v2/operations/{op_id}", json={"state": "finished"})
                meta["operation_timed_out"] = True
                break
            time.sleep(3)
        meta["operation_end"] = dt.datetime.now(dt.timezone.utc).isoformat()
        time.sleep(args.tail_secs)

        (out / "operation.json").write_text(json.dumps(caldera("GET", f"/api/v2/operations/{op_id}").json(), indent=1))
        (out / "report.json").write_text(json.dumps(caldera("GET", f"/api/v2/operations/{op_id}/report").json(), indent=1))
        meta["status"] = "ok"
        return meta
    except Exception as e:
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {e}"
        (out / "error.json").write_text(json.dumps({"error": meta["error"], "traceback": traceback.format_exc()}, indent=1))
        return meta
    finally:
        # Snapshots are written by root in the sidecar; hand them back first.
        subprocess.run(["docker", "exec", snap, "chown", "-R", f"{args.uid}:{args.gid}", "/out"],
                       capture_output=True)
        subprocess.run(["docker", "rm", "-f", snap, target], capture_output=True)
        cleanup_errors = []
        for index, body in (("operations", {"id": op_id}), ("adversaries", {"adversary_id": adv_id}),
                            ("agents", {"paw": paw})):
            if list(body.values())[0]:
                r = requests.delete(f"{CALDERA}/api/rest", headers=KEY, json={"index": index, **body}, timeout=30)
                if r.status_code >= 400:
                    cleanup_errors.append(f"{index}: {r.status_code}")
        if cleanup_errors:
            meta["caldera_cleanup_errors"] = cleanup_errors
        (out / "meta.json").write_text(json.dumps(meta, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--interval-ms", type=int, default=2000)
    ap.add_argument("--baseline-secs", type=int, default=20)
    ap.add_argument("--tail-secs", type=int, default=20)
    ap.add_argument("--jitter", default="4/10")
    ap.add_argument("--attack-min", type=int, default=3, help="abilities in an attack episode, min")
    ap.add_argument("--attack-max", type=int, default=6, help="abilities in an attack episode, max")
    ap.add_argument("--max-fail-rate", type=float, default=0.2)
    ap.add_argument("--sidecar-image", default="chitin-sidecar:latest")
    ap.add_argument("--exec-log", action="store_true",
                    help="feed the exec tracer log to the sidecar (tracer must be running: "
                         "docker compose --profile tracer up -d exec-tracer)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    import os
    args.uid, args.gid = os.getuid(), os.getgid()

    caldera("GET", "/api/v2/health")
    if args.exec_log:
        running = subprocess.run(["docker", "ps", "-q", "-f", f"name=^{TRACER}$"],
                                 capture_output=True, text=True).stdout.strip()
        if not running or not (EXEC_LOG_DIR / "execs.tsv").exists():
            sys.exit(f"--exec-log: {TRACER} is not running or {EXEC_LOG_DIR}/execs.tsv is missing; "
                     "start it with: docker compose --profile tracer up -d exec-tracer")
    pool = json.loads(POOL.read_text())
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out or EPISODES_ROOT / stamp
    seed = args.seed if args.seed is not None else random.randrange(2**31)
    rng = random.Random(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps({**{k: v for k, v in vars(args).items() if k != "out"},
                                                  "seed": seed, "started": stamp}, indent=1, default=str))

    jobs = []
    for i in range(args.episodes):
        suffix = "".join(rng.choices(string.ascii_lowercase, k=4))
        eid = f"{stamp[-6:]}-{i:04d}{suffix}"
        os_name = rng.choice(sorted(OS_IMAGES))
        hostname = f"{rng.choice(ROLES)}-{rng.choice(ENVS)}-{rng.randint(1, 24):02d}"
        kind, plan = sample_plan(rng, pool, (args.attack_min, args.attack_max))
        jobs.append((eid, run_dir / eid, kind, plan, os_name, hostname))

    lock = threading.Lock()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_episode, *job, args) for job in jobs]
        for fut in as_completed(futures):
            meta = fut.result()
            with lock:
                done += 1
                failed += meta["status"] != "ok"
                print(f"[{done}/{len(jobs)}] {meta['episode_id']} {meta['kind']:6s} {meta['os']:6s} "
                      f"{meta['status']}{' ' + meta.get('error', '') if meta['status'] != 'ok' else ''}", flush=True)
                if done >= 10 and failed / done > args.max_fail_rate:
                    for f in futures:
                        f.cancel()
                    sys.exit(f"aborting: {failed}/{done} episodes failed (> {args.max_fail_rate:.0%})")
    print(f"run complete: {done - failed} ok, {failed} failed -> {run_dir}")


if __name__ == "__main__":
    main()
