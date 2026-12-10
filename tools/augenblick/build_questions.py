# /// script
# requires-python = ">=3.11"
# ///
"""Turn labelled snapshots into Jev-style typed questions for AUGENBLICK.

Reads <dataset>/snapshots.jsonl (label_snapshots.py) and writes:
  inputs.jsonl     {snapshot_id, split, input}: the state rendered with the
                   same section headers as Chitin's own prompts, plus the
                   persistence section
  questions.jsonl  {snapshot_id, split, primitive, question_key, wording,
                   question, options?, target, repeat}

Primitives (Jev's names):
  noul    probability a statement is true; target is 0.0 or 1.0
  choice  one of a fixed option list; target is a distribution. Techniques
          belonging to several ATT&CK tactics spread weight evenly over
          them rather than forcing one answer.
Every question has several wordings, and each snapshot gets one sampled
wording per question key, so paraphrase robustness can be trained and
tested (held-out wordings: --holdout-wording).

Only questions answerable from a single snapshot are generated. "Did the
host change?" is not one: it needs a baseline the model never sees.

Usage: uv run tools/augenblick/build_questions.py [--dataset training/augenblick/dataset]
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

CHITIN = Path(__file__).resolve().parents[2]

TACTICS = {
    "reconnaissance": "reconnaissance: gathering information to plan an attack",
    "initial-access": "initial access: getting a first foothold on the system",
    "execution": "execution: running attacker-controlled code",
    "persistence": "persistence: keeping access across restarts or logins",
    "privilege-escalation": "privilege escalation: gaining higher permissions",
    "defense-evasion": "defense evasion: avoiding detection",
    "stealth": "stealth: hiding activity or artefacts",
    "defense-impairment": "defense impairment: disabling or weakening security controls or logging",
    "credential-access": "credential access: stealing passwords, keys or tokens",
    "discovery": "discovery: exploring the system and network",
    "lateral-movement": "lateral movement: moving to other hosts",
    "collection": "collection: gathering data of interest",
    "command-and-control": "command and control: communicating with attacker infrastructure",
    "exfiltration": "exfiltration: moving data off the host",
    "impact": "impact: disrupting, destroying or manipulating systems or data",
}
NONE_TACTIC = "none: no malicious activity is visible"
SPECIALIST_OF = {  # Chitin's specialist registry (config.toml descriptions)
    "credential-access": "credential", "privilege-escalation": "privilege",
    "persistence": "persistence", "impact": "impact",
    "command-and-control": "network", "exfiltration": "network",
    "lateral-movement": "network", "initial-access": "network",
    "discovery": "forensic", "collection": "forensic", "execution": "forensic",
    "stealth": "forensic", "defense-impairment": "forensic",
    "defense-evasion": "forensic", "reconnaissance": "forensic",
}
SPECIALISTS = ["none", "network", "persistence", "credential", "privilege", "forensic", "impact"]

WORDINGS = {
    "malicious": [
        "There is evidence of malicious or attacker activity on this host.",
        "This host shows signs of compromise.",
        "Something in this system state indicates an attack, in progress or in its aftermath.",
        "An adversary's actions are visible in this snapshot.",
    ],
    "tactic_present": [
        "This snapshot shows evidence of {tactic}.",
        "An attacker on this host appears to be performing {tactic}.",
        "The system state contains signs of {tactic}.",
        "Activity matching {tactic} is visible here.",
    ],
    "primary_tactic": [
        "Which ATT&CK tactic best explains the most suspicious activity on this host?",
        "What is the attacker trying to achieve, judging by this snapshot?",
        "Classify the malicious activity visible in this state by tactic.",
        "Which tactic does the evidence on this host point to?",
    ],
    "specialist": [
        "Which Chitin specialist should investigate this host next?",
        "Route this system state to the right analysis specialist.",
        "Which specialist is best placed to handle what is visible here?",
        "Pick the specialist that should look at this snapshot.",
    ],
}


def render(state: dict) -> str:
    return (
        f"Host: {state['hostname']}\nTime: {state['timestamp']}\n\n"
        f"--- Processes ---\n{state['processes']}\n\n"
        f"--- Network ---\n{state['network']}\n\n"
        f"--- Recent Logins ---\n{state['logins']}\n\n"
        f"--- Crontabs ---\n{state['crontabs']}\n\n"
        f"--- Local Users ---\n{state['users']}\n\n"
        f"--- Authorized SSH Keys ---\n{state['ssh_keys']}\n\n"
        f"--- Recent Shell History ---\n{state['bash_history']}\n\n"
        f"--- Recent Logs ---\n{state['recent_logs']}\n\n"
        f"--- Persistence Surfaces ---\n{state.get('persistence', '')}\n"
        + (f"\n--- Recent Executions ---\n{state['execs']}\n" if "execs" in state else "")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=CHITIN / "training" / "augenblick" / "dataset")
    ap.add_argument("--holdout-wording", type=int, default=3,
                    help="index of the wording reserved for evaluation (never used in train)")
    ap.add_argument("--tactic-negatives", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tactic_names = list(TACTICS)
    choice_tactics = [TACTICS[t] for t in tactic_names] + [NONE_TACTIC]

    def wording(key: str, split: str) -> int:
        n = len(WORDINGS[key])
        if split == "train":
            return rng.choice([i for i in range(n) if i != args.holdout_wording])
        return rng.randrange(n)

    n_in = n_q = 0
    with open(args.dataset / "snapshots.jsonl") as src, \
         open(args.dataset / "inputs.jsonl", "w") as fin, \
         open(args.dataset / "questions.jsonl", "w") as fq:
        for line in src:
            row = json.loads(line)
            sid = hashlib.sha1(f"{row['episode_id']}|{row['timestamp']}".encode()).hexdigest()[:16]
            split, lab = row["split"], row["label"]
            fin.write(json.dumps({"snapshot_id": sid, "split": split, "input": render(row["state"])}) + "\n")
            n_in += 1
            base = {"snapshot_id": sid, "split": split, "repeat": row["repeat"]}

            def emit(key, w, question, target, options=None):
                nonlocal n_q
                q = {**base, "primitive": "choice" if options else "noul",
                     "question_key": key, "wording": w, "question": question, "target": target}
                if options:
                    q["options"] = options
                fq.write(json.dumps(q) + "\n")
                n_q += 1

            w = wording("malicious", split)
            emit("malicious", w, WORDINGS["malicious"][w], 1.0 if lab["malicious"] else 0.0)

            present = [t for t in lab["tactics"] if t in TACTICS]
            negatives = rng.sample([t for t in tactic_names if t not in present],
                                   k=min(args.tactic_negatives, len(tactic_names) - len(present)))
            for t in present + negatives:
                w = wording("tactic_present", split)
                emit(f"tactic_present:{t}", w, WORDINGS["tactic_present"][w].format(tactic=TACTICS[t]),
                     1.0 if t in present else 0.0)

            if lab["malicious"] and not present:
                continue  # no known tactic for the evidence: Choice target undefined
            if present:
                dist = [1 / len(present) if t in present else 0.0 for t in tactic_names] + [0.0]
                specs = sorted({SPECIALIST_OF[t] for t in present})
                sdist = [1 / len(specs) if s in specs else 0.0 for s in SPECIALISTS]
            else:
                dist = [0.0] * len(tactic_names) + [1.0]
                sdist = [1.0] + [0.0] * (len(SPECIALISTS) - 1)
            w = wording("primary_tactic", split)
            emit("primary_tactic", w, WORDINGS["primary_tactic"][w], dist, choice_tactics)
            w = wording("specialist", split)
            emit("specialist", w, WORDINGS["specialist"][w], sdist, SPECIALISTS)

    print(f"inputs: {n_in}  questions: {n_q}  -> {args.dataset}")


if __name__ == "__main__":
    main()
