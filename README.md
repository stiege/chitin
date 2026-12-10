# Chitin

A small, local model that watches a Linux host and asks one narrow question about
what has changed: does this look like an attack?

Chitin is a research prototype for host defence with small language models. A
fine-tuned 3B model runs on the host (or next to it) once a minute. It doesn't
act. It filters: anything it flags is grouped by cause and handed, with context
gathered by code, to a larger model or a person to decide. Verdicts flow back as
labelled data and as a trusted *briefing* that tells the small model what is
normal for that host.

Status: working end to end on a lab and two real machines; not production
software. Numbers below are from that setup and should be read as such.

## Principles

- **Models propose, code disposes.** The model never executes anything. Policy,
  thresholds and actions live in code (`src/policy.rs`, `config/`).
- **Measured confidence, not self-reported.** Each question is answered by reading
  the probabilities of the answer tokens (True/False, or option letters), with a
  temperature fitted on held-out data. The model is never asked how sure it is.
- **Narrow questions.** Instead of free-form analysis, the model answers fixed
  questions about a snapshot: *is something here malicious*, *is there evidence of
  tactic X*, *which ATT&CK tactic best explains the most suspicious activity*,
  *which specialist should look*.
- **Judge change, not state.** A real host has thousands of lines of normal
  processes, connections and config. The model sees only what is new against that
  host's own baseline (`tools/augenblick/delta.py`).

## How it works

```
host ──(chitin snapshot, 1/min)──▶ delta vs host baseline ──▶ 3B model: p(malicious)
                                                                    │ ≥ threshold
                                                                    ▼
                         group by the lines that drove it (hide sections, re-score)
                                                                    │ new group
                                                                    ▼
               triage: package ownership + package-manager history (gathered by code)
                       + a larger model's proposed verdict  ──▶  human / operator
                                                                    │ verdict + note
                                                                    ▼
                        labelled data for the next training round, and the host briefing
```

### Collecting data: AUGENBLICK

The training pipeline is called AUGENBLICK (`tools/augenblick/`).

1. **Lab.** Docker targets (Alpine, Debian, Ubuntu; `infra/caldera/`) run Caldera
   agents. Episodes run a benign baseline, then attack abilities drawn from Atomic
   Red Team (`build_ability_pool.py`, `run_episodes.py`). `chitin snapshot` records
   the system state throughout, and a bpftrace exec tracer records what ran.
2. **Evidence-based labels.** A snapshot is malicious only if lines attributable to
   the attack are present, found by diffing against the episode's own baseline
   (`label_snapshots.py`), not just because an attack was running at the time.
3. **Questions.** Each snapshot becomes a set of True/False and multiple-choice
   questions with soft targets (`build_questions.py`). One wording per question is
   held out of training to test paraphrase robustness.
4. **Splits.** Validation uses unseen episodes; `test_ood` uses ATT&CK techniques
   that never appear in training.
5. **Delta inputs.** Each snapshot is rendered as what changed since the host's
   baseline (`build_delta_dataset.py`), attack-tool names (Atomic Red Team paths,
   technique IDs) are rewritten to neutral ones so the model can't key on them,
   and benign deltas from a real host are added as negatives.

### Training and scoring

- Qwen2.5-3B-Instruct with a LoRA adapter (`train_lora.py`), trained with log-loss
  on the option distribution rather than on generated text.
- `eval_scorer.py` fits temperatures on a calibration slice and reports AUROC,
  Brier, ECE, paraphrase consistency and latency.
- `probe_reasons.py` checks the model isn't keying on tool names (shortcut probe)
  and measures whether the lines it relies on are the labelled evidence
  (leave-one-line-out attribution).

### Real hosts

- `score_realhost.py` scores captures from machines in normal use. No attacks run
  there, so every alert is a false positive.
- `watch.py` follows live captures and scores each new state. When a state crosses
  the threshold it hides changed sections one at a time, keeps the ones that bring
  p below threshold, and opens an alert group that owns those lines. Later states
  render owned lines as known, so one change alerts once.
- `alerts.py` triages a group: file ownership and package-manager history gathered
  read-only on the host, and a verdict proposed by a larger model with no tools.
  The proposal is not applied automatically, because host data can carry prompt
  injection; a person accepts or overrides it.

### Briefings

A briefing is a short, trusted description of a host placed above the delta: its
role, the routine activity that would otherwise look suspicious, and optionally
what would be out of character (`briefing.py`,
`config/briefings/workstation.example.txt`). It comes from the operator or from
accepted verdicts, never from host data.

`build_briefing_dataset.py` teaches a model to use one. Benign states get routine
activity injected (an AI coding agent's shell wrappers, package upgrades rewriting
PAM files, config-management service accounts, backup cron jobs, containers) and
are labelled by whether the briefing explains it. *Disguised* variants dress an
attack as the briefed activity (a reverse shell inside the agent's wrapper, a
`pam_exec` backdoor among upgraded PAM files) and stay malicious, so a briefing is
never a free pass. One activity is held out to test whether the model reads the
briefing rather than memorising activities.

## Results so far

Lab, `malicious` question, calibrated (`training/augenblick/eval/`):

| Model | Input | val AUROC | test_ood AUROC (unseen techniques) |
|---|---|---|---|
| v0: base Qwen2.5-3B, zero-shot | full snapshot | 0.705 | 0.731 |
| v1c: LoRA | compacted snapshot | 0.996 | 0.988 |
| v2d: LoRA | delta, names neutralised | 0.993 | 0.997 |
| v3drh: LoRA | delta + real-host negatives | 0.991 | 0.996 |
| v4brief: LoRA | delta + host briefing | 0.998 | 0.997 |

Real hosts (benign by construction):

- Full snapshots: v1c flagged every state on a home server at p > 0.5. Workstation
  snapshots didn't fit the context at all. This is what motivated delta inputs.
- v3 on a held-out workstation, 25 h, one state scored every 5 min: 25% of states
  above 0.9, 0% above 0.99. Almost all of it is two causes: an `apt` upgrade that
  rewrote PAM files, and an AI coding agent's shell commands.
- Grouping turns that into tens of alert groups a day rather than an alert every
  few minutes.
- Briefings, zero-shot on v3 (never trained with one): of 15 real alert groups,
  14 alert with no briefing, 15 with an unrelated one, 15 with a strict
  "no shells, no dev tools" one, and 0 with a workstation briefing that describes
  the agent and apt. On lab data the same briefing costs some recall, which is
  what v4 (trained with briefings) is for.

### v4: trained with briefings

Lab, per briefing variant (`eval_briefing.py`, AUROC of the malicious score between
two groups; 0.5 is chance):

| Comparison | v3 val | v4 val | v3 test_ood | v4 test_ood |
|---|---|---|---|---|
| unbriefed lab states | 0.995 | 0.987 | 0.992 | 0.990 |
| disguised attack vs matched activity | 0.58 | 1.00 | 0.60 | 1.00 |
| unexplained vs explained activity | 0.45 | 1.00 | 0.48 | 1.00 |
| strict briefing vs explained activity | 0.43 | 1.00 | 0.48 | 1.00 |
| held-out activity (containers): disguised vs matched | | | 0.98 | 1.00 |
| held-out activity (containers): unexplained vs matched | | | 0.33 | 0.90 |

v3 cannot tell a disguised attack from the briefed activity; v4 separates every
synthetic variant, including on the activity it never saw. Briefed lab attacks
flagged at 0.9 rise from 71% to 86-92%.

Same workstation, same 25 h, replayed through the live watcher:

| Model | No briefing | Workstation briefing |
|---|---|---|
| v3 | 42 groups | 3 groups |
| v4 | 33 groups | 4 groups |

The briefing does its job for the AI agent's commands. It does not for the `apt`
upgrade: v4 flags the 31 rewritten PAM lines at p 0.97 *with* the briefing that
explains them. The synthetic upgrades it was trained on touch 2-4 familiar PAM
lines, and its disguised examples are PAM backdoors; a real upgrade rewrites
dozens of lines and modules (`pam_sss`, `pam_ecryptfs`, `sufficient` rules) the
synthetic data never shows, so the model reads it as the disguise. The other three
groups are `sudo` and config-management lines the example briefing does not
mention. The next dataset needs real package-manager rewrites as matched examples.

## Repository layout

```
src/                 Rust agent: system state capture (monitor, snapshot, compact),
                     policy, llama.cpp inference, telemetry
config/              agent config examples, example host briefing
infra/caldera/       lab: Caldera server, target images, exec tracer, benign abilities
infra/targets/       a vulnerable web target for scenarios
tools/augenblick/    data pipeline, training, evaluation, probes, live watcher
training/augenblick/ ability pool and evaluation results
types/               model I/O contracts
```

Datasets, captures, adapters and run logs are not included: they are regenerated
by the scripts, and real-host captures contain private data.

## Running it

Rust agent (snapshot only, no inference):

```sh
cargo build --release --no-default-features
./target/release/chitin snapshot snapshots.jsonl 60000
```

Python tools run with [uv](https://docs.astral.sh/uv/) (dependencies are declared
inline in each script), e.g.:

```sh
uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset \
    --out training/augenblick/dataset-delta --neutralise
uv run tools/augenblick/train_lora.py --run training/augenblick/runs/v2d --examples 16000 \
    --dataset training/augenblick/dataset-delta
```

`tools/augenblick/run_v*.sh` record the exact sequence for each model version.
Training a 3B LoRA takes about two hours on a 16 GB laptop GPU; scoring also runs
on Apple Silicon (`--device mps`).

## Limitations

- One lab, two real machines. Real-host false-positive rates come from a small
  number of host-days.
- No real attacks on the real hosts, so detection outside the lab is untested.
- The lab attacks are Atomic Red Team abilities: noisy, single-step and
  well known. Quiet, multi-stage intrusions are a different problem.
- Briefings are trusted input. Whoever can write one can blind the model to what
  it describes, so they must come from an authenticated operator channel.
