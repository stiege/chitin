# Chitin

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="Chitin pipeline: a snapshot every minute, a delta against the host's baseline, a 3B model scoring p(malicious), grouping by cause, then triage; verdicts feed back as the host briefing and training data. 0.99 AUROC on unseen ATT&CK techniques; alert groups over 25 h on a real workstation fall from 6 to 0 with a briefing." src="docs/img/hero-light.svg">
</picture>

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
6. **Package history.** Snapshots carry the last 24 h of package transactions from
   the apt and pacman logs (`src/packages.rs`): who ran them, what changed, and
   which packages ship files on persistence surfaces (PAM, sudoers, systemd, cron,
   `ld.so`, shell profiles, udev). An upgrade that rewrites PAM files shows up
   next to its rewrite even after the package manager has exited.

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
never a free pass. *Unevidenced* variants keep a briefing that explains upgrades but
drop the PAM package from the transaction, so a PAM rewrite stays suspicious when
nothing installed it. One activity is held out to test whether the model reads the
briefing rather than memorising activities.

## Results

From the current model, `v5pkg` (`tools/augenblick/run_v5.sh`; results in
`training/augenblick/eval/` and `training/augenblick/probe/`).

### Lab

`malicious` question, calibrated:

| Split | Held out | AUROC |
|---|---|---|
| val | episodes | 0.996 |
| test_ood | ATT&CK techniques never seen in training | 0.989 |

With a briefing (`eval_briefing.py`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/briefing-variants-dark.svg">
  <img alt="Share of briefed lab states flagged at p 0.9. Should stay quiet: briefed host with nothing injected 0%, activity the briefing explains 0%. Should alert: activity the briefing doesn't mention 67% val and 72% test_ood; activity it rules out 97% and 100%; attack disguised as briefed activity 100% and 100%; lab attack on a briefed host 91% and 85%; PAM rewrite without its package 6% and 0%." src="docs/img/briefing-variants-light.svg" width="680">
</picture>

No attack dressed as the briefed activity got past the briefing. Two weak spots:

- **A PAM rewrite with no PAM package behind it.** The model ranks it above a
  real upgrade (AUROC 0.83 val, 0.64 test_ood) but rarely past 0.9. It has
  learnt "a transaction is present" better than "a PAM package was in it".
- **Activity held out of briefing training** (containers). The model ranks
  unexplained containers above explained ones (AUROC 0.99) but flags none of 15
  at 0.9. A new kind of routine activity needs training examples, not just a
  line in the briefing.

### A real workstation

25 h of a developer workstation in normal use, replayed through the live watcher
at 0.9. No attacks ran there, so every alert is a false positive.

| Briefing | Alert groups |
|---|---|
| none | 6 |
| workstation (`config/briefings/workstation.example.txt`) | 0 |

Without a briefing the six are an AI coding agent's commands alongside new
containers, `sudo` and screen-lock log lines, a print job, and an `apt` upgrade
that rewrote 31 lines across the PAM stack. That rewrite is the hard case: it
scores 0.91 without a briefing and 0.27 with one, because the briefing says the
host takes upgrades and the Package Manager section shows the transaction that
shipped those files.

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
docs/img/            README figures, drawn by tools/readme_figures.py
```

Datasets, captures, adapters and run logs are not included: they are regenerated
by the scripts, and real-host captures contain private data.

## Running it

Rust agent (snapshot only, no inference):

```sh
cargo build --release --no-default-features
./target/release/chitin snapshot snapshots.jsonl 60000
# add package history to a capture taken before the field existed
./target/release/chitin backfill-packages old.jsonl new.jsonl
```

Python tools run with [uv](https://docs.astral.sh/uv/) (dependencies are declared
inline in each script), e.g.:

```sh
uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset \
    --out training/augenblick/dataset-delta --neutralise
uv run tools/augenblick/build_briefing_dataset.py --src training/augenblick/dataset-delta \
    --out training/augenblick/dataset-brief
uv run tools/augenblick/train_lora.py --run training/augenblick/runs/mine --examples 20000 \
    --dataset training/augenblick/dataset-brief
```

`tools/augenblick/run_v5.sh` records the exact sequence for the current model.
Training a 3B LoRA takes under three hours on a 16 GB laptop GPU; scoring also
runs on Apple Silicon (`--device mps`).

## Limitations

- One lab, two real machines. Real-host false-positive rates come from a small
  number of host-days.
- No real attacks on the real hosts, so detection outside the lab is untested.
- The lab attacks are Atomic Red Team abilities: noisy, single-step and
  well known. Quiet, multi-stage intrusions are a different problem.
- Package history comes from the current apt and pacman logs only (not rotated
  ones, not dnf), and an attacker with root can edit those logs. It explains
  changes; it is not evidence that they are safe.
- Briefings are trusted input. Whoever can write one can blind the model to what
  it describes, so they must come from an authenticated operator channel.
