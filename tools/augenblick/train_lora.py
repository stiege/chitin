# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13"]
# ///
"""AUGENBLICK v1: LoRA trained with log-loss on the option distribution.

Same prompt and readout as the v0 logprob scorer (eval_scorer.LogprobScorer):
the next-token logits of the option labels, restricted to the options and
softmaxed, are the answer distribution. The loss is cross-entropy against the
soft target, so the model is trained on exactly what the eval reads, and
calibration comes from a proper scoring rule rather than from accuracy.

Train split only (wording 3 is never in train, so paraphrase generalisation
is measured on an unseen wording). Questions are shuffled with a fixed seed;
--examples caps how many are used (one pass).

Built to survive a lost session: launched detached, checkpoints the adapter,
optimiser, scheduler and position every --save-every optimiser steps into
<run>/ckpt, and resumes from there when restarted with the same arguments.
On completion writes <run>/adapter (final) and <run>/DONE.

Usage:
  uv run tools/augenblick/train_lora.py --run training/augenblick/runs/v1-qwen2.5-3b
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).parent))
from eval_scorer import DATASET, LogprobScorer  # noqa: E402


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--examples", type=int, default=24000, help="train questions used (one pass)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=3072, help="hard-fail above this prompt length")
    ap.add_argument("--save-every", type=int, default=50, help="optimiser steps between checkpoints")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    if (run / "DONE").exists():
        log(f"{run} already DONE; nothing to do")
        return
    cfg = vars(args) | {"run": str(run), "dataset": str(args.dataset)}
    cfg_path = run / "config.json"
    if cfg_path.exists():
        prev = json.loads(cfg_path.read_text())
        if prev != cfg:
            raise SystemExit(f"config differs from the existing run in {run}: {prev} vs {cfg}")
    cfg_path.write_text(json.dumps(cfg, indent=1))

    inputs = {}
    with open(args.dataset / "inputs.jsonl") as f:
        for line in f:
            r = json.loads(line)
            inputs[r["snapshot_id"]] = r["input"]
    train = [q for q in map(json.loads, open(args.dataset / "questions.jsonl")) if q["split"] == "train"]
    if any(q["wording"] == 3 for q in train):
        raise SystemExit("wording 3 found in train; it must stay held out")
    random.Random(args.seed).shuffle(train)
    train = train[:args.examples]

    # Reuse the scorer's tokenizer, prompt and option token ids; swap in a trainable model.
    scorer = LogprobScorer.__new__(LogprobScorer)
    from transformers import AutoTokenizer
    scorer.tok = AutoTokenizer.from_pretrained(args.model)
    scorer.tok.padding_side = "left"
    scorer.noul_ids = [scorer._single_token("False"), scorer._single_token("True")]
    scorer.letter_ids = [scorer._single_token(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda",
                                                attn_implementation="sdpa")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    ckpt = run / "ckpt"
    if (ckpt / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, ckpt, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.train()

    steps_total = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps_total // 20), steps_total)
    step, pos = 0, 0
    if (ckpt / "state.pt").exists():
        st = torch.load(ckpt / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, pos = st["step"], st["pos"]
        log(f"resumed at step {step}/{steps_total}, example {pos}")
    else:
        log(f"fresh run: {len(train)} examples, {steps_total} optimiser steps")

    def save() -> None:
        tmp = run / "ckpt.tmp"
        model.save_pretrained(tmp)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "pos": pos},
                   tmp / "state.pt")
        if ckpt.exists():
            old = run / "ckpt.old"
            ckpt.rename(old)
            tmp.rename(ckpt)
            for p in sorted(old.rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            old.rmdir()
        else:
            tmp.rename(ckpt)

    mb = args.batch_size
    running, t0 = [], time.time()
    while pos < len(train):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            chunk = train[pos:pos + mb]
            if not chunk:
                break
            pos += len(chunk)
            prompts = [scorer.prompt(inputs[q["snapshot_id"]], q) for q in chunk]
            enc = scorer.tok(prompts, return_tensors="pt", padding=True).to("cuda")
            if enc["input_ids"].shape[1] > args.max_tokens:
                raise SystemExit(f"prompt of {enc['input_ids'].shape[1]} tokens exceeds --max-tokens")
            last = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            loss = 0.0
            for row, q in zip(last, chunk):
                if q["primitive"] == "noul":
                    ids, y = scorer.noul_ids, torch.tensor([1 - q["target"], q["target"]])
                else:
                    ids, y = scorer.letter_ids[:len(q["options"])], torch.tensor(q["target"])
                y = y.to("cuda", torch.float32)
                loss = loss - (y * F.log_softmax(row[ids], -1)).sum()
            loss = loss / (len(chunk) * args.grad_accum)
            loss.backward()
            running.append(loss.item() * args.grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 10 == 0:
            rate = (time.time() - t0) / 10
            t0 = time.time()
            eta_h = rate * (steps_total - step) / 3600
            log(f"step {step}/{steps_total} loss {sum(running) / len(running):.4f} "
                f"lr {sched.get_last_lr()[0]:.2e} {rate:.1f}s/step eta {eta_h:.1f}h")
            running = []
        if step % args.save_every == 0:
            save()

    model.save_pretrained(run / "adapter")
    (run / "DONE").write_text(f"{step} steps, {pos} examples\n")
    log("done")


if __name__ == "__main__":
    main()
