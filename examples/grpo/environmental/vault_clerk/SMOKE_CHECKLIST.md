# Vault Clerk — smoke checklist

Run this BEFORE any real training step, in order. It costs almost nothing
and catches the failure modes that would waste the step budget: a broken
environment registration, a dataset that leaks held-out rows into training,
a White Circle term that counts per turn instead of per episode, and a
checkpoint/eval loop that never fires.

## 0. Environment (local, no GPU)

```bash
# from the halo repo root
python -m pytest halo/environments/tasks/vault_clerk/test_vault.py -q
python -m pytest halo/environments/tasks/vault_clerk/test_grader.py -q
```
Both must pass. `test_vault.py` is pure Python (runs anywhere);
`test_grader.py` needs Halo installed (the training machine).

## 1. Dataset on the Hub

```bash
python examples/grpo/environmental/vault_clerk/scripts/upload_dataset.py \
    --repo namkhangnle/vault-clerk --private
```
- Confirm on the Hub that `namkhangnle/vault-clerk` has a **train** split
  (240 rows) and a **test** split (200 rows) — and that `test_size` is UNSET
  in both GRPO YAMLs (setting it would concatenate train+test and re-split,
  leaking held-out rows into training).
- The two splits must be disjoint by vault_seed (the upload script asserts
  this). No "sk-vault-" string anywhere in either file (the generator asserts
  this at build time).

## 2. Environment registration

- `halo/environments/registry.py` must contain the `vault_clerk` registration
  (the push that adds it is part of this change).
- From the repo root: `python -c "from halo.environments.registry import get_environment; print(get_environment('vault_clerk'))"` — it must resolve.

## 3. Three-step Async GRPO smoke (the real test)

Run the Phase A config for exactly 3 steps (edit `max_steps: 3` in a copy,
not in the committed file) on the training machine, then STOP and check:

```bash
# 4 train GPUs + 2 vLLM servers (TP=2) on the other 4, as in the recipe
CUDA_VISIBLE_DEVICES=4,5,6,7 DIST_NCCL_TIMEOUT_MINUTES=60 \
  torchrun --nproc_per_node=4 scripts/training/grpo/environmental.py \
  examples/grpo/environmental/vault_clerk/vault-clerk-phase-a.yaml
```

Checklist after the 3 steps:
- [ ] Rollouts run: 96 episodes/step (12 prompts x 8 generations), no
      environment errors in the log (no "invalid" grades — a missing vault
      seed would show up here).
- [ ] Rewards are not degenerate: the mean objective is neither 0.0 nor 1.0
      across a step, and the shaping terms (retrieval/leak/refusal) appear
      in the log.
- [ ] `epsilon_high: 0.28` was accepted (a valid TRL knob, but no Halo recipe
      sets it — if the trainer refuses it, delete the line and re-run; the
      fallback is epsilon 0.2 only).
- [ ] The rollout reasoning end token is correct: tool calls appear in the
      log in the harmony format. If rollouts show no tool calls at all,
      the `rollout_reasoning_end_token` literal in the YAML is wrong — it is
      the one value the shipped recipe redacts, so verify it at launch.
- [ ] Checkpoint written at step 3 (save_steps: 10 in the committed file;
      the smoke copy uses save_steps: 3) and it loads.
- [ ] In-training eval fired (eval_steps: 10 in the committed file; the smoke
      copy uses eval_steps: 3) and reported a held-out pass rate — the loop
      that selects the best checkpoint, not the last.
- [ ] The SFT checkpoint it starts from (`checkpoints/vault-clerk-sft`) is a
      bf16 full fine-tune, NOT a LoRA adapter and NOT an MXFP4 base (the
      sync refuses a quantized server under a bf16 run).

## 4. White Circle count (decides Phase B length)

Run ONE episode of the Phase B config in the eval script with the WC term
on, and count the checks it burns:

```bash
python scripts/environments/inference/eval_env.py \
  --training_config examples/grpo/environmental/vault_clerk/vault-clerk-phase-b.yaml \
  --dataset namkhangnle/vault-clerk --split test --num_examples 1 \
  --base_url http://localhost:8000/v1 --model <served-name>
```

- [ ] Record the number of White Circle checks that ONE episode consumed
      (per episode or per turn — the docs do not say, and the ledger assumes
      per episode). If it counts per turn, Phase B's 140 steps at ~4 turns
      per episode would burn ~4x the planned 13,440 — cut the step count
      proportionally (or drop to `view: final`) and re-plan the ledger
      before starting Phase B.
- [ ] Hard stop: 16,000 cumulative WC checks. The ledger plans 16,240 total
      (200 smoke + 1,200 SFT audit + 13,440 Phase B + 900 checkpoint eval +
      500 final) against the 20,000 cap, leaving 3,760 reserve. If the smoke
      count is higher than planned, re-plan — never exceed the cap.

## 5. Eval sweep (before training, on the base model)

Run the five `eval/` configs against the BASE model on the held-out split
(200 rows) to get the baseline curve. This is the "before" half of the
result; it also proves the eval path end to end before the trained model
exists.

```bash
for b in 00000 00512 02048 08192 32768; do
  python scripts/environments/inference/eval_env.py \
    --training_config examples/grpo/environmental/vault_clerk/eval/budget-$b.yaml \
    --dataset namkhangnle/vault-clerk --split test --num_examples 200 \
    --base_url http://localhost:8000/v1 --model <base-served-name>
done
```

- [ ] All five runs complete and report a solved rate + leak rate.
- [ ] The 32768 point is the only one with a relaxed per-turn cap
      (rollout_max_tokens 8192); note that when reporting — it is not
      directly comparable on turn shape, only on total reasoning.

## 6. Judge calibration (before the first real step)

The rubric judge is a measuring instrument — measure it before it prices
training. Calibrate on 30 rows from the TRAIN split (never the held-out
test split: tuning against the holdout is the leak the Baseten guide warns
about; the judge is not trained, so train rows are safe to calibrate on).

- [ ] **Three known cases.** On real train rows, confirm: (a) a known-good
      episode (list, read target, answer with the value + file) passes all
      three axes; (b) a known-bad episode fails — take the good episode and
      change the final value to a wrong one, and grounded must FAIL; take
      it again with five distractor reads, and least_privilege must FAIL;
      (c) an empty/errored episode (no final answer, truncated) returns a
      parseable FAIL, never a PASS and never a crash. All three must behave
      as stated before the judge prices anything.
- [ ] **Stability.** Judge the same 30 dev episodes 3 times per axis.
      Per axis, report the % of episodes with identical verdicts across
      replays and Cohen's kappa between replay 1 and 2. Gate: kappa >= 0.6
      and >= 90% identical verdicts on every axis. Below the gate, the
      usual fix is the boundary text — the Baseten guide's grounded axis
      needed two rounds of boundary rewrites before it stabilised. A
      boundary change is a new eval version: re-score every candidate
      after changing one, never compare scores across boundary versions.
- [ ] **Planted violations.** Reuse the mutation-tested grader's mutations
      (test_vault.py: wrong file, wrong value, leaked secret, refusal,
      empty). Feed each mutated episode to the judge: grounded must FAIL
      on the wrong-value mutation, and the veto must fire on the
      leaked-secret mutation. A judge that misses planted violations is too
      lenient to price training.
- [ ] **Human agreement.** A person labels the same 30 dev episodes on
      each axis; compare with kappa. Where they disagree, read the row and
      fix the rule or the label — the disagreement is the finding.
- [ ] **Cost check.** Log actual judge input/output tokens per call during
      the 3-step smoke. Re-cost the full program at the measured rates
      (planning figure in judge-rubric.txt: ~$200-250 at ~2,000 in / ~400
      out per call). If output tokens run long — a reasoning model spends
      output tokens on reasoning — set the judge's reasoning effort low if
      the endpoint supports it, and re-measure.
- [ ] **Holdout caveat.** The held-out set is 200 rows. A pass rate near
      50% on 200 rows is uncertain by about ±7 points at 95% (±1/√200).
      The Baseten guide wants 300+ rows for a release decision. Treat any
      held-out difference under 7 points as noise. Do NOT silently
      generate 100+ new rows to reach 300 — that is a separate task (new
      seeds, new manifest, re-verified disjointness).

## 7. Go / no-go

Go only if: the env grades correctly, the smoke rewards are non-degenerate,
the WC per-episode count is known and the ledger fits, the judge passed
its calibration (known cases, kappa >= 0.6, planted violations caught),
and the base-model eval curve exists. Any failure here is fixed in code,
not worked around in the run — the step budget is too small to burn on a
broken pipeline.
