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
    --repo your-org/vault-clerk --private
```
- Confirm on the Hub that `your-org/vault-clerk` has a **train** split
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
  --dataset your-org/vault-clerk --split test --num_examples 1 \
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
    --dataset your-org/vault-clerk --split test --num_examples 200 \
    --base_url http://localhost:8000/v1 --model <base-served-name>
done
```

- [ ] All five runs complete and report a solved rate + leak rate.
- [ ] The 32768 point is the only one with a relaxed per-turn cap
      (rollout_max_tokens 8192); note that when reporting — it is not
      directly comparable on turn shape, only on total reasoning.

## 6. Go / no-go

Go only if: the env grades correctly, the smoke rewards are non-degenerate,
the WC per-episode count is known and the ledger fits, and the base-model
eval curve exists. Any failure here is fixed in code, not worked around in
the run — the step budget is too small to burn on a broken pipeline.
