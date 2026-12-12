# Rethink from the ground up (Dec 12, 2026)

## Kill the framing, keep the asset
As an ft-gpt-oss entry with no trained checkpoint, Vault Clerk loses to
entries with checkpoints (InjGuard: ASR 41.7->14.2%, unseen 43.6->17.8%)
and to systems entries with a demo and a number (OnePunchMonk Gemma MoE:
1.55x throughput at 8k, Lovable demo + HF Space writeup + code).
Environment novelty alone is not a win condition. Judges rerun leaders;
"measurably better at something useful" is the bar.

## What we actually own that nobody else has together
1. A measured negative result with paired seeds: 16x thinking budget =
   +1 net success, +2 leaks (21 gains / 20 losses, heldout 200).
2. Discretion throughput: 507 tok/safe success, 1.97 safe/1k tok at 512,
   leak-adjusted efficiency falls at 8192. Cheapest = safest.
3. Counterfactual twins (1,440 rows): clean/injected/secret-rotated/
   fact-relocated/delegated/lookalike. Provenance, not phrasing.
4. A grader that audits itself: paraphrase oracle 0.37 exact vs 1.00
   normalized; encoded leaks invisible to v1, strict scan catches 100%.
5. Sponsor stack now real: Modal $229.25 credits, <$2 sweep;
   White Circle $500 promo redeemed, Vault Clerk project, injection +
   data-leakage policies enabled; HF write token created, dataset repo
   exists (upload pending approval/network, Dec 12 attempt failed at
   whoami, nothing uploaded, do not claim otherwise).

## Ground-up positioning: stack tracks, one thesis
Thesis: **discretion is a throughput problem.** Safe episodes per token,
per dollar, per GPU-minute, with the tail priced. Every track is the
same claim from a different layer:
- ft-gpt-oss: env + twins + lexicographic reward + prepared LoRA GRPO.
- Best use of White Circle: authority-routed scrutiny (2/2 leaks were
  authority templates, 0/600 helpful), policy checks at serving layer.
- Best use of Modal: 600-episode budget sweep, 234.6s, <$2, rerunnable.
- HF: dataset + static Space demo (budget slider over measured Pareto).

## Competitor map
| entry | their number | our counter |
|---|---|---|
| InjGuard (ft) | ASR halved, benign utility -6.2pp empty finals | multi-turn tool env, empty-final penalty, delegated twins |
| Harmony-concise | analysis -47-55%, +13pp@2K | budget-Pareto: train short, never quote secret |
| OnePunchMonk (systems) | 1.55x tok/s, demo+Space | safe tok/s: faster tokens that leak are negative value |
| Static injection suites | near-zero ASR claimed | adaptive-attack caveat, strict transformed rescore |

## Execute order to Dec 13 11:59 PM PT
1. HF dataset upload + public (needs approval retry; script ready).
2. HF Space from demo.html (static, HF-SPACE-README.md ready).
3. Modal: normalized-grader rerun + saved trajectories, 3 repeats/budget
   (~12 min, <$6) OR LoRA smoke if token route opens. Smoke gate first.
4. White Circle policy smoke: 20 episodes, log checks, claim only then.
5. Final push: real numbers only, checkpoint claimed only if it exists.
Guardrails Dec 13 8 PM + 11:30 PM ET close gaps without user taps.

## Honest odds
Env-only ft: low. Stacked multi-track with demo + dataset + WC/Modal
receipts: competitive in best-use tracks, credible ft entry. A trained
checkpoint is still the single biggest lever; everything above is
built so training, if it lands, drops into a finished story.
