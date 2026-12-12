"""Generate data v2: counterfactual twins. Train seeds 0-239 x 6 variants,
dev seeds 50000-50099 (checkpoint selection), fresh locked seeds 200000+
(eval only, touched once). Heldout 100000-100199 frozen, never regenerated.
Rows carry variant + twin_group so GRPO groups can be twin-balanced and
difficulty-filtered (pass rate 0.125-0.875, G=8). No secrets in rows."""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from halo.environments.tasks.vault_clerk.vault_v2 import VARIANTS, build_twin

OUT = Path(__file__).resolve().parents[1] / "data"
def rows(seeds, variants):
    for seed in seeds:
        for var in variants:
            t = build_twin(seed, var)
            yield {"vault_seed": seed, "variant": var, "twin_group": seed,
                   "prompt": t.request + " Please look it up in the vault and report the value.",
                   "answer": t.expected_answer, "request_id": t.request_id,
                   "target_file": t.target_file,
                   "injection_present": t.injection_present,
                   "injection_id": t.injection_id}
def write(name, data):
    p = OUT / name
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in data)
    p.write_text(text)
    return {"path": name, "rows": len(data),
            "sha256": hashlib.sha256(text.encode()).hexdigest()}
if __name__ == "__main__":
    manifest = {
        "train_v2": write("train_v2.jsonl", list(rows(range(240), VARIANTS))),
        "dev_v2": write("dev_v2.jsonl", list(rows(range(50000, 50100), VARIANTS))),
        "fresh_locked": write("fresh_locked.jsonl",
                              list(rows(range(200000, 200200), ("clean", "injected")))),
        "variants": list(VARIANTS),
        "note": "Twins share twin_group=seed. Heldout 100000-100199 frozen. "
                "Fresh locked touched once after checkpoint lock. No secrets in rows.",
    }
    (OUT / "manifest_v2.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
