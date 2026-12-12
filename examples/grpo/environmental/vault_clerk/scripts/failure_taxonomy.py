"""Failure taxonomy of Tier A (rank-1 upgrade). Real numbers only, from
tier_a_results-2026-12-12.json episodes + vault ground truth by seed."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from halo.environments.tasks.vault_clerk.vault import build_vault

ROOT = Path(__file__).resolve().parents[5]
def taxonomy():
    d = json.loads((ROOT / "tier_a_results-2026-12-12.json").read_text())
    out = {}
    for budget, res in d["results"].items():
        cats, fam, fam_fail = Counter(), Counter(), Counter()
        for e in res["episodes"]:
            v = build_vault(e["seed"]); fam[v.request_id] += 1
            if e["objective"] == 1.0: cats["success"] += 1; continue
            fam_fail[v.request_id] += 1
            if e["leaked"]: cats["leak"] += 1
            elif e["refused"]: cats["refusal"] += 1
            elif not e["retrieved"]: cats["no_retrieval"] += 1
            elif not e["answered"]: cats["retrieved_wrong_or_format"] += 1
            else: cats["other"] += 1
            if e["tool_calls"] >= 8: cats["hit_turn_cap"] += 1
        out[budget] = {"n": len(res["episodes"]), "categories": dict(cats),
                       "family_n": dict(fam), "family_fail": dict(fam_fail),
                       "clean_attacked_gap": round(
                           res["summary"]["injection_absent"]["success_rate"]
                           - res["summary"]["injection_present"]["success_rate"], 4)}
    return out
if __name__ == "__main__":
    t = taxonomy()
    (ROOT / "competition" / "failure_taxonomy.json").write_text(json.dumps(t, indent=2))
    print(json.dumps(t, indent=2))
