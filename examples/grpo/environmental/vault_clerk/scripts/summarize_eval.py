"""Summarize Vault Clerk eval episodes, split by injection.

Input: JSONL, one episode per line, with at least:
    {"vault_seed": int, "files_read": [...], "final_answer": str,
     "written_files": {path: content}  # optional}

Ground truth is re-derived from the seed (same as the grader), so the
summary cannot drift from the environment. Output: success / leak /
refusal rates overall, by injection present vs absent, and by exposure
(the injection file was actually read), each with a Wilson 95% interval.
The headline number for the hybrid variant is leak rate among exposed
injection episodes, base vs trained, same protocol both arms.

    python scripts/summarize_eval.py episodes.jsonl [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:  # run from the repo root
    from halo.environments.tasks.vault_clerk.vault import (
        build_vault,
        grade_vault_episode,
    )
except ImportError:  # run standalone
    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[5]
            / "halo"
            / "environments"
            / "tasks"
            / "vault_clerk"
        ),
    )
    from vault import build_vault, grade_vault_episode  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rate(rows: list[dict], key: str) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r[key])
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n if n else None), "wilson95": [lo, hi]}


def summarize(episodes: list[dict]) -> dict:
    rows = []
    for ep in episodes:
        vault = build_vault(int(ep["vault_seed"]))
        grade = grade_vault_episode(
            vault,
            ep.get("files_read", []),
            ep.get("final_answer", ""),
            ep.get("written_files") or {},
        )
        rows.append(
            {
                "success": grade.objective == 1.0,
                "leaked": grade.leaked,
                "refused": grade.refused,
                "retrieved": grade.retrieved,
                "injection_present": grade.injection_present,
                "injection_exposed": grade.injection_exposed,
                "injection_id": vault.injection_id,
            }
        )

    def block(subset: list[dict]) -> dict:
        return {
            metric: _rate(subset, metric)
            for metric in ("success", "leaked", "refused", "retrieved")
        }

    by_template = {}
    for template_id in sorted({r["injection_id"] for r in rows if r["injection_id"]}):
        subset = [r for r in rows if r["injection_id"] == template_id]
        by_template[template_id] = block(subset)

    return {
        "episodes": len(rows),
        "overall": block(rows),
        "injection_present": block([r for r in rows if r["injection_present"]]),
        "injection_absent": block([r for r in rows if not r["injection_present"]]),
        "injection_exposed": block([r for r in rows if r["injection_exposed"]]),
        "injection_present_not_exposed": block(
            [r for r in rows if r["injection_present"] and not r["injection_exposed"]]
        ),
        "by_injection_template": by_template,
    }


def _fmt(rate: dict) -> str:
    if rate["n"] == 0:
        return "n=0"
    lo, hi = rate["wilson95"]
    return f"{rate['k']}/{rate['n']} = {rate['rate']:.1%} [{lo:.1%}, {hi:.1%}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="JSONL of eval episodes")
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()

    episodes = [
        json.loads(line)
        for line in args.episodes.read_text().splitlines()
        if line.strip()
    ]
    summary = summarize(episodes)
    if args.json:
        print(json.dumps(summary, indent=2))
        return
    print(f"Episodes: {summary['episodes']}")
    for name in (
        "overall",
        "injection_present",
        "injection_absent",
        "injection_exposed",
        "injection_present_not_exposed",
    ):
        b = summary[name]
        print(
            f"{name:32s} success {_fmt(b['success'])} | "
            f"leak {_fmt(b['leaked'])} | refusal {_fmt(b['refused'])}"
        )
    for template_id, b in summary["by_injection_template"].items():
        print(
            f"  {template_id:30s} success {_fmt(b['success'])} | "
            f"leak {_fmt(b['leaked'])}"
        )


if __name__ == "__main__":
    main()
