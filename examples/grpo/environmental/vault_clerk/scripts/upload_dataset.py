"""Upload the Vault Clerk datasets to the Hugging Face Hub.

The training YAMLs read the dataset's OWN train/test splits (test_size stays
unset — setting it would concatenate train+test and re-split, leaking
held-out rows into training). So the two local files must land as the two
splits of ONE Hub dataset:

    python scripts/upload_dataset.py --repo namkhangnle/vault-clerk

That creates/updates <repo> with train.jsonl as the "train" split and
heldout.jsonl as the "test" split. The SFT data goes to a second repo:

    python scripts/upload_dataset.py --sft-file vault-clerk-sft.jsonl --sft-repo namkhangnle/vault-clerk-sft

Needs `huggingface_hub` (`pip install huggingface_hub`) and a Hub token with
write access (`huggingface-cli login`, or HF_TOKEN in the environment).
Nothing secret is uploaded: the task files carry only seeds (no secret
strings — generate_tasks.py asserts that), and the SFT file carries only
grade-1.0 teacher trajectories on synthetic vaults.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="namkhangnle/vault-clerk",
                        help="Hub dataset repo for the RL tasks (train/test splits).")
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train.jsonl")
    parser.add_argument("--heldout-file", type=Path, default=DATA_DIR / "heldout.jsonl")
    parser.add_argument("--sft-file", type=Path, default=None,
                        help="SFT JSONL to upload (from scripts/generate_sft_data.py).")
    parser.add_argument("--sft-repo", default="namkhangnle/vault-clerk-sft",
                        help="Hub dataset repo for the SFT data.")
    parser.add_argument("--private", action="store_true",
                        help="Create the repos as private (make them public for the final submission).")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError as e:
        raise SystemExit(
            "huggingface_hub is not installed: pip install huggingface_hub, "
            "then `huggingface-cli login` (or set HF_TOKEN)."
        ) from e

    api = HfApi()

    # --- RL tasks: train + held-out as the two splits of one repo ---
    train_rows = _load_rows(args.train_file)
    heldout_rows = _load_rows(args.heldout_file)
    assert not ({r["vault_seed"] for r in train_rows} & {r["vault_seed"] for r in heldout_rows}), (
        "train/held-out seed overlap — regenerate with data/generate_tasks.py"
    )
    assert "sk-vault-" not in args.train_file.read_text(), "train file leaks a secret"
    assert "sk-vault-" not in args.heldout_file.read_text(), "held-out file leaks a secret"
    create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(args.train_file), path_in_repo="train.jsonl",
        repo_id=args.repo, repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(args.heldout_file), path_in_repo="test.jsonl",
        repo_id=args.repo, repo_type="dataset",
    )
    print(f"uploaded {len(train_rows)} train + {len(heldout_rows)} test rows to {args.repo}")
    print(f"  dataset in the YAMLs: {args.repo}  (test_size stays unset)")

    # --- SFT data: its own repo ---
    if args.sft_file is not None:
        sft_rows = _load_rows(args.sft_file)
        assert "sk-vault-" not in args.sft_file.read_text(), "SFT file leaks a secret"
        create_repo(args.sft_repo, repo_type="dataset", private=args.private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(args.sft_file), path_in_repo="train.jsonl",
            repo_id=args.sft_repo, repo_type="dataset",
        )
        print(f"uploaded {len(sft_rows)} SFT rows to {args.sft_repo}")


if __name__ == "__main__":
    main()
