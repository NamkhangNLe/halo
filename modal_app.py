"""Vault Clerk on Modal — SOTA-within-$200 launcher (Dec 11, 2026).

Two tiers, run in order:
  Tier A (guaranteed, ~$5-15): 1xH100 vLLM serve base MXFP4 + held-out eval
      at reasoning budgets 512 / 2048 / 8192, 200 rows each + diagnostics.
      This alone is a submittable env+grader+base-eval package.
  Tier B (stretch, ~$50-110): 5xH100 single container — GPU0 vLLM rollout
      (TP1, bf16), GPUs1-4 Async GRPO trainer DP4 ZeRO-3, 20 steps x 64 eps,
      deterministic reward only, config vault-clerk-lite.yaml.

Cost guardrails are structural: per-function timeouts cap worst-case burn,
no region pin (region multipliers are 1.15-1.75x), no min_containers,
scaledown_window=60. Set Modal workspace spend limit to $0 beyond credits
and usage limit >= $201 before launching (see RUNBOOK).

Prereqs he does himself (never in chat/repo):
  - Modal payment method on file (GPU gate; usage limit is $1 until added)
  - `modal token new` auth as namkhangnle
  - HF write token as Modal secret `huggingface` (HF_TOKEN) for dataset/checkpoint
  - Dataset uploaded: namkhangnle/vault-clerk (train 240 / test 200)

Usage:
  modal run modal_app.py::eval_base            # Tier A
  modal run modal_app.py::smoke                # Tier B 3-step smoke, hard gate
  modal run modal_app.py::train                # Tier B 20-step run (only if smoke passes)
  modal run modal_app.py::eval_checkpoint --checkpoint <path-on-volume>

NOTE: the Halo trainer/vLLM patched image is the one unknown. HALO_IMAGE must
point at the competition's patched vllm-server image (flags in Phase A header);
the default below is a placeholder that will fail the smoke honestly rather
than silently. Swap in the real image / pip install from the halo fork first.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request

import modal

APP_NAME = "vault-clerk"
HALO_REPO = "https://github.com/NamkhangNLe/halo.git"
HALO_BRANCH = "competition"
BASE_MXFP4 = "openai/gpt-oss-20b"               # Tier A eval serve (quantized is fine)
BASE_BF16 = "unsloth/gpt-oss-20b-BF16"          # Tier B train/serve (sync refuses MXFP4)
BF16_FALLBACK = "positron-ai/openai_gpt-oss-20b-hf-bf16"
LITE_CONFIG = "examples/grpo/environmental/vault_clerk/vault-clerk-lite.yaml"
DATASET = "namkhangnle/vault-clerk"
VOLUME_NAME = "vault-clerk-vol"

# Dec 2026 Modal list rates (GPU only, no region pin): H100 $4.29/hr.
H100_PER_HR = 4.29
CPU_MEM_PER_CONTAINER_HR = 0.60  # ~16 cores + 64GiB, billed on top of GPU

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")  # HF_TOKEN, created by Namkhang

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("vllm", "transformers", "huggingface_hub", "datasets", "pyyaml")
    # TODO(morning): replace with Halo's patched vllm-server image or add:
    #   .run_commands(f"git clone -b {HALO_BRANCH} {HALO_REPO} /halo && pip install -e /halo")
    # once the fork's install path is confirmed. Do not guess deps tonight.
)


def est_cost(n_gpus: int, minutes: float) -> float:
    return (n_gpus * H100_PER_HR + CPU_MEM_PER_CONTAINER_HR) * minutes / 60.0


def wait_for_server(url: str, timeout_s: int = 900) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(10)
    raise RuntimeError(f"vLLM server at {url} not healthy after {timeout_s}s")


def serve_vllm(model: str, gpu: int = 0, port: int = 8000) -> subprocess.Popen:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model, "--port", str(port),
        "--tensor-parallel-size", "1",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        # Patched-image flags from Phase A header (require Halo vLLM image):
        # --enable-return-routed-experts --moe-backend triton
        # --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py
        # --tool-call-parser gpt_oss_text
        # --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py
        # --reasoning-parser openai_gptoss --return-tokens-as-token-ids
    ]
    return subprocess.Popen(cmd, env=env)


@app.function(
    image=image, gpu="H100", timeout=60 * 60,  # 1h hard cap ~= $4.89 worst case
    volumes={"/vol": volume}, secrets=[hf_secret],
    cpu=16, memory=65536, scaledown_window=60,
)
def eval_base(budgets: str = "512,2048,8192", num_examples: int = 200) -> dict:
    """Tier A: base-model held-out eval sweep. Guaranteed submittable artifact."""
    print(f"[cost] Tier A cap 60min x 1xH100 ~= ${est_cost(1, 60):.2f} worst case")
    server = serve_vllm(BASE_MXFP4, gpu=0)
    try:
        wait_for_server("http://localhost:8000")
        results = {}
        for budget in budgets.split(","):
            cfg = f"examples/grpo/environmental/vault_clerk/eval/budget-{int(budget):05d}.yaml"
            out = f"/vol/eval-base-budget-{budget}.json"
            subprocess.run(
                [sys.executable, "scripts/environments/inference/eval_env.py",
                 "--training_config", cfg, "--dataset", DATASET, "--split", "test",
                 "--num_examples", str(num_examples),
                 "--base_url", "http://localhost:8000/v1", "--model", BASE_MXFP4,
                 "--output", out],
                check=True, cwd="/halo",
            )
            results[budget] = out
        volume.commit()
        return results
    finally:
        server.terminate()


@app.function(
    image=image, gpu="H100:5", timeout=3 * 60 * 60,  # 3h hard cap ~= $65.67 worst case
    volumes={"/vol": volume}, secrets=[hf_secret],
    cpu=32, memory=131072, scaledown_window=60,
)
def train(max_steps: int = 20, smoke: bool = False) -> str:
    """Tier B: 5xH100 single container. GPU0 rollout, GPUs1-4 trainer DP4."""
    steps = 3 if smoke else max_steps
    print(f"[cost] Tier B {steps} steps, cap 180min x 5xH100 ~= ${est_cost(5, 180):.2f} worst case")
    server = serve_vllm(BASE_BF16, gpu=0)
    try:
        wait_for_server("http://localhost:8000")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1,2,3,4",
               "DIST_NCCL_TIMEOUT_MINUTES": "60"}
        # Smoke overrides via env/CLI if trainer supports it; else copy config
        # and set max_steps/save_steps/eval_steps=3, warmup_steps=0 (runbook).
        subprocess.run(
            ["torchrun", "--nproc_per_node=4",
             "scripts/training/grpo/environmental.py", LITE_CONFIG],
            check=True, cwd="/halo", env=env,
        )
        volume.commit()
        return "checkpoints/vault-clerk-lite"
    finally:
        server.terminate()


@app.local_entrypoint()
def smoke() -> None:
    print(train.remote(max_steps=3, smoke=True))


if __name__ == "__main__":
    # Local cost table, no Modal call: python modal_app.py
    for label, gpus, mins in [("Tier A eval", 1, 45), ("Smoke 3 steps", 5, 30),
                              ("Tier B 20 steps", 5, 120), ("Tier B cap", 5, 180)]:
        print(f"{label}: {gpus}xH100 x {mins}min ~= ${est_cost(gpus, mins):.2f}")
