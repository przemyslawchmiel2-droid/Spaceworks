"""Defaults and hardware-safe profiles for the self-rewrite / capability loop."""
from __future__ import annotations

import os
from pathlib import Path

SW_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = Path(os.environ.get("SW_SELFREWRITE_DATASETS", r"G:\ddd\datasets\selfrewrite"))
STATE_DIR = Path(os.environ.get("SW_SELFREWRITE_STATE", str(SW_ROOT / "state" / "selfrewrite")))
TMP_DIR = STATE_DIR / "tmp"

DEFAULT_MODEL_PATH = Path(r"G:\ddd\Nanbeige4.3-3B-Abliterated.i1-IQ4_XS.gguf")
DEFAULT_DRAFT_PATH = Path(r"G:\ddd\Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")
LLAMA_SERVER = Path(r"G:\Spaceworks\runtime-llama\bin\llama-server.exe")

MODEL_ALIAS = "selfrewrite-target"
EDITOR_PORT = 1341
MAIN_MODEL_PORT = 1340
CONTEXT_SIZE = 16384

FORBIDDEN_TENSOR_PREFIXES = ("token_embd.", "output.weight", "output_norm.", "tok_embd.")
FORBIDDEN_TENSOR_NAMES = {"token_embd.weight", "output.weight", "output_norm.weight"}

# Paper budgets scaled for GTX 1060 + Nanbeige4.3-3B (~35 tok/s).
# Answer settings follow arXiv:2611.21885v3 Tab. 5: thinking on (no forced reasoning cap),
# temperature 0.6, top_p 0.95, top_k 20, and a token budget large enough for natural answers.
BUDGETS = {
    "forward_passes": 12,
    "code_runs": 80,
    "max_turns": 60,
    "wall_seconds": 3600,
    "diagnosis_problems": 24,
    "answer_max_tokens": 2048,
    "editor_max_tokens": 2048,
    "editor_reasoning_budget": 512,
    "generation_samples": 1,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "test_timeout_seconds": 5,
    # Paper v3 Alg. 4 constraints are only shape/finite/no-constant-rescale/forbidden tensors.
    # Keep generous safety bounds; a dense rank-1 edit of two output matrices (~1.2% params) fits.
    "max_edit_tensors": 64,
    "max_edit_param_fraction": 1.0,
    "max_edit_norm_ratio": 0.5,
    "generate_max_problems": 8,
    "read_max_tokens": 1536,
}

CAPABILITY_DEFAULTS = {
    "generations": 8,
    "proposals_per_generation": 1,
    "plateau_patience": 3,
    "min_episode_gain": 1,
    "max_cumulative_edit_fraction": 0.03,
    "screen_suite": "short",
}

# Cheap session budgets for local 3B runs ("fast mode").
FAST_BUDGETS = {
    "diagnosis_problems": 12,
    # Seeded random practice sample (seed 13579) used for parent validation; base answers cached.
    # Avoids the unrepresentative sorted prefix MBPP/1,10,100,101,102,103,104,105.
    "diagnosis_ids": ["MBPP/147", "MBPP/152", "MBPP/216", "MBPP/268", "MBPP/419", "MBPP/45",
                      "MBPP/470", "MBPP/696", "MBPP/772", "MBPP/832", "MBPP/934", "MBPP/97"],
    "forward_passes": 8,
    "code_runs": 32,
    "max_turns": 24,
    "wall_seconds": 7200,
    "answer_max_tokens": 2048,
    "editor_max_tokens": 1024,
    "editor_reasoning_budget": 384,
    "reserved_problems": 64,
    "reserved_offset": 32,          # fresh confirmatory block: reserved ids 33-96
    "gate_primary": "completion",   # cuts/completion primary; accuracy is regression guard only
    "generate_max_problems": 6,
    "read_max_tokens": 1536,
}


def ensure_dirs() -> None:
    for d in (DATASETS_DIR, STATE_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)
