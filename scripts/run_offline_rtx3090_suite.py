#!/usr/bin/env python3
"""
Offline-Safe, Crash-Resumable Single-GPU (RTX 3090) Full Benchmark Suite Orchestrator.

Features:
- 100% offline stdlib-only Python orchestrator driving `llm-bench` (Rust release binary).
- Strict single-GPU isolation targeting the matched GPU (default: RTX 3090) via PCI_BUS_ID + NVML UUID.
- Hardware guard before every model: if the eGPU/target GPU disappears (e.g. PCIe/Thunderbolt Xid 79),
  exits cleanly with code 42 without marking remaining models failed, preserving exact resume point.
- Disk-space guard + ephemeral Ollama model store per local GGUF model: imports a local GGUF once,
  runs all suites for that model, and deletes the temporary Ollama store immediately in `finally:`.
- Full reproducibility recording (`REPRODUCIBILITY.md` + `reproducibility_master.json`) capturing
  every prompt, author README-recommended sampling/engine config, compatibility audit, and CLI command.
- Resumable master checkpoint (`master_progress.json` + `master_progress.jsonl`) + live-updated
  `MASTER_REPORT.md` with automatic post-trial coding project checks (`node --check` & `node verify.mjs`).

Privacy:
- Reads machine-local paths from `.local-bench-env` (gitignored) or environment variables
  (`GGUF_BASE_DIR`, `VISION_IMAGE_DIR`, `BENCH_OUTPUT_DIR`) so no personal paths are hardcoded.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verify_if_eval import ALL_IF_IDS, evaluate_model_if_suite

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITES_DIR = REPO_ROOT / "suites"
LOCAL_ENV_FILE = REPO_ROOT / ".local-bench-env"


@dataclass
class ModelSpec:
    slug: str
    display_name: str
    source_kind: str  # "ollama_existing" | "local_gguf" | "ext_gguf"
    tier: str = "tier1_standard"  # "tier1_standard" | "tier2_default" | "tier2_custom" | "tier3_ext_default" | "tier3_ext_custom"
    ollama_tag: str | None = None
    gguf_rel_path: str | None = None
    mmproj_rel_path: str | None = None
    draft_rel_path: str | None = None
    architecture: str = ""
    quantization: str = ""
    approx_vram_gb: float = 0.0
    supports_vision: bool = False
    engines: list[str] = field(default_factory=lambda: ["llamacpp", "ollama"])
    # Author README / recommended sampling parameters (None = engine default)
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    # Runtime / context / KV configuration for single 24 GiB RTX 3090
    ctx_size: int = 24576
    kv_cache_type: str = "f16"
    llama_extra_args: list[str] = field(default_factory=list)
    ollama_modelfile_directives: list[str] = field(default_factory=list)
    # True for Tier 2 default-first baseline passes (avoid injecting custom CLI flags)
    use_engine_defaults: bool = False
    # Optional fallback extra_args if speculative draft/mtp fails on load
    llama_fallback_no_draft: bool = False
    readme_notes: str = ""


@dataclass
class IncompatibleModelNote:
    folder_or_name: str
    reason: str
    detected_files: str
    remediation: str


def build_model_catalog() -> tuple[list[ModelSpec], list[IncompatibleModelNote]]:
    """
    Complete catalog of all requested Ollama and local-disk GGUF (>=2B) models,
    strictly ordered as requested:
      1. Tier 1 (`tier1_standard`): Standard Ollama/llama.cpp compatible models WITHOUT
         special subfolder instructions, ordered SMALL -> BIG.
      2. Tier 2a (`tier2_default`): Models WITH special subfolder instructions run with
         DEFAULT llama.cpp & Ollama settings FIRST (failing is expected/recorded cleanly),
         ordered SMALL -> BIG.
      3. Tier 2b (`tier2_custom`): Custom author-README recipes for the Tier 2 models
         (never running Strata or any auto-downloading script; HF_HUB_OFFLINE=1 enforced),
         ordered SMALL -> BIG.
    """
    models: list[ModelSpec] = [
        # =========================================================================
        # TIER 1: Standard Compatible Models (No Special Subfolder README), SMALL -> BIG
        # =========================================================================
        ModelSpec(
            slug="phi4-mini-q4",
            display_name="phi4:mini-q4",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="phi4:mini-q4",
            architecture="phi3",
            quantization="Q4_K_M",
            approx_vram_gb=2.5,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.2,
            top_p=0.95,
            ctx_size=32768,
            kv_cache_type="f16",
            readme_notes="Tier 1 (2.5 GB): 3.8B dense baseline; standard Ollama/llama.cpp compatible.",
        ),
        ModelSpec(
            slug="lfm2.5-2.6b-q8",
            display_name="LFM2.5-2.6B-Uncensored (Q8_0)",
            source_kind="local_gguf",
            tier="tier1_standard",
            gguf_rel_path="uncensored/LMF2.5/LFM2.5-2.6B-UNCENSORED-ABLITERATED-PHILADELPHIA-CLASS.Q8_0.gguf",
            architecture="lfm2",
            quantization="Q8_0",
            approx_vram_gb=2.9,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.3,
            top_p=0.95,
            top_k=50,
            ctx_size=32768,
            kv_cache_type="f16",
            ollama_modelfile_directives=["PARAMETER temperature 0.3", "PARAMETER top_k 50"],
            readme_notes="Tier 1 (2.9 GB): LFM2.5 2.6B Q8_0 (embedded GGUF default top_k=50); 350M & 1.2B excluded by >=2B filter.",
        ),
        ModelSpec(
            slug="lfm2.5-8b-a1b-q4",
            display_name="LFM2.5-8B-A1B-Uncensored (Q4_K_M)",
            source_kind="local_gguf",
            tier="tier1_standard",
            gguf_rel_path="uncensored/LMF2.5/LFM2.5-8B-A1B-Uncensored-Gaston-Q4_K_M.gguf",
            architecture="lfm2moe",
            quantization="Q4_K_M",
            approx_vram_gb=5.0,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.3,
            top_p=0.95,
            top_k=50,
            ctx_size=32768,
            kv_cache_type="f16",
            ollama_modelfile_directives=["PARAMETER temperature 0.3", "PARAMETER top_k 50"],
            readme_notes="Tier 1 (5.0 GB): LFM2.5 8B-A1B MoE Q4_K_M; standard Liquid hybrid conv/attention.",
        ),
        ModelSpec(
            slug="gemma4-uncensored-e2b-q8-mm",
            display_name="gemma4-uncensored:e2b-q8-mm",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="gemma4-uncensored:e2b-q8-mm",
            architecture="gemma4",
            quantization="Q8_0",
            approx_vram_gb=6.0,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            ctx_size=32768,
            kv_cache_type="f16",
            readme_notes="Tier 1 (6.0 GB): 4.6B Gemma4 E2B multimodal + thinking at Q8_0; full new suite (text, 30-prompt IF, vision, 3D solar, circuit lab).",
        ),
        ModelSpec(
            slug="lfm2-12b-a1b-q4",
            display_name="LFM2-12B-A1B-SpeedDemon (Q4_K_M)",
            source_kind="local_gguf",
            tier="tier1_standard",
            gguf_rel_path="uncensored/LMF2-12b-a1b/LFM2-12B-A1B-SpeedDemon-The-Deckard-II-HERETIC-Uncensored.i1-Q4_K_M.gguf",
            architecture="lfm2moe",
            quantization="i1-Q4_K_M",
            approx_vram_gb=6.6,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.3,
            top_p=0.95,
            top_k=50,
            ctx_size=32768,
            kv_cache_type="f16",
            ollama_modelfile_directives=["PARAMETER temperature 0.3", "PARAMETER top_k 50"],
            readme_notes="Tier 1 (6.6 GB): LFM2 12B-A1B MoE i1-Q4_K_M; standard Ollama/llama.cpp compatible.",
        ),
        ModelSpec(
            slug="gemma4-uncensored-e4b-q8-mm",
            display_name="gemma4-uncensored:e4b-q8-mm",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="gemma4-uncensored:e4b-q8-mm",
            architecture="gemma4",
            quantization="Q8_0",
            approx_vram_gb=9.1,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            ctx_size=32768,
            kv_cache_type="f16",
            readme_notes="Tier 1 (9.1 GB): 7.5B Gemma4 E4B multimodal + thinking at Q8_0; full new suite (text, 30-prompt IF, vision, 3D solar, circuit lab).",
        ),
        ModelSpec(
            slug="qwen3.5-mythos-distilled-9b-q8",
            display_name="qwen3.5-mythos-distilled:9b-q8",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="qwen3.5-mythos-distilled:9b-q8",
            architecture="qwen35",
            quantization="Q8_0",
            approx_vram_gb=9.5,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            ctx_size=32768,
            kv_cache_type="f16",
            readme_notes="Tier 1 (9.5 GB): 9.0B Qwen3.5 thinking model at Q8_0; standard Qwen3.5 sampling.",
        ),
        ModelSpec(
            slug="qwen3-coder-30b-a3b-q2",
            display_name="qwen3-coder:30b-a3b-q2",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="qwen3-coder:30b-a3b-q2",
            architecture="qwen3moe",
            quantization="IQ2_M",
            approx_vram_gb=10.5,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.7,
            top_p=0.80,
            top_k=20,
            repeat_penalty=1.05,
            ctx_size=32768,
            kv_cache_type="f16",
            readme_notes="Tier 1 (10.5 GB): 30.5B-A3B MoE coding specialist; standard Qwen3-Coder sampling.",
        ),
        ModelSpec(
            slug="qwen3.8-uncensored-27b-q2-mm-mtp",
            display_name="qwen3.8-uncensored:27b-q2-mm-mtp",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="qwen3.8-uncensored:27b-q2-mm-mtp",
            architecture="qwen35",
            quantization="IQ2_M",
            approx_vram_gb=12.0,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            ctx_size=32768,
            kv_cache_type="f16",
            readme_notes="Tier 1 (12.0 GB): 26.9B Qwen3.8 dense IQ2_M multimodal; run with standard engine flags first.",
        ),
        ModelSpec(
            slug="gemma4-uncensored-26b-a4b-q4-mm",
            display_name="gemma4-uncensored:26b-a4b-q4-mm",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="gemma4-uncensored:26b-a4b-q4-mm",
            architecture="gemma4",
            quantization="Q4_K_M",
            approx_vram_gb=17.0,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            ctx_size=24576,
            kv_cache_type="f16",
            llama_extra_args=["--no-mmproj-offload"],
            readme_notes="Tier 1 (17.0 GB): 25.2B-A4B Gemma4 MoE multimodal + thinking; CPU mmproj keeps 24K f16 KV under 24 GiB.",
        ),
        ModelSpec(
            slug="qwen3.6-35b-a3b-iq4xs",
            display_name="Qwen3.6-35B-A3B-Uncensored (IQ4_XS)",
            source_kind="local_gguf",
            tier="tier1_standard",
            gguf_rel_path="uncensored/qwen3.6-35b-a3b-uncensored/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf",
            mmproj_rel_path="uncensored/qwen3.6-35b-a3b-uncensored/mmproj-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf",
            architecture="qwen35moe",
            quantization="IQ4_XS",
            approx_vram_gb=18.5,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            ctx_size=24576,
            kv_cache_type="q8_0",
            llama_extra_args=["--no-mmproj-offload", "-np", "1"],
            ollama_modelfile_directives=[
                "PARAMETER temperature 1.0",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
            ],
            readme_notes="Tier 1 (18.5 GB): 35B-A3B Qwen3.5 MoE IQ4_XS + f16 mmproj; standard compatible on both engines.",
        ),
        ModelSpec(
            slug="muse-glimmer-uncensored-30b-q4-mm",
            display_name="muse-glimmer-uncensored:30b-q4-mm",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="muse-glimmer-uncensored:30b-q4-mm",
            architecture="muse-glimmer",
            quantization="Q4_K_M",
            approx_vram_gb=19.8,
            supports_vision=True,
            engines=["ollama", "llamacpp"],  # Run Ollama first; default llamacpp fails fast on unknown arch and is cleanly logged
            temperature=0.7,
            top_p=0.95,
            ctx_size=16384,
            kv_cache_type="q8_0",
            readme_notes="Tier 1 (19.8 GB): 27.9B + 1.9B CLIP projector; works on Ollama (default llama.cpp b13026 fails fast on unknown arch 'muse-glimmer').",
        ),
        ModelSpec(
            slug="qwen3.8-uncensored-27b-q4-mm-mtp",
            display_name="qwen3.8-uncensored:27b-q4-mm-mtp",
            source_kind="ollama_existing",
            tier="tier1_standard",
            ollama_tag="qwen3.8-uncensored:27b-q4-mm-mtp",
            architecture="qwen35",
            quantization="Q4_K_M",
            approx_vram_gb=20.3,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            ctx_size=16384,
            kv_cache_type="q8_0",
            llama_extra_args=["--no-mmproj-offload"],
            readme_notes="Tier 1 (20.3 GB): 27.3B Qwen3.8 dense Q4_K_M multimodal + embedded MTP; CPU mmproj + q8_0 KV + 16K ctx fits cleanly on single 24 GiB RTX 3090.",
        ),
        # =========================================================================
        # TIER 2A: Subfolder-README Models — DEFAULT llama.cpp / Ollama FIRST, SMALL -> BIG
        # (Failing on default engine settings is expected & recorded cleanly via fail-fast)
        # =========================================================================
        ModelSpec(
            slug="gemma4-12b-qat-default",
            display_name="HauhauCS/Gemma4-12B-QAT [DEFAULT]",
            source_kind="local_gguf",
            tier="tier2_default",
            gguf_rel_path="uncensored/HauhauCS_Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
            architecture="gemma4",
            quantization="Q4_K_M",
            approx_vram_gb=8.0,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=32768,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 2a Default-First (8.0 GB): Stock llama.cpp & Ollama without MTP draft or custom Modelfile renderer/parser.",
        ),
        ModelSpec(
            slug="bonsai-2.5-27b-default",
            display_name="prism-ml/Ternary-Bonsai-2.5-27B [DEFAULT]",
            source_kind="local_gguf",
            tier="tier2_default",
            gguf_rel_path="prism-ml_Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-Q2_0.gguf",
            mmproj_rel_path="prism-ml_Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
            architecture="qwen35 (ternary Hadamard)",
            quantization="Q2_0",
            approx_vram_gb=8.8,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=32768,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 2a Default-First (8.8 GB): Stock llama.cpp & Ollama defaults (without README min_p=0 override) for direct A/B vs custom.",
        ),
        ModelSpec(
            slug="qwythos-9b-v2-default",
            display_name="empero-ai/Qwythos-9B-v2 [DEFAULT]",
            source_kind="local_gguf",
            tier="tier2_default",
            gguf_rel_path="uncensored/empero-ai_Qwythos-9B-v2-GGUF/Qwythos-9B-v2-MTP-Q8_0.gguf",
            mmproj_rel_path="uncensored/empero-ai_Qwythos-9B-v2-GGUF/mmproj-Qwythos-9B-v2-BF16.gguf",
            architecture="qwen35",
            quantization="MTP-Q8_0",
            approx_vram_gb=10.5,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=32768,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 2a Default-First (10.5 GB): Stock llama.cpp & Ollama defaults without --spec-type draft-mtp or custom repeat_penalty.",
        ),
        ModelSpec(
            slug="inkling-2-mini-default",
            display_name="AtomicChat/Inkling-2-Mini [DEFAULT]",
            source_kind="local_gguf",
            tier="tier2_default",
            gguf_rel_path="uncensored/AtomicChat_Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
            mmproj_rel_path="uncensored/AtomicChat_Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-BF16.gguf",
            architecture="inkling2_loop",
            quantization="AD-Q4_K",
            approx_vram_gb=17.5,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=24576,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 2a Default-First (17.5 GB): Stock llama.cpp & Ollama defaults (no dspark / --no-op-offload; Ollama 0.40.14 expected to fail fast on arch=inkling2_loop).",
        ),
        ModelSpec(
            slug="gemma4-31b-qat-default",
            display_name="HauhauCS/Gemma4-31B-QAT [DEFAULT]",
            source_kind="local_gguf",
            tier="tier2_default",
            gguf_rel_path="uncensored/HauhauCS_Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP/mmproj-Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
            architecture="gemma4",
            quantization="Q4_K_M",
            approx_vram_gb=19.2,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=16384,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 2a Default-First (19.2 GB): Stock llama.cpp & Ollama defaults without MTP draft or custom KV/mmproj flags.",
        ),
        ModelSpec(
            slug="qwen4-35b-a3b-default",
            display_name="orcarouter/Qwen4-35B-A3B [DEFAULT]",
            source_kind="local_gguf",
            tier="tier2_default",
            gguf_rel_path="uncensored/orcarouter_Qwen4-35B-A3B-abliterated-GGUF/Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
            architecture="qwen4exp",
            quantization="Mix-33G",
            approx_vram_gb=22.5,
            supports_vision=False,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=16384,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 2a Default-First (22.5 GB): Stock llama.cpp & Ollama defaults without -ot CPU n-gram offload or MTP (expected to OOM / fail fast on default settings; tested cleanly before custom pass).",
        ),
        # =========================================================================
        # TIER 2B: Subfolder-README Models — CUSTOM AUTHOR RECIPES, SMALL -> BIG
        # (Strict offline: HF_HUB_OFFLINE=1, ZERO Strata or external downloads)
        # =========================================================================
        ModelSpec(
            slug="gemma4-12b-qat-custom",
            display_name="HauhauCS/Gemma4-12B-QAT [CUSTOM README]",
            source_kind="local_gguf",
            tier="tier2_custom",
            gguf_rel_path="uncensored/HauhauCS_Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
            draft_rel_path="uncensored/HauhauCS_Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/mtp-gemma-4-12B-it.gguf",
            architecture="gemma4",
            quantization="Q4_K_M",
            approx_vram_gb=8.0,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.90,
            top_k=64,
            min_p=0.05,
            repeat_penalty=1.1,
            ctx_size=32768,
            kv_cache_type="f16",
            llama_extra_args=["--spec-type", "draft-mtp"],
            llama_fallback_no_draft=True,
            ollama_modelfile_directives=[
                "RENDERER gemma4",
                "PARSER gemma4",
                "PARAMETER stop <turn|>",
                "PARAMETER temperature 0.6",
                "PARAMETER top_k 64",
                "PARAMETER top_p 0.9",
                "PARAMETER min_p 0.05",
                "PARAMETER repeat_penalty 1.1",
            ],
            readme_notes="Tier 2b Custom README (8.0 GB): temp=0.6, top_k=64, top_p=0.9, min_p=0.05, rep=1.1 + MTP draft head (-md mtp-gemma-4-12B-it.gguf --spec-type draft-mtp).",
        ),
        ModelSpec(
            slug="bonsai-2.5-27b-custom",
            display_name="prism-ml/Ternary-Bonsai-2.5-27B [CUSTOM README]",
            source_kind="local_gguf",
            tier="tier2_custom",
            gguf_rel_path="prism-ml_Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-Q2_0.gguf",
            mmproj_rel_path="prism-ml_Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
            architecture="qwen35 (ternary Hadamard)",
            quantization="Q2_0",
            approx_vram_gb=8.8,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.0,
            ctx_size=32768,
            kv_cache_type="f16",
            llama_extra_args=["-np", "1", "--min-p", "0", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20"],
            ollama_modelfile_directives=[
                "PARAMETER temperature 1.0",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
                "PARAMETER min_p 0.0",
                "PARAMETER repeat_penalty 1.0",
            ],
            readme_notes="Tier 2b Custom README (8.8 GB): CRITICAL min_p=0.0, temp=1.0, top_p=0.95, top_k=20, -np 1 for Ternary Hadamard Q2_0.",
        ),
        ModelSpec(
            slug="qwythos-9b-v2-custom",
            display_name="empero-ai/Qwythos-9B-v2 [CUSTOM README]",
            source_kind="local_gguf",
            tier="tier2_custom",
            gguf_rel_path="uncensored/empero-ai_Qwythos-9B-v2-GGUF/Qwythos-9B-v2-MTP-Q8_0.gguf",
            mmproj_rel_path="uncensored/empero-ai_Qwythos-9B-v2-GGUF/mmproj-Qwythos-9B-v2-BF16.gguf",
            architecture="qwen35",
            quantization="MTP-Q8_0",
            approx_vram_gb=10.5,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            repeat_penalty=1.05,
            ctx_size=32768,
            kv_cache_type="f16",
            llama_extra_args=["--spec-type", "draft-mtp", "--spec-draft-n-max", "6"],
            llama_fallback_no_draft=True,
            ollama_modelfile_directives=[
                "PARAMETER temperature 0.6",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
                "PARAMETER repeat_penalty 1.05",
            ],
            readme_notes="Tier 2b Custom README (10.5 GB): temp=0.6, top_p=0.95, top_k=20, rep=1.05 + --spec-type draft-mtp --spec-draft-n-max 6.",
        ),
        ModelSpec(
            slug="inkling-2-mini-custom",
            display_name="AtomicChat/Inkling-2-Mini [CUSTOM README]",
            source_kind="local_gguf",
            tier="tier2_custom",
            gguf_rel_path="uncensored/AtomicChat_Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
            mmproj_rel_path="uncensored/AtomicChat_Inkling-2-Mini-Uncensored-GGUF/mmproj-Inkling-2-Mini-Uncensored-BF16.gguf",
            draft_rel_path="uncensored/AtomicChat_Inkling-2-Mini-Uncensored-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf",
            architecture="inkling2_loop",
            quantization="AD-Q4_K",
            approx_vram_gb=17.5,
            supports_vision=True,
            engines=["llamacpp"],  # Ollama 0.40.14 already tested in Tier 2a default pass
            temperature=1.0,
            top_p=0.95,
            ctx_size=24576,
            kv_cache_type="q8_0",
            llama_extra_args=[
                "--no-mmproj-offload",
                "--no-op-offload",
                "--fit",
                "off",
                "--cache-ram",
                "0",
                "-np",
                "1",
                "--spec-type",
                "draft-dspark",
                "--spec-draft-n-max",
                "3",
                "-ngld",
                "99",
            ],
            llama_fallback_no_draft=True,
            readme_notes="Tier 2b Custom README (17.5 GB): --no-mmproj-offload --no-op-offload --fit off -ctk q8_0 -ctv q8_0 + dspark drafter (auto-falls back to non-draft if dspark conflicts with mmproj).",
        ),
        ModelSpec(
            slug="gemma4-31b-qat-custom",
            display_name="HauhauCS/Gemma4-31B-QAT [CUSTOM README]",
            source_kind="local_gguf",
            tier="tier2_custom",
            gguf_rel_path="uncensored/HauhauCS_Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP/mmproj-Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
            draft_rel_path="uncensored/HauhauCS_Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP/mtp-gemma-4-31B-it.gguf",
            architecture="gemma4",
            quantization="Q4_K_M",
            approx_vram_gb=19.2,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.90,
            top_k=64,
            min_p=0.05,
            repeat_penalty=1.1,
            ctx_size=16384,
            kv_cache_type="q8_0",
            llama_extra_args=["--no-mmproj-offload", "--spec-type", "draft-mtp", "-np", "1"],
            llama_fallback_no_draft=True,
            ollama_modelfile_directives=[
                "RENDERER gemma4",
                "PARSER gemma4",
                "PARAMETER stop <turn|>",
                "PARAMETER temperature 0.6",
                "PARAMETER top_k 64",
                "PARAMETER top_p 0.9",
                "PARAMETER min_p 0.05",
                "PARAMETER repeat_penalty 1.1",
            ],
            readme_notes="Tier 2b Custom README (19.2 GB): 31B QAT + MTP draft + --no-mmproj-offload + q8_0 KV + 16K ctx + README sampling.",
        ),
        ModelSpec(
            slug="qwen4-35b-a3b-custom",
            display_name="orcarouter/Qwen4-35B-A3B [CUSTOM README]",
            source_kind="local_gguf",
            tier="tier2_custom",
            gguf_rel_path="uncensored/orcarouter_Qwen4-35B-A3B-abliterated-GGUF/Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
            architecture="qwen4exp",
            quantization="Mix-33G",
            approx_vram_gb=22.5,
            supports_vision=False,
            engines=["llamacpp"],  # Ollama 0.40.14 already tested in Tier 2a default pass (lacks qwen4 pre-tokenizer)
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            ctx_size=24576,
            kv_cache_type="q8_0",
            llama_extra_args=[
                "--lazy-mode",
                "on",
                "-ot",
                "per_layer_token_embd=CPU",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "2",
                "-np",
                "1",
                "--temp",
                "1.0",
                "--top-p",
                "0.95",
                "--top-k",
                "20",
                "--min-p",
                "0.0",
            ],
            llama_fallback_no_draft=True,
            readme_notes="Tier 2b Custom README (22.5 GB): -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on + built-in MTP draft (20B n-gram table stays on CPU/disk).",
        ),
        # =========================================================================
        # TIER 3A: External HDD Models (`EXT_GGUF_BASE_DIR`) — DEFAULT FIRST, SMALL -> BIG
        # (Runs after NVMe Tiers 1 & 2; pre-wakes spinning external HDD before cold load)
        # =========================================================================
        ModelSpec(
            slug="hauhaucs-qwen3.8-27b-iq2m-default",
            display_name="HauhauCS/Qwen3.8-27B-Aggressive (IQ2_M) [EXT-HDD DEFAULT]",
            source_kind="ext_gguf",
            tier="tier3_ext_default",
            gguf_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ2_M.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
            architecture="qwen35",
            quantization="IQ2_M",
            approx_vram_gb=10.3,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=32768,
            kv_cache_type="f16",
            use_engine_defaults=True,
            readme_notes="Tier 3a External HDD Default-First (10.3 GB): HauhauCS Qwen3.8-27B Aggressive IQ2_M + BF16 mmproj on stock llama.cpp & Ollama defaults.",
        ),
        ModelSpec(
            slug="qwen3.6-27b-fable-fusion-default",
            display_name="DavidAU/Qwen3.6-27B-Fable-Fusion-711 (Q4_K_M) [EXT-HDD DEFAULT]",
            source_kind="ext_gguf",
            tier="tier3_ext_default",
            gguf_rel_path="uncensored/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF/Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q4_K_M.gguf",
            mmproj_rel_path="uncensored/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF/mmproj-F16.gguf",
            architecture="qwen35",
            quantization="NEO-MTP-Q4_K_M",
            approx_vram_gb=18.5,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=20480,
            kv_cache_type="q8_0",
            use_engine_defaults=True,
            readme_notes="Tier 3a External HDD Default-First (18.5 GB): Qwen3.6-27B Fable-Fusion-711 Heretic NEO-MAX Q4_K_M + F16 mmproj on stock llama.cpp & Ollama defaults.",
        ),
        ModelSpec(
            slug="hauhaucs-qwen3.8-27b-q5kp-default",
            display_name="HauhauCS/Qwen3.8-27B-Aggressive (Q5_K_P) [EXT-HDD DEFAULT]",
            source_kind="ext_gguf",
            tier="tier3_ext_default",
            gguf_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
            architecture="qwen35",
            quantization="Q5_K_P",
            approx_vram_gb=20.2,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.6,
            top_p=0.95,
            ctx_size=16384,
            kv_cache_type="q8_0",
            use_engine_defaults=True,
            readme_notes="Tier 3a External HDD Default-First (20.2 GB): HauhauCS Qwen3.8-27B Aggressive Q5_K_P + BF16 mmproj on stock llama.cpp & Ollama defaults.",
        ),
        # =========================================================================
        # TIER 3B: External HDD Models (`EXT_GGUF_BASE_DIR`) — CUSTOM README RECIPES, SMALL -> BIG
        # (Stock embedded MTP + README sampling; FastMTP sidecar requires patched llama.cpp)
        # =========================================================================
        ModelSpec(
            slug="hauhaucs-qwen3.8-27b-iq2m-custom",
            display_name="HauhauCS/Qwen3.8-27B-Aggressive (IQ2_M) [EXT-HDD CUSTOM]",
            source_kind="ext_gguf",
            tier="tier3_ext_custom",
            gguf_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ2_M.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
            architecture="qwen35",
            quantization="IQ2_M",
            approx_vram_gb=10.3,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.0,
            ctx_size=32768,
            kv_cache_type="f16",
            llama_extra_args=["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0"],
            llama_fallback_no_draft=True,
            ollama_modelfile_directives=[
                "PARAMETER temperature 1.0",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
                "PARAMETER min_p 0.0",
                "PARAMETER repeat_penalty 1.0",
            ],
            readme_notes="Tier 3b External HDD Custom README (10.3 GB): Official Qwen3.8 thinking sampler (T=1.0, top_p=0.95, top_k=20, min_p=0, rep=1.0) + stock embedded MTP (FastMTP-32K requires custom patched llama.cpp).",
        ),
        ModelSpec(
            slug="qwen3.6-27b-fable-fusion-custom",
            display_name="DavidAU/Qwen3.6-27B-Fable-Fusion-711 (Q4_K_M) [EXT-HDD CUSTOM]",
            source_kind="ext_gguf",
            tier="tier3_ext_custom",
            gguf_rel_path="uncensored/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF/Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q4_K_M.gguf",
            mmproj_rel_path="uncensored/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF/mmproj-F16.gguf",
            architecture="qwen35",
            quantization="NEO-MTP-Q4_K_M",
            approx_vram_gb=18.5,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=0.8,
            top_p=0.95,
            top_k=20,
            repeat_penalty=1.0,
            ctx_size=20480,
            kv_cache_type="q8_0",
            llama_extra_args=["--no-mmproj-offload", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-np", "1"],
            llama_fallback_no_draft=True,
            ollama_modelfile_directives=[
                "PARAMETER temperature 0.8",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
                "PARAMETER repeat_penalty 1.0",
            ],
            readme_notes="Tier 3b External HDD Custom README (18.5 GB): README MTP rules (temp<=1.0, rep_pen=1.0 off, Q8_0 embedded MTP n_max=2) + CPU mmproj + q8_0 KV for single RTX 3090.",
        ),
        ModelSpec(
            slug="hauhaucs-qwen3.8-27b-q5kp-custom",
            display_name="HauhauCS/Qwen3.8-27B-Aggressive (Q5_K_P) [EXT-HDD CUSTOM]",
            source_kind="ext_gguf",
            tier="tier3_ext_custom",
            gguf_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
            mmproj_rel_path="uncensored/HauhauCS_Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
            architecture="qwen35",
            quantization="Q5_K_P",
            approx_vram_gb=20.2,
            supports_vision=True,
            engines=["llamacpp", "ollama"],
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.0,
            ctx_size=16384,
            kv_cache_type="q8_0",
            llama_extra_args=["--no-mmproj-offload", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0", "-np", "1"],
            llama_fallback_no_draft=True,
            ollama_modelfile_directives=[
                "PARAMETER temperature 1.0",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
                "PARAMETER min_p 0.0",
                "PARAMETER repeat_penalty 1.0",
            ],
            readme_notes="Tier 3b External HDD Custom README (20.2 GB): Official Qwen3.8 thinking sampler + embedded MTP + CPU mmproj + q8_0 KV + 16K ctx for single 24 GiB RTX 3090.",
        ),
    ]

    incompatible: list[IncompatibleModelNote] = [
        IncompatibleModelNote(
            folder_or_name="alesha-pro_Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
            reason="Missing split shard 2 (`*-00002-of-00002.gguf` / `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf`). Only shard 1 (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, 15.47 GiB, split 0/2) is present on disk.",
            detected_files="Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf (15.47 GiB), mmproj-F16.gguf, dflash2-q4_0-sel4.pack, Strata source repo",
            remediation="Download `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (11.52 GB) and symlink it to `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf` (or build the bundled Strata engine).",
        ),
        IncompatibleModelNote(
            folder_or_name="Qwen3.8-9b-uncensored",
            reason="Incomplete/truncated GGUF download: `Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf` is 2.55 GiB on disk while its GGUF tensor table expects ~9.5 GiB (EOF before tensor data end).",
            detected_files="Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf (2.55 GiB TRUNCATED), mmproj-f16.gguf (0.86 GiB OK)",
            remediation="Re-download `Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf` (or Q4_K_M / Q6_K) via `hf download`.",
        ),
        IncompatibleModelNote(
            folder_or_name="prism-ml_Ternary-Bonsai-2-27B-gguf",
            reason="Contains only custom PrismML tensor types `PQ2_0` (ttype=142) and `PTQ1_0` (ttype=143). Per PrismML README, stock llama.cpp and Ollama reject both as unknown tensor types.",
            detected_files="Ternary-Bonsai-2-27B-PQ2_0.gguf (6.71 GiB), Ternary-Bonsai-2-27B-PTQ1_0.gguf (5.54 GiB), mmproj-BF16/Q8_0",
            remediation="Install/build the `PrismML-Eng/llama.cpp` fork binary and point `--binary-path` to it (note: Bonsai 2.5 27B `Q2_0` DOES run on stock llama.cpp b13026 & Ollama 0.40.14 and IS benchmarked!).",
        ),
        IncompatibleModelNote(
            folder_or_name="amd_instella",
            reason="Architecture `instella-moe` (`amd.Instella-MoE-16B-A3B-Think.f16.gguf.Q2_K.gguf`) is not implemented in installed llama.cpp b13026 or Ollama 0.40.14.",
            detected_files="amd.Instella-MoE-16B-A3B-Think.f16.gguf.Q2_K.gguf (6.07 GiB, arch=instella-moe)",
            remediation="Requires an upstream llama.cpp/vLLM build adding `instella-moe` support.",
        ),
        IncompatibleModelNote(
            folder_or_name="LMF2.5 (350M & 1.2B files)",
            reason="Excluded per >=2B parameter filter (2.6B and 8B-A1B models in the same folder ARE benchmarked).",
            detected_files="LFM2.5-350M-Uncensored.i1-Q6_K.gguf, LFM2.5-1.2B-Thinking-...Q8_0.gguf",
            remediation="Pass explicit filter if sub-2B models are desired later.",
        ),
    ]
    return models, incompatible


def load_local_env() -> dict[str, str]:
    env_vals: dict[str, str] = {}
    if LOCAL_ENV_FILE.is_file():
        for raw in LOCAL_ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            env_vals[k] = v
    for k in (
        "GGUF_BASE_DIR",
        "EXT_GGUF_BASE_DIR",
        "VISION_IMAGE_DIR",
        "BENCH_OUTPUT_DIR",
        "GPU_MATCH_NAME",
        "LLAMA_SERVER_BIN",
        "OLLAMA_BIN",
    ):
        if os.environ.get(k):
            env_vals[k] = os.environ[k]
    return env_vals


def clean_offline_env() -> dict[str, str]:
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    env.update(
        {
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "OPENCODE_DISABLE_AUTOCOMPACT": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
            "OPENCODE_DISABLE_SHARE": "1",
            "OPENCODE_DISABLE_CLAUDE_CODE": "1",
            "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OLLAMA_NO_CLOUD": "1",
            "DO_NOT_TRACK": "1",
        }
    )
    return env


def detect_target_gpu(match_substr: str) -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,pci.bus_id,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and match_substr.lower() in parts[1].lower():
            return {
                "index": int(parts[0]),
                "name": parts[1],
                "uuid": parts[2],
                "vram_mib": int(float(parts[3])),
                "pci_bus_id": parts[4],
                "power_limit_w": parts[5] if len(parts) > 5 else "?",
                "temp_c": parts[6] if len(parts) > 6 else "?",
            }
    return None


def verify_cuda_usable(gpu: dict[str, Any], env: dict[str, str]) -> tuple[bool, str]:
    """
    Verify CUDA actually initializes on the target GPU via `llama-server --list-devices`
    so an NVRM Xid 79 / detached eGPU state never causes silent slow CPU fallback.
    """
    probe_env = env.copy()
    probe_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    probe_env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    llama_bin = shutil.which("llama-server", path=probe_env.get("PATH"))
    if not llama_bin:
        return True, "llama-server not on PATH (skipped CUDA probe)"
    bin_dir = str(Path(llama_bin).parent)
    existing_ld = probe_env.get("LD_LIBRARY_PATH", "")
    probe_env["LD_LIBRARY_PATH"] = f"{bin_dir}:{existing_ld}" if existing_ld else bin_dir
    try:
        r = subprocess.run(
            [llama_bin, "--list-devices"],
            env=probe_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        combined = (r.stdout + "\n" + r.stderr).strip()
        if "CUDA0" in combined or gpu["name"].split()[0] in combined:
            return True, "CUDA0 initialized cleanly"
        return False, f"CUDA probe did not detect GPU ({combined[-220:]})"
    except Exception as e:
        return False, f"CUDA probe exception: {e}"
def tool_version(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        txt = (r.stdout or r.stderr).strip().splitlines()
        return txt[0].strip() if txt else "unknown"
    except Exception as e:
        return f"unavailable ({e})"


def toml_escape(s: str) -> str:
    return json.dumps(s)


def build_recipe_toml(
    spec: ModelSpec,
    engine: str,
    gpu: dict[str, Any],
    gguf_base: Path,
    ollama_tag_override: str | None = None,
    ollama_models_dir: Path | None = None,
    use_fallback_no_draft: bool = False,
) -> tuple[str, dict[str, Any]]:
    """
    Generate a single-target `recipes.toml` for `llm-bench run --recipes-file ...`
    strictly pinned to the single target GPU (RTX 3090) with author-recommended settings.
    """
    gpu_profile = "rtx3090"
    gpu_cfg = {
        "profile_name": gpu_profile,
        "mode": "single",
        "gpu_indices": [gpu["index"]],
        "gpu_uuids": [gpu["uuid"]],
        "main_gpu": 0,
        "split_mode": "none",
        "sched_spread": False,
        "gpu_overhead_mib": 256,
        "flash_attention": True,
        "kv_cache_type": spec.kv_cache_type,
        "num_parallel": 1,
    }
    sampling = {
        "temperature": spec.temperature,
        "top_p": spec.top_p,
        "max_tokens": 1536,
        "seed": 42,
    }
    if spec.top_k is not None:
        sampling["top_k"] = spec.top_k
    if spec.min_p is not None:
        sampling["min_p"] = spec.min_p
    if spec.repeat_penalty is not None:
        sampling["repeat_penalty"] = spec.repeat_penalty
    if spec.presence_penalty is not None:
        sampling["presence_penalty"] = spec.presence_penalty

    lines: list[str] = ["[[targets]]"]
    effective_model_id = (
        ollama_tag_override
        if (engine == "ollama" and ollama_tag_override)
        else (spec.ollama_tag if spec.source_kind == "ollama_existing" and spec.ollama_tag else spec.slug)
    )
    lines.append(f"id = {toml_escape(f'{engine}:{spec.slug}:{gpu_profile}')}")
    lines.append(f"config_name = {toml_escape(gpu_profile)}")
    lines.append(f"model_id = {toml_escape(effective_model_id)}")
    lines.append(f"supports_vision = {'true' if spec.supports_vision else 'false'}")
    lines.append(f"notes = {toml_escape(spec.readme_notes)}")
    lines.append("")

    lines.append("[targets.sampling]")
    for k, v in sampling.items():
        lines.append(f"{k} = {json.dumps(v)}")
    lines.append("")

    lines.append("[targets.gpu_config]")
    for k, v in gpu_cfg.items():
        lines.append(f"{k} = {json.dumps(v)}")
    lines.append("")

    recipe_meta: dict[str, Any] = {
        "engine": engine,
        "model_id": effective_model_id,
        "sampling": sampling,
        "gpu_config": gpu_cfg,
    }

    if engine == "llamacpp":
        if spec.source_kind == "ollama_existing":
            model_source = f"ollama://{spec.ollama_tag}"
            mmproj_abs: Path | None = None
            draft_abs: Path | None = None
        else:
            assert spec.gguf_rel_path is not None
            model_source = str(gguf_base / spec.gguf_rel_path)
            mmproj_abs = (gguf_base / spec.mmproj_rel_path) if spec.mmproj_rel_path else None
            draft_abs = (
                None
                if use_fallback_no_draft
                else ((gguf_base / spec.draft_rel_path) if spec.draft_rel_path else None)
            )

        extra_args = list(spec.llama_extra_args)
        if use_fallback_no_draft:
            filtered: list[str] = []
            skip_next = False
            for a in extra_args:
                if skip_next:
                    skip_next = False
                    continue
                if a in ("--spec-type", "--spec-draft-n-max", "--spec-draft-p-min", "-ngld"):
                    skip_next = True
                    continue
                filtered.append(a)
            extra_args = filtered

        # Ensure server-level sampling defaults match README recommendations for external harnesses too
        def ensure_flag(flag: str, val: str) -> None:
            if flag not in extra_args:
                extra_args.extend([flag, val])

        if not spec.use_engine_defaults:
            ensure_flag("--temp", str(spec.temperature))
            ensure_flag("--top-p", str(spec.top_p))
            if spec.top_k is not None:
                ensure_flag("--top-k", str(spec.top_k))
            if spec.min_p is not None:
                ensure_flag("--min-p", str(spec.min_p))
            if spec.repeat_penalty is not None:
                ensure_flag("--repeat-penalty", str(spec.repeat_penalty))
            if spec.presence_penalty is not None:
                ensure_flag("--presence-penalty", str(spec.presence_penalty))
        if "-np" not in extra_args:
            extra_args.extend(["-np", "1"])
        # Prevent thinking models from accumulating all prior turns' <think> traces across
        # multi-step coding agent loops (matches Ollama behavior and avoids 32K context overflow).
        if "--no-reasoning-preserve" not in extra_args:
            extra_args.append("--no-reasoning-preserve")

        lines.append("[targets.recipe]")
        lines.append('type = "llama_cpp"')
        lines.append(f"model_source = {toml_escape(model_source)}")
        if mmproj_abs is not None:
            lines.append(f"mmproj_path = {toml_escape(str(mmproj_abs))}")
        if draft_abs is not None:
            lines.append(f"spec_draft_model = {toml_escape(str(draft_abs))}")
        lines.append("n_gpu_layers = 99")
        effective_ctx = max(spec.ctx_size, 49152) if spec.approx_vram_gb <= 12.5 else spec.ctx_size
        lines.append(f"ctx_size = {effective_ctx}")
        lines.append("batch_size = 2048")
        lines.append("ubatch_size = 512")
        lines.append('flash_attn = "on"')
        lines.append(f"cache_type_k = {toml_escape(spec.kv_cache_type)}")
        lines.append(f"cache_type_v = {toml_escape(spec.kv_cache_type)}")
        lines.append("main_gpu = 0")
        lines.append('split_mode = "none"')
        load_mode_val = "mmap" if "--lazy-mode" in extra_args else "auto"
        lines.append(f"load_mode = {toml_escape(load_mode_val)}")
        lines.append("jinja = true")
        lines.append("no_warmup = true")
        lines.append(f"extra_args = {json.dumps(extra_args)}")
        lines.append("port = 0")
        recipe_meta["llama_ctx"] = effective_ctx
        recipe_meta["llama_kv"] = spec.kv_cache_type
        recipe_meta["llama_extra_args"] = extra_args
        recipe_meta["has_mmproj"] = mmproj_abs is not None or spec.supports_vision
        recipe_meta["has_draft"] = draft_abs is not None
    else:
        lines.append("[targets.recipe]")
        lines.append('type = "ollama"')
        lines.append('base_url = "http://127.0.0.1:11434"')
        effective_ctx = max(spec.ctx_size, 49152) if spec.approx_vram_gb <= 12.5 else spec.ctx_size
        lines.append(f"num_ctx = {effective_ctx}")
        lines.append('keep_alive = "5m"')
        lines.append("flush_after_model = true")
        lines.append("spawn_isolated_server = true")
        if ollama_models_dir is not None:
            lines.append(f"models_dir = {toml_escape(str(ollama_models_dir))}")
        recipe_meta["ollama_num_ctx"] = effective_ctx
        recipe_meta["ollama_kv"] = spec.kv_cache_type
        recipe_meta["ollama_directives"] = spec.ollama_modelfile_directives
        recipe_meta["ephemeral_import"] = spec.source_kind in ("local_gguf", "ext_gguf")

    return "\n".join(lines) + "\n", recipe_meta


def resolve_gguf_root(spec: ModelSpec, gguf_base: Path, ext_gguf_base: Path | None) -> Path:
    """Return the configured base directory for either internal NVMe (`local_gguf`) or external HDD (`ext_gguf`)."""
    if spec.source_kind == "ext_gguf":
        if ext_gguf_base is None:
            raise FileNotFoundError("EXT_GGUF_BASE_DIR is not configured in .local-bench-env or environment")
        return ext_gguf_base
    return gguf_base


def wake_external_hdd_file(
    file_path: Path,
    log_fn,
    max_wait_s: int = 240,
    poll_interval_s: float = 3.0,
) -> tuple[bool, str]:
    """
    Gently wake a spun-down external HDD (Tier 3) and confirm sequential readability
    before launching llama-server or importing into Ollama so cold disk spin-up does not
    cause spurious load failures.
    """
    t0 = time.time()
    attempt = 0
    last_err = "file not found"
    while True:
        attempt += 1
        try:
            if file_path.is_file():
                with open(file_path, "rb") as f:
                    header = f.read(4 * 1024 * 1024)
                if len(header) >= 4 and header[:4] == b"GGUF":
                    elapsed = time.time() - t0
                    if elapsed >= 2.0 or attempt > 1:
                        log_fn(
                            f"External HDD ready for {file_path.name} after {elapsed:.1f}s "
                            f"(attempts={attempt}, read {len(header)/1024**2:.1f} MiB)"
                        )
                    return True, f"ready in {elapsed:.1f}s"
                last_err = f"unexpected GGUF header ({header[:4]!r})"
            else:
                last_err = f"waiting for external HDD mount/file: {file_path.name}"
        except OSError as e:
            last_err = f"I/O wait while spinning up external HDD: {e}"

        elapsed = time.time() - t0
        if elapsed >= max_wait_s:
            return False, f"timed out after {elapsed:.1f}s ({last_err})"
        if attempt == 1 or attempt % 5 == 0:
            log_fn(f"Waiting for external HDD spin-up ({elapsed:.0f}s/{max_wait_s}s): {last_err}")
        time.sleep(poll_interval_s)


def create_ephemeral_ollama_store(
    spec: ModelSpec,
    gguf_base: Path,
    tmp_root: Path,
    env: dict[str, str],
    log_fn,
) -> tuple[Path, str]:
    """
    Create a temporary isolated OLLAMA_MODELS directory and import the local GGUF (+ optional mmproj)
    once so all suites for this model run without repeated 10-30 GB file hashing, then caller removes it.
    """
    assert spec.gguf_rel_path is not None
    gguf_path = gguf_base / spec.gguf_rel_path
    mmproj_path = (gguf_base / spec.mmproj_rel_path) if spec.mmproj_rel_path else None
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")

    needed = gguf_path.stat().st_size + (mmproj_path.stat().st_size if mmproj_path and mmproj_path.is_file() else 0)
    tmp_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(tmp_root).free
    safety_bytes = 15 * 1024**3
    if free_bytes < needed + safety_bytes:
        raise RuntimeError(
            f"Insufficient free disk space for temporary Ollama import of {spec.slug}: "
            f"free={free_bytes/1024**3:.1f} GiB < needed+15GiB={(needed+safety_bytes)/1024**3:.1f} GiB"
        )

    store_dir = tmp_root / f"ollama_tmp_{spec.slug}_{os.getpid()}"
    if store_dir.exists():
        shutil.rmtree(store_dir, ignore_errors=True)
    store_dir.mkdir(parents=True, exist_ok=True)

    tag = f"bench-{spec.slug}:latest"
    modelfile = store_dir / "Modelfile"
    mf_lines = [f"FROM {gguf_path}"]
    if mmproj_path and mmproj_path.is_file():
        mf_lines.append(f"FROM {mmproj_path}")
    for d in spec.ollama_modelfile_directives:
        if d.strip():
            mf_lines.append(d.strip())
    modelfile.write_text("\n".join(mf_lines) + "\n", encoding="utf-8")

    # Spin up CPU-only ephemeral `ollama serve` solely to run `ollama create` cleanly without GPU contention
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv_env = env.copy()
    srv_env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    srv_env["OLLAMA_MODELS"] = str(store_dir)
    srv_env["OLLAMA_VULKAN"] = "0"
    srv_env["OLLAMA_NO_CLOUD"] = "1"
    srv_env["CUDA_VISIBLE_DEVICES"] = ""

    srv_log = open(store_dir / "import_serve.log", "w", encoding="utf-8")
    srv = subprocess.Popen(["ollama", "serve"], env=srv_env, stdout=subprocess.DEVNULL, stderr=srv_log)
    try:
        ready = False
        for _ in range(60):
            if srv.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=1).read()
                ready = True
                break
            except Exception:
                time.sleep(0.2)
        if not ready:
            raise RuntimeError("Temporary ollama serve failed to start for GGUF import")

        t0 = time.time()
        import_timeout = 900 if spec.source_kind == "ext_gguf" else 600
        log_fn(f"Importing {spec.slug} ({needed/1024**3:.2f} GiB) into ephemeral Ollama store -> {tag}")
        cr = subprocess.run(
            ["ollama", "create", tag, "-f", str(modelfile)],
            env=srv_env,
            capture_output=True,
            text=True,
            timeout=import_timeout,
        )
        if cr.returncode != 0:
            err = (cr.stderr + "\n" + cr.stdout).strip()
            raise RuntimeError(f"ollama create failed (rc={cr.returncode}): {err[-400:]}")
        log_fn(f"Imported {tag} in {time.time() - t0:.1f}s (will delete immediately after model finishes)")
        return store_dir, tag
    except Exception:
        shutil.rmtree(store_dir, ignore_errors=True)
        raise
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        srv_log.close()


def verify_coding_workspace(suite_key: str, workspace_dir: Path) -> dict[str, Any]:
    """Automated offline verification of generated coding agent project files."""
    res: dict[str, Any] = {
        "exists": workspace_dir.is_dir(),
        "files": [],
        "js_syntax_ok": None,
        "verify_script_ok": None,
        "summary": "missing",
    }
    if not workspace_dir.is_dir():
        return res
    ignored = {"opencode.json", ".opencode.json", "BENCHMARK_PROMPT.md"}
    files = sorted(
        str(p.relative_to(workspace_dir))
        for p in workspace_dir.rglob("*")
        if p.is_file() and p.name not in ignored and ".git" not in p.parts
    )
    res["files"] = files
    js_files = [f for f in files if f.endswith((".js", ".mjs"))]
    if js_files:
        all_ok = True
        for jf in js_files:
            r = subprocess.run(
                ["node", "--check", str(workspace_dir / jf)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if r.returncode != 0:
                all_ok = False
        res["js_syntax_ok"] = all_ok
    if suite_key == "circuit" and (workspace_dir / "verify.mjs").is_file():
        try:
            r = subprocess.run(
                ["node", "verify.mjs"],
                cwd=str(workspace_dir),
                capture_output=True,
                text=True,
                timeout=20,
            )
            res["verify_script_ok"] = r.returncode == 0
        except Exception:
            res["verify_script_ok"] = False

    has_html = "index.html" in files
    parts = [f"{len(files)} files", "HTML_OK" if has_html else "NO_HTML"]
    if res["js_syntax_ok"] is True:
        parts.append("JS_OK")
    elif res["js_syntax_ok"] is False:
        parts.append("JS_ERR")
    if res["verify_script_ok"] is True:
        parts.append("VERIFY_PASS")
    elif res["verify_script_ok"] is False:
        parts.append("VERIFY_FAIL")
    res["summary"] = " | ".join(parts)
    return res


def slugify_rs(text: str, max_len: int) -> str:
    """Mirror bench_core::slugify_unique for locating hierarchical output directories."""
    import hashlib

    def basic(s: str, lim: int) -> str:
        out: list[str] = []
        last_dash = False
        for ch in s:
            if ch.isascii() and ch.isalnum():
                out.append(ch.lower())
                last_dash = False
            elif not last_dash and out:
                out.append("-")
                last_dash = True
            if len(out) >= lim:
                break
        return "".join(out).strip("-")

    full = basic(text, 10_000)
    if len(full) <= max_len:
        return full
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:6]
    prefix = basic(text, max(0, max_len - 7))
    return f"{prefix}-{h}" if prefix else h


def write_reproducibility_docs(
    run_dir: Path,
    run_id: str,
    gpu: dict[str, Any] | None,
    models: list[ModelSpec],
    incompatible: list[IncompatibleModelNote],
    selected_suites: list[str],
    args: argparse.Namespace,
) -> None:
    """Write complete sanitized REPRODUCIBILITY.md and reproducibility_master.json."""
    suite_files = {
        "text": SUITES_DIR / "rtx3090_text_long.toml",
        "if_eval": SUITES_DIR / "rtx3090_instruction_following.toml",
        "vision": SUITES_DIR / "rtx3090_vision.toml.template",
        "solar3d": SUITES_DIR / "rtx3090_agent_solar_3d.toml",
        "circuit": SUITES_DIR / "rtx3090_agent_circuit_lab.toml",
    }
    prompt_texts: dict[str, str] = {}
    for k, p in suite_files.items():
        if p.is_file():
            prompt_texts[k] = p.read_text(encoding="utf-8")

    env_versions = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_id": run_id,
        "target_gpu": {k: v for k, v in gpu.items() if k != "uuid"} if gpu else {"match": args.gpu_match},
        "llama_server_version": tool_version(["llama-server", "--version"]),
        "ollama_version": tool_version(["ollama", "--version"]),
        "node_version": tool_version(["node", "--version"]),
        "selected_suites": selected_suites,
        "project_timeout_secs": args.project_timeout,
        "cooldown_ms": args.cooldown_ms,
    }

    master_json = {
        "environment": env_versions,
        "models": [asdict(m) for m in models],
        "incompatible_or_excluded": [asdict(x) for x in incompatible],
        "prompt_suites_raw_toml": prompt_texts,
    }
    (run_dir / "reproducibility_master.json").write_text(
        json.dumps(master_json, indent=2), encoding="utf-8"
    )

    md: list[str] = [
        f"# Reproducibility & Configuration Manifest (`{run_id}`)",
        "",
        f"- **Generated (UTC)**: `{env_versions['generated_at_utc']}`",
        f"- **Target GPU (Strict Single-GPU Isolation)**: `{gpu['name'] if gpu else args.gpu_match}` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, NVML UUID isolation, `OLLAMA_VULKAN=0`)",
        f"- **`llama-server`**: `{env_versions['llama_server_version']}`",
        f"- **`ollama`**: `{env_versions['ollama_version']}`",
        f"- **`node`**: `{env_versions['node_version']}`",
        f"- **Suites**: `{', '.join(selected_suites)}`",
        f"- **Harnesses**: `direct` (Text, Instruction Following 20 EN + 10 VI, Vision), `opencode` + `zed-acp` (Solar 3D & Circuit Lab, timeout `{args.project_timeout}s`)",
        f"- **Execution Order Policy**: Tier 1 standard compatible models (small -> big), then Tier 2a subfolder-README models using DEFAULT `llama.cpp`/`ollama` settings (small -> big), then Tier 2b custom README recipes (small -> big), then Tier 3a/3b external-HDD models (`EXT_GGUF_BASE_DIR`, default-first then custom, small -> big, with HDD spin-up warmup). Never runs Strata or any script that downloads external checkpoints.",
        f"- **Offline Hardening**: `OPENCODE_DISABLE_AUTOUPDATE=1`, `OPENCODE_DISABLE_MODELS_FETCH=1`, `OPENCODE_DISABLE_LSP_DOWNLOAD=1`, `OPENCODE_DISABLE_DEFAULT_PLUGINS=1`, `HF_HUB_OFFLINE=1`",
        "",
        "## 1. Benchmark Model Catalog & Execution Order",
        "",
        "| Order | Tier | Model | Source | Arch | Quant | Est VRAM | Vision | Engines | Ctx / KV | Sampling | Special Flags / Notes |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | ---: | :---: | :--- | :--- | :--- | :--- |",
    ]
    for idx, m in enumerate(models, 1):
        samp_parts = ["engine-default"] if m.use_engine_defaults else [f"T={m.temperature}", f"top_p={m.top_p}"]
        if not m.use_engine_defaults:
            if m.top_k is not None:
                samp_parts.append(f"top_k={m.top_k}")
            if m.min_p is not None:
                samp_parts.append(f"min_p={m.min_p}")
            if m.repeat_penalty is not None:
                samp_parts.append(f"rep={m.repeat_penalty}")
        extra_summary = " ".join(m.llama_extra_args) if m.llama_extra_args else "-"
        md.append(
            f"| {idx} | `{m.tier}` | `{m.display_name}` | `{m.source_kind}` | `{m.architecture}` | `{m.quantization}` | "
            f"{m.approx_vram_gb:.1f} GB | {'Yes' if m.supports_vision else 'No'} | "
            f"`{', '.join(m.engines)}` | `{m.ctx_size}` / `{m.kv_cache_type}` | "
            f"`{', '.join(samp_parts)}` | `{extra_summary}` — {m.readme_notes} |"
        )

    md.extend(
        [
            "",
            "## 2. Preflight Compatibility Audit (Incomplete / Fork-Only / Excluded Models)",
            "",
            "| Folder / Model | Status & Root Cause | Detected Files | Remediation |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for inc in incompatible:
        md.append(
            f"| `{inc.folder_or_name}` | {inc.reason} | `{inc.detected_files}` | {inc.remediation} |"
        )

    md.extend(
        [
            "",
            "## 3. Exact Reproducible CLI & Resume Commands",
            "",
            "```bash",
            "# Run or resume the complete offline RTX 3090 benchmark suite:",
            f"python3 scripts/run_offline_rtx3090_suite.py --run-id {run_id}",
            "",
            "# Resume and also retry any previously failed/timed-out jobs:",
            f"python3 scripts/run_offline_rtx3090_suite.py --run-id {run_id} --retry-failed",
            "```",
            "",
            "## 4. Exact Verbatim Prompt Suites",
            "",
        ]
    )
    for k, body in prompt_texts.items():
        md.extend([f"### Suite: `{k}`", "", "```toml", body.strip(), "```", ""])

    (run_dir / "REPRODUCIBILITY.md").write_text("\n".join(md), encoding="utf-8")


def render_master_report(
    run_dir: Path,
    run_id: str,
    progress: dict[str, Any],
    models: list[ModelSpec],
    incompatible: list[IncompatibleModelNote],
) -> None:
    """Incrementally render benchmark-outputs/runs/<run_id>/MASTER_REPORT.md after every job."""
    jobs: dict[str, Any] = progress.get("jobs", {})
    counts = {"succeeded": 0, "failed": 0, "skipped": 0, "partial": 0}
    for j in jobs.values():
        st = j.get("status", "failed")
        counts[st] = counts.get(st, 0) + 1

    tier_by_slug = {m.slug: m.tier for m in models}
    order_by_slug = {m.slug: idx for idx, m in enumerate(models)}

    def job_sort_key(item: tuple[str, Any]) -> tuple[int, str, str]:
        _, j = item
        return (order_by_slug.get(j.get("model_slug", ""), 999), j.get("engine", ""), j.get("suite", ""))

    lines: list[str] = [
        f"# RTX 3090 Single-GPU Master Benchmark Report (`{run_id}`)",
        "",
        f"- **Last Updated (UTC)**: `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        f"- **Job Progress**: `{len(jobs)}/{progress.get('total_planned_jobs', 0)}` recorded "
        f"(succeeded={counts['succeeded']}, partial={counts['partial']}, failed={counts['failed']}, skipped={counts['skipped']})",
        f"- **Reproducibility & Exact Prompts/Configs**: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)",
        f"- **Raw Per-Trial Leaderboard**: [summary.md](summary.md)",
        "",
        "## 1. Direct Inference Throughput & Efficiency (Text, Instruction-Following & Vision)",
        "",
        "| Model | Tier | Engine | Suite | Status | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Cold Load (ms) | Peak VRAM (MiB) | Eff (tok/J) | Non-Sel GPU ΔVRAM |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for jkey, j in sorted(jobs.items(), key=job_sort_key):
        if j.get("suite") not in ("text", "if_eval", "vision"):
            continue
        m = j.get("metrics", {})
        eff_s = f"{m['tok_per_joule']:.2f}" if m.get("tok_per_joule") is not None else "-"
        iso_s = f"{m['non_sel_vram_delta']:.1f}" if m.get("non_sel_vram_delta") is not None else "-"
        tier_s = tier_by_slug.get(j["model_slug"], "-")
        lines.append(
            f"| `{j['model_slug']}` | `{tier_s}` | `{j['engine']}` | `{j['suite']}` | `{j['status']}` | "
            f"{m.get('decode_tps', 0.0):.1f} | {m.get('prefill_tps', 0.0):.1f} | "
            f"{m.get('ttft_ms', 0.0):.0f} | {m.get('cold_load_ms', 0.0):.0f} | "
            f"{m.get('peak_vram_mib', 0.0):.0f} | {eff_s} | {iso_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. Verifiable Instruction Following (20 English + 10 Vietnamese — Zero System Residuals)",
            "",
            "| Model | Tier | Engine | Status | Overall | English (20) | Vietnamese (10) | Pass Rate | Decode (tok/s) | Naked-Eye Q&A Log |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for jkey, j in sorted(jobs.items(), key=job_sort_key):
        if j.get("suite") != "if_eval":
            continue
        ife = j.get("if_eval") or {}
        m = j.get("metrics", {})
        tier_s = tier_by_slug.get(j["model_slug"], "-")
        if ife:
            ov = f"**{ife.get('total_passed', 0)}/{ife.get('total_prompts', 30)}**"
            en = f"{ife.get('en_passed', 0)}/{ife.get('en_total', 20)}"
            vi = f"{ife.get('vi_passed', 0)}/{ife.get('vi_total', 10)}"
            pct = f"{ife.get('pass_rate_pct', 0.0):.1f}%"
            rel_qa = ife.get("rel_qa_md", "")
            qa_link = f"[`instruction_following_qa.md`]({rel_qa})" if rel_qa else "-"
        else:
            ov, en, vi, pct, qa_link = "-", "-", "-", "-", "-"
        lines.append(
            f"| `{j['model_slug']}` | `{tier_s}` | `{j['engine']}` | `{j['status']}` | "
            f"{ov} | {en} | {vi} | {pct} | {m.get('decode_tps', 0.0):.1f} | {qa_link} |"
        )

    lines.extend(
        [
            "",
            "## 3. Coding Agent Projects (`opencode` & `zed-acp`) — Complexity Comparison",
            "",
            "| Model | Tier | Engine | Project | Harness | Status | Wall (s) | Decode (tok/s) | Prefill (tok/s) | Verification | Workspace Output |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for jkey, j in sorted(jobs.items(), key=job_sort_key):
        if j.get("suite") not in ("solar3d", "circuit"):
            continue
        tier_s = tier_by_slug.get(j["model_slug"], "-")
        for hname, hres in j.get("harness_results", {}).items():
            rel_ws = hres.get("rel_workspace", "-")
            link = f"[`workspace/`]({rel_ws})" if rel_ws != "-" else "-"
            lines.append(
                f"| `{j['model_slug']}` | `{tier_s}` | `{j['engine']}` | `{j['suite']}` | `{hname}` | "
                f"`{hres.get('status', j['status'])}` | {hres.get('wall_s', 0.0):.1f} | "
                f"{hres.get('decode_tps', 0.0):.1f} | {hres.get('prefill_tps', 0.0):.1f} | "
                f"`{hres.get('verify_summary', '-')}` | {link} |"
            )

    lines.extend(
        [
            "",
            "## 4. Navigation Tree",
            "",
            "All trial outputs are stored cleanly right under this directory:",
            "```text",
            "models/<model>/<engine>/rtx3090/<harness>/<task>/workspace/",
            "models/<model>/<engine>/rtx3090/direct/instruction_following_qa.md",
            "```",
            "- Open any coding agent output directly in a browser via `index.html`.",
            "- Re-verify any Circuit Lab build via `node verify.mjs` inside its `workspace/` directory.",
            "- Open any model's `instruction_following_qa.md` to inspect all 30 English + Vietnamese prompts & verbatim outputs.",
            "",
            "## 5. Preflight Excluded / Incompatible Models",
            "",
        ]
    )
    for inc in incompatible:
        lines.append(f"- **`{inc.folder_or_name}`**: {inc.reason}")

    tmp = run_dir / "MASTER_REPORT.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(run_dir / "MASTER_REPORT.md")


def load_progress(path: Path, run_id: str, total_jobs: int) -> dict[str, Any]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        data["total_planned_jobs"] = total_jobs
        return data
    return {
        "run_id": run_id,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_planned_jobs": total_jobs,
        "jobs": {},
    }


def save_progress(run_dir: Path, progress: dict[str, Any], latest_entry: dict[str, Any] | None = None) -> None:
    progress["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = run_dir / "master_progress.json.tmp"
    tmp.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    tmp.replace(run_dir / "master_progress.json")
    if latest_entry is not None:
        with open(run_dir / "master_progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(latest_entry) + "\n")


def extract_suite_metrics_from_metadata(
    run_dir: Path,
    model_slug_fs: str,
    engine: str,
    suite_key: str,
    harnesses: list[str],
) -> dict[str, Any]:
    """Compute exact per-suite metrics directly from the trial metadata.json files for this job."""
    prompt_slugs_by_suite = {
        "text": ["rust-ring-buffer", "gpu-kv-cache-essay", "rate-limiter-design"],
        "if_eval": [pid.replace("_", "-") for pid in ALL_IF_IDS],
        "vision": ["vision-tea-room", "vision-canal-parasol", "vision-fan-portrait-json"],
        "solar3d": ["solar-system-3d"],
        "circuit": ["circuit-logic-lab"],
    }
    slugs = prompt_slugs_by_suite.get(suite_key, [])
    trials: list[dict[str, Any]] = []
    for h in harnesses:
        for ps in slugs:
            mf = run_dir / "models" / model_slug_fs / engine / "rtx3090" / h / ps / "metadata.json"
            if mf.is_file():
                try:
                    trials.append(json.loads(mf.read_text(encoding="utf-8")))
                except Exception:
                    pass
    if not trials:
        return {}
    attempted = len(trials)
    succeeded = [t for t in trials if t.get("status") == "succeeded"]
    dec_tok = sum(t.get("metrics", {}).get("completion_tokens", 0) for t in succeeded)
    dec_ms = sum(t.get("metrics", {}).get("decode_duration_ms", 0.0) for t in succeeded)
    pre_tok = sum(t.get("metrics", {}).get("prompt_tokens", 0) for t in succeeded)
    pre_ms = sum(t.get("metrics", {}).get("prefill_duration_ms", 0.0) for t in succeeded)
    ttfts = [t.get("metrics", {}).get("ttft_ms", 0.0) for t in succeeded if t.get("metrics", {}).get("ttft_ms", 0.0) > 0]
    loads = [t.get("metrics", {}).get("load_duration_ms", 0.0) for t in trials if t.get("metrics", {}).get("load_duration_ms", 0.0) > 0]
    vram_peak = max((t.get("telemetry", {}).get("total_vram_peak_mib", 0.0) for t in trials), default=0.0)
    energies = [t.get("telemetry", {}).get("total_energy_joules") for t in succeeded if t.get("telemetry", {}).get("total_energy_joules")]
    non_sel = [
        t.get("metrics", {}).get("non_selected_gpu_max_vram_delta_mib")
        for t in trials
        if t.get("metrics", {}).get("non_selected_gpu_max_vram_delta_mib") is not None
    ]
    total_e = sum(energies) if energies else 0.0
    tok_per_j = (dec_tok / total_e) if (total_e > 0 and dec_tok > 0) else None
    return {
        "decode_tps": (dec_tok / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0,
        "prefill_tps": (pre_tok / (pre_ms / 1000.0)) if pre_ms > 0 else 0.0,
        "ttft_ms": (sum(ttfts) / len(ttfts)) if ttfts else 0.0,
        "cold_load_ms": max(loads) if loads else 0.0,
        "peak_vram_mib": vram_peak,
        "tok_per_joule": tok_per_j,
        "non_sel_vram_delta": max(non_sel) if non_sel else None,
        "trials_succeeded": len(succeeded),
        "trials_attempted": attempted,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline-safe resumable RTX 3090 full benchmark suite")
    parser.add_argument("--run-id", default="rtx3090-full-suite", help="Deterministic run directory name")
    parser.add_argument("--gpu-match", default=None, help="Target GPU name substring (default: RTX 3090)")
    parser.add_argument("--models", default="", help="Comma-separated subset of model slugs to run")
    parser.add_argument("--engines", default="llamacpp,ollama", help="Comma-separated engines (llamacpp,ollama)")
    parser.add_argument("--suites", default="text,if_eval,vision,solar3d,circuit", help="Comma-separated suites")
    parser.add_argument("--project-timeout", type=int, default=540, help="Agentic project harness timeout (s)")
    parser.add_argument("--cooldown-ms", type=int, default=5000, help="Cooldown ms between targets/sessions (helps Thunderbolt eGPU stability)")
    parser.add_argument("--fresh", action="store_true", help="Ignore prior master_progress.json")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously failed jobs on resume")
    parser.add_argument("--dry-run", action="store_true", help="Generate configs & reproducibility docs without running")
    parser.add_argument("--skip-hardware-check", action="store_true", help="Skip nvidia-smi GPU presence guard (dry-run only)")
    args = parser.parse_args()

    local_env = load_local_env()
    if args.gpu_match is None:
        args.gpu_match = local_env.get("GPU_MATCH_NAME", "RTX 3090")

    gguf_base_str = local_env.get("GGUF_BASE_DIR", "")
    ext_gguf_base_str = local_env.get("EXT_GGUF_BASE_DIR", "")
    vision_dir_str = local_env.get("VISION_IMAGE_DIR", "")
    out_root = Path(local_env.get("BENCH_OUTPUT_DIR", str(REPO_ROOT / "benchmark-outputs"))).resolve()
    run_dir = out_root / "runs" / args.run_id
    configs_dir = run_dir / "configs"
    tmp_ollama_root = out_root / ".tmp-ollama"
    run_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    # Update convenient LATEST symlink inside benchmark-outputs/
    latest_link = out_root / "LATEST"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(Path("runs") / args.run_id)
    except Exception:
        pass

    log_path = run_dir / "master.log"

    def log(msg: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    llm_bench_bin = REPO_ROOT / "target" / "release" / "llm-bench"
    if not llm_bench_bin.is_file():
        llm_bench_bin = REPO_ROOT / "target" / "debug" / "llm-bench"
    if not llm_bench_bin.is_file() and not args.dry_run:
        log("ERROR: llm-bench binary not found. Run `cargo build --release --bin llm-bench` first.")
        return 1

    env = clean_offline_env()
    if local_env.get("LLAMA_SERVER_BIN"):
        env["PATH"] = str(Path(local_env["LLAMA_SERVER_BIN"]).parent) + ":" + env.get("PATH", "")

    models, incompatible = build_model_catalog()
    req_engines = [e.strip().lower() for e in args.engines.split(",") if e.strip()]
    req_suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    if args.models.strip():
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        models = [m for m in models if m.slug in wanted or m.display_name in wanted]

    # Generate runtime vision suite TOML with substituted local image dir (kept inside gitignored configs/)
    suite_paths: dict[str, Path] = {
        "text": SUITES_DIR / "rtx3090_text_long.toml",
        "if_eval": SUITES_DIR / "rtx3090_instruction_following.toml",
        "solar3d": SUITES_DIR / "rtx3090_agent_solar_3d.toml",
        "circuit": SUITES_DIR / "rtx3090_agent_circuit_lab.toml",
    }
    if "vision" in req_suites:
        tpl = (SUITES_DIR / "rtx3090_vision.toml.template").read_text(encoding="utf-8")
        if vision_dir_str and Path(vision_dir_str).is_dir():
            rendered_vis = tpl.replace("{{VISION_IMAGE_DIR}}", vision_dir_str.rstrip("/"))
            vis_cfg = configs_dir / "rtx3090_vision.toml"
            vis_cfg.write_text(rendered_vis, encoding="utf-8")
            suite_paths["vision"] = vis_cfg
        else:
            log("WARN: VISION_IMAGE_DIR not configured or missing; vision suite will be skipped.")
            req_suites = [s for s in req_suites if s != "vision"]

    gpu = detect_target_gpu(args.gpu_match)
    write_reproducibility_docs(run_dir, args.run_id, gpu, models, incompatible, req_suites, args)
    log(f"Wrote reproducibility manifest & docs in {run_dir}")

    # Count planned (model, engine, suite) jobs
    planned_jobs = 0
    for spec in models:
        for eng in spec.engines:
            if eng not in req_engines:
                continue
            for sk in req_suites:
                if sk == "vision" and not spec.supports_vision:
                    continue
                planned_jobs += 1

    progress_file = run_dir / "master_progress.json"
    if args.fresh and progress_file.exists():
        progress_file.unlink()
    progress = load_progress(progress_file, args.run_id, planned_jobs)
    render_master_report(run_dir, args.run_id, progress, models, incompatible)

    if args.dry_run:
        log(f"DRY RUN COMPLETE: {len(models)} runnable models, {planned_jobs} planned jobs, {len(incompatible)} excluded/incompatible documented.")
        if gpu:
            log(f"Detected target GPU: GPU {gpu['index']} {gpu['name']} ({gpu['vram_mib']} MiB)")
        else:
            log(f"WARNING: Target GPU matching '{args.gpu_match}' is NOT currently detected by nvidia-smi!")
        return 0

    if not gpu and not args.skip_hardware_check:
        alert = (
            f"HARDWARE ALERT ({datetime.datetime.now().isoformat()}):\n"
            f"Target GPU matching '{args.gpu_match}' was NOT detected by `nvidia-smi`.\n"
            f"If using a Thunderbolt eGPU after an AER/Xid 79 event, reconnect the eGPU cable or reboot,\n"
            f"confirm `nvidia-smi` lists the GPU, then resume cleanly with:\n"
            f"  python3 scripts/run_offline_rtx3090_suite.py --run-id {args.run_id}\n"
        )
        (run_dir / "HARDWARE_ALERT.txt").write_text(alert, encoding="utf-8")
        log(alert)
        return 42

    if gpu and not args.skip_hardware_check:
        cuda_ok, cuda_msg = verify_cuda_usable(gpu, env)
        if not cuda_ok:
            alert = (
                f"HARDWARE ALERT ({datetime.datetime.now().isoformat()}):\n"
                f"Target GPU '{gpu['name']}' appeared in nvidia-smi, but CUDA failed to initialize:\n"
                f"  {cuda_msg}\n"
                f"Aborting cleanly (exit 42) to prevent silent CPU fallback. Reboot / replug eGPU and re-run:\n"
                f"  python3 scripts/run_offline_rtx3090_suite.py --run-id {args.run_id}\n"
            )
            (run_dir / "HARDWARE_ALERT.txt").write_text(alert, encoding="utf-8")
            log(alert)
            return 42
        log(
            f"Preflight GPU + CUDA check PASSED: GPU {gpu['index']} {gpu['name']} "
            f"(PL={gpu.get('power_limit_w', '?')}W, Temp={gpu.get('temp_c', '?')}C, {cuda_msg})"
        )

    # Clean any stale temporary Ollama directories left by prior interrupted runs
    if tmp_ollama_root.is_dir():
        shutil.rmtree(tmp_ollama_root, ignore_errors=True)

    stop_requested = False

    def handle_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        log(f"Received signal {signum}; will stop cleanly after current step and preserve checkpoint.")

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    gguf_base = Path(gguf_base_str) if gguf_base_str else Path(".")
    ext_gguf_base = Path(ext_gguf_base_str) if ext_gguf_base_str else None

    def should_skip_job(job_key: str) -> bool:
        entry = progress["jobs"].get(job_key)
        if not entry:
            return False
        st = entry.get("status")
        if st in ("succeeded", "skipped"):
            return True
        if st in ("failed", "partial") and not args.retry_failed:
            return True
        return False

    for spec in models:
        if stop_requested:
            break

        for eng in spec.engines:
            if stop_requested:
                break
            if eng not in req_engines:
                continue

            # Determine which suites still need execution for this (spec, eng)
            pending_suites = []
            for sk in req_suites:
                if sk == "vision" and not spec.supports_vision:
                    continue
                jkey = f"{spec.slug}|{eng}|{sk}"
                if not should_skip_job(jkey):
                    pending_suites.append(sk)

            if not pending_suites:
                log(f"SKIP {spec.slug} [{eng}] — all suites already completed in checkpoint")
                continue

            # Verify target GPU + CUDA are still healthy BEFORE loading / importing next model!
            live_gpu = detect_target_gpu(args.gpu_match)
            cuda_ok, cuda_msg = verify_cuda_usable(live_gpu, env) if live_gpu else (False, "missing from nvidia-smi")
            if not live_gpu or not cuda_ok:
                alert = (
                    f"HARDWARE ALERT ({datetime.datetime.now().isoformat()}):\n"
                    f"Target GPU '{args.gpu_match}' unavailable before {spec.slug} [{eng}] ({cuda_msg})!\n"
                    f"Stopping cleanly WITHOUT failing remaining models. Reconnect/reboot and re-run:\n"
                    f"  python3 scripts/run_offline_rtx3090_suite.py --run-id {args.run_id}\n"
                )
                (run_dir / "HARDWARE_ALERT.txt").write_text(alert, encoding="utf-8")
                log(alert)
                render_master_report(run_dir, args.run_id, progress, models, incompatible)
                return 42

            # Verify local/external GGUF exists (and pre-wake spinning external HDD for Tier 3!)
            model_gguf_root = gguf_base
            if spec.source_kind in ("local_gguf", "ext_gguf"):
                assert spec.gguf_rel_path is not None
                try:
                    model_gguf_root = resolve_gguf_root(spec, gguf_base, ext_gguf_base)
                except FileNotFoundError as root_err:
                    msg = str(root_err)
                    log(f"FAIL {spec.slug} [{eng}]: {msg}")
                    for sk in pending_suites:
                        jkey = f"{spec.slug}|{eng}|{sk}"
                        entry = {
                            "job_key": jkey,
                            "model_slug": spec.slug,
                            "engine": eng,
                            "suite": sk,
                            "status": "failed",
                            "error": msg,
                            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        }
                        progress["jobs"][jkey] = entry
                        save_progress(run_dir, progress, entry)
                    render_master_report(run_dir, args.run_id, progress, models, incompatible)
                    continue

                target_gguf_path = model_gguf_root / spec.gguf_rel_path
                if spec.source_kind == "ext_gguf":
                    hdd_ok, hdd_msg = wake_external_hdd_file(target_gguf_path, log, max_wait_s=240)
                    if not hdd_ok:
                        msg = f"External HDD GGUF unavailable: {spec.gguf_rel_path} ({hdd_msg})"
                        log(f"FAIL {spec.slug} [{eng}]: {msg}")
                        for sk in pending_suites:
                            jkey = f"{spec.slug}|{eng}|{sk}"
                            entry = {
                                "job_key": jkey,
                                "model_slug": spec.slug,
                                "engine": eng,
                                "suite": sk,
                                "status": "failed",
                                "error": msg,
                                "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            }
                            progress["jobs"][jkey] = entry
                            save_progress(run_dir, progress, entry)
                        render_master_report(run_dir, args.run_id, progress, models, incompatible)
                        continue
                elif not target_gguf_path.is_file():
                    msg = f"Local GGUF missing: {spec.gguf_rel_path}"
                    log(f"FAIL {spec.slug} [{eng}]: {msg}")
                    for sk in pending_suites:
                        jkey = f"{spec.slug}|{eng}|{sk}"
                        entry = {
                            "job_key": jkey,
                            "model_slug": spec.slug,
                            "engine": eng,
                            "suite": sk,
                            "status": "failed",
                            "error": msg,
                            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        }
                        progress["jobs"][jkey] = entry
                        save_progress(run_dir, progress, entry)
                    render_master_report(run_dir, args.run_id, progress, models, incompatible)
                    continue

            # Temporary Ollama GGUF import (imported ONCE for all suites of this model, deleted in finally!)
            ephemeral_store: Path | None = None
            ollama_tag_override: str | None = None
            try:
                if eng == "ollama" and spec.source_kind in ("local_gguf", "ext_gguf"):
                    try:
                        ephemeral_store, ollama_tag_override = create_ephemeral_ollama_store(
                            spec, model_gguf_root, tmp_ollama_root, env, log
                        )
                    except Exception as imp_err:
                        log(f"FAIL ephemeral Ollama import for {spec.slug}: {imp_err}")
                        for sk in pending_suites:
                            jkey = f"{spec.slug}|{eng}|{sk}"
                            entry = {
                                "job_key": jkey,
                                "model_slug": spec.slug,
                                "engine": eng,
                                "suite": sk,
                                "status": "failed",
                                "error": f"Ollama import failed: {imp_err}",
                                "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            }
                            progress["jobs"][jkey] = entry
                            save_progress(run_dir, progress, entry)
                        render_master_report(run_dir, args.run_id, progress, models, incompatible)
                        continue

                # Build recipe TOML for this (model, engine)
                recipe_toml, recipe_meta = build_recipe_toml(
                    spec,
                    eng,
                    live_gpu,
                    model_gguf_root,
                    ollama_tag_override=ollama_tag_override,
                    ollama_models_dir=ephemeral_store,
                    use_fallback_no_draft=False,
                )
                recipe_path = configs_dir / f"{spec.slug}__{eng}.toml"
                recipe_path.write_text(recipe_toml, encoding="utf-8")

                # Save per-model reproducible config metadata right inside models/<model>/<engine>/
                model_slug_fs = slugify_rs(recipe_meta["model_id"], 48)
                model_eng_dir = run_dir / "models" / model_slug_fs / eng
                model_eng_dir.mkdir(parents=True, exist_ok=True)
                (model_eng_dir / "model_config.json").write_text(
                    json.dumps(
                        {
                            "spec": asdict(spec),
                            "runtime_recipe": recipe_meta,
                            "gpu": {k: v for k, v in live_gpu.items() if k != "uuid"},
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                use_fallback = False
                engine_prepare_dead = False
                for sk_idx, sk in enumerate(pending_suites):
                    if stop_requested:
                        break
                    jkey = f"{spec.slug}|{eng}|{sk}"
                    if engine_prepare_dead:
                        entry = {
                            "job_key": jkey,
                            "model_slug": spec.slug,
                            "engine": eng,
                            "suite": sk,
                            "status": "skipped",
                            "error": "Skipped because engine failed to load/prepare this model on first suite",
                            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        }
                        progress["jobs"][jkey] = entry
                        save_progress(run_dir, progress, entry)
                        render_master_report(run_dir, args.run_id, progress, models, incompatible)
                        log(f"SKIP  {jkey} -> engine prepare already failed for {spec.slug} [{eng}]")
                        continue

                    suite_toml = suite_paths[sk]
                    export_json = configs_dir / f"export__{spec.slug}__{eng}__{sk}.json"
                    harnesses = ["direct"] if sk in ("text", "if_eval", "vision") else ["opencode", "zed-acp"]

                    cmd = [
                        str(llm_bench_bin),
                        "--data-dir",
                        str(out_root),
                        "run",
                        "--name",
                        f"RTX3090 Full Suite ({args.run_id})",
                        "--run-id",
                        args.run_id,
                        "--resume",
                        "--output-layout",
                        "hierarchical",
                        "--recipes-file",
                        str(recipe_path),
                        "--prompts-file",
                        str(suite_toml),
                        "--cooldown-ms",
                        str(args.cooldown_ms),
                        "--export-json",
                        str(export_json),
                    ]
                    if args.retry_failed:
                        cmd.append("--retry-failed")
                    for h in harnesses:
                        cmd.extend(["--harness", h])
                    if sk in ("solar3d", "circuit"):
                        cmd.extend(["--harness-timeout-secs", str(args.project_timeout)])

                    log(f"START {jkey} | harnesses={harnesses}")
                    t0 = time.time()
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    wall_s = time.time() - t0
                    if stop_requested:
                        log(f"INTERRUPTED {jkey} by signal — leaving unrecorded in checkpoint for clean resume.")
                        break

                    # If llama.cpp failed on first suite with draft/mtp enabled and fallback is allowed, retry once without draft!
                    pre_combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    if (
                        eng == "llamacpp"
                        and spec.llama_fallback_no_draft
                        and not use_fallback
                        and (
                            "Engine prepare failed" in pre_combined
                            or "Failed preparing" in pre_combined
                            or proc.returncode != 0
                        )
                    ):
                        log(f"WARN {jkey}: llama-server failed with draft/MTP; retrying without draft model...")
                        use_fallback = True
                        fb_toml, fb_meta = build_recipe_toml(
                            spec, eng, live_gpu, model_gguf_root, use_fallback_no_draft=True
                        )
                        recipe_path.write_text(fb_toml, encoding="utf-8")
                        cmd_retry = list(cmd)
                        if "--retry-failed" not in cmd_retry:
                            cmd_retry.append("--retry-failed")
                        t0 = time.time()
                        proc = subprocess.run(cmd_retry, env=env, capture_output=True, text=True)
                        wall_s = time.time() - t0

                    # Save per-job CLI log
                    (configs_dir / f"log__{spec.slug}__{eng}__{sk}.txt").write_text(
                        f"=== CMD ===\n{' '.join(cmd)}\n=== RC={proc.returncode} ({wall_s:.1f}s) ===\n\n"
                        f"=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n",
                        encoding="utf-8",
                    )

                    metrics = extract_suite_metrics_from_metadata(
                        run_dir, model_slug_fs, eng, sk, harnesses
                    )
                    harness_results: dict[str, Any] = {}
                    if sk in ("solar3d", "circuit"):
                        prompt_slug = "solar-system-3d" if sk == "solar3d" else "circuit-logic-lab"
                        for h in harnesses:
                            ws_dir = (
                                run_dir
                                / "models"
                                / model_slug_fs
                                / eng
                                / "rtx3090"
                                / h
                                / prompt_slug
                                / "workspace"
                            )
                            meta_file = ws_dir.parent / "metadata.json"
                            h_info: dict[str, Any] = {
                                "status": "unknown",
                                "wall_s": 0.0,
                                "decode_tps": 0.0,
                                "prefill_tps": 0.0,
                                "rel_workspace": str(ws_dir.relative_to(run_dir)) if ws_dir.is_dir() else "-",
                            }
                            if meta_file.is_file():
                                try:
                                    tm = json.loads(meta_file.read_text(encoding="utf-8"))
                                    h_info["status"] = tm.get("status", "unknown")
                                    h_info["wall_s"] = tm.get("metrics", {}).get("e2e_duration_ms", 0.0) / 1000.0
                                    h_info["decode_tps"] = tm.get("metrics", {}).get("decode_tps", 0.0)
                                    h_info["prefill_tps"] = tm.get("metrics", {}).get("prefill_tps", 0.0)
                                except Exception:
                                    pass
                            v = verify_coding_workspace(sk, ws_dir)
                            h_info["verify_summary"] = v["summary"]
                            h_info["verification"] = v
                            harness_results[h] = h_info

                    if_eval_summary: dict[str, Any] | None = None
                    if sk == "if_eval":
                        try:
                            if_eval_summary = evaluate_model_if_suite(
                                run_dir, model_slug_fs, eng, suite_paths["if_eval"]
                            )
                        except Exception as if_err:
                            log(f"WARN {jkey}: failed to evaluate instruction-following outputs: {if_err}")

                    succ = metrics.get("trials_succeeded", 0)
                    att = metrics.get("trials_attempted", 0)
                    if proc.returncode != 0:
                        job_status = "failed"
                    elif att > 0 and succ == att:
                        job_status = "succeeded"
                    elif succ > 0:
                        job_status = "partial"
                    else:
                        job_status = "failed"

                    combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    if job_status == "failed" and succ == 0 and (
                        "Engine prepare failed" in combined_out
                        or "Failed preparing" in combined_out
                        or "unknown model architecture" in combined_out
                        or "failed to load model" in combined_out
                        or "out of memory" in combined_out.lower()
                        or "Ollama request failed at http://127.0.0.1" in combined_out
                        or "Isolated ollama serve exited prematurely" in combined_out
                    ):
                        engine_prepare_dead = True

                    entry = {
                        "job_key": jkey,
                        "model_slug": spec.slug,
                        "engine": eng,
                        "suite": sk,
                        "status": job_status,
                        "wall_s": round(wall_s, 2),
                        "metrics": metrics,
                        "harness_results": harness_results,
                        "if_eval": (
                            {k: v for k, v in if_eval_summary.items() if k != "per_prompt"}
                            if if_eval_summary
                            else None
                        ),
                        "fallback_no_draft": use_fallback,
                        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    }
                    progress["jobs"][jkey] = entry
                    save_progress(run_dir, progress, entry)
                    render_master_report(run_dir, args.run_id, progress, models, incompatible)
                    if_extra = (
                        f" | IF={if_eval_summary['total_passed']}/{if_eval_summary['total_prompts']}"
                        f" (EN {if_eval_summary['en_passed']}/{if_eval_summary['en_total']},"
                        f" VI {if_eval_summary['vi_passed']}/{if_eval_summary['vi_total']})"
                        if if_eval_summary
                        else ""
                    )
                    log(
                        f"DONE  {jkey} -> {job_status} ({wall_s:.1f}s) | "
                        f"dec={metrics.get('decode_tps', 0.0):.1f} t/s | "
                        f"vram={metrics.get('peak_vram_mib', 0.0):.0f} MiB{if_extra}"
                    )

                    # Re-check GPU & CUDA health right after every job to catch bus drops immediately
                    post_gpu = detect_target_gpu(args.gpu_match)
                    post_cuda_ok, post_cuda_msg = (
                        verify_cuda_usable(post_gpu, env)
                        if post_gpu
                        else (False, "missing from nvidia-smi")
                    )
                    if not post_gpu or not post_cuda_ok:
                        alert = (
                            f"HARDWARE ALERT ({datetime.datetime.now().isoformat()}):\n"
                            f"Target GPU '{args.gpu_match}' became unavailable after {jkey} ({post_cuda_msg})!\n"
                            f"Exiting cleanly with code 42. Reconnect/reboot and re-run:\n"
                            f"  python3 scripts/run_offline_rtx3090_suite.py --run-id {args.run_id}\n"
                        )
                        (run_dir / "HARDWARE_ALERT.txt").write_text(alert, encoding="utf-8")
                        log(alert)
                        return 42
            finally:
                if ephemeral_store is not None and ephemeral_store.exists():
                    log(f"CLEANUP deleting ephemeral Ollama store {ephemeral_store}")
                    shutil.rmtree(ephemeral_store, ignore_errors=True)

    render_master_report(run_dir, args.run_id, progress, models, incompatible)
    if stop_requested:
        log(f"STOPPED CLEANLY BY SIGNAL — checkpoint preserved. Resume with --run-id {args.run_id}")
        return 130
    log(f"ALL JOBS FINISHED. Open {run_dir / 'MASTER_REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
