#!/usr/bin/env python3
"""Unit tests for the offline RTX 3090 benchmark suite orchestrator (stdlib unittest)."""

import json
import tempfile
import unittest
from pathlib import Path

import run_offline_rtx3090_suite as suite


class TestOfflineSuiteOrchestrator(unittest.TestCase):
    def test_catalog_completeness_and_readme_settings(self):
        models, incompatible = suite.build_model_catalog()
        slugs = {m.slug for m in models}
        # All 6 requested existing Ollama models
        for req in [
            "phi4-mini-q4",
            "qwen3.5-mythos-distilled-9b-q8",
            "qwen3-coder-30b-a3b-q2",
            "gemma4-uncensored-26b-a4b-q4-mm",
            "qwen3.8-uncensored-27b-q2-mm-mtp",
            "muse-glimmer-uncensored-30b-q4-mm",
        ]:
            self.assertIn(req, slugs)

        # Runnable >=2B local GGUF models
        for req in [
            "lfm2.5-2.6b-q8",
            "lfm2.5-8b-a1b-q4",
            "lfm2-12b-a1b-q4",
            "qwythos-9b-v2-mtp-q8",
            "gemma4-12b-qat-mtp-q4",
            "bonsai-2.5-27b-q2",
            "qwen3.6-35b-a3b-iq4xs",
            "gemma4-31b-qat-mtp-q4",
            "inkling-2-mini-ad-q4k",
            "qwen4-35b-a3b-abliterated-mix33g",
        ]:
            self.assertIn(req, slugs)

        # Bonsai 2.5 README critical min_p=0.0 override
        bonsai = next(m for m in models if m.slug == "bonsai-2.5-27b-q2")
        self.assertEqual(bonsai.min_p, 0.0)
        self.assertEqual(bonsai.temperature, 1.0)
        self.assertIn("--min-p", bonsai.llama_extra_args)

        # Qwen4 Mix-33G disk-mapped n-gram offload
        qwen4 = next(m for m in models if m.slug == "qwen4-35b-a3b-abliterated-mix33g")
        self.assertIn("per_layer_token_embd=CPU", qwen4.llama_extra_args)
        self.assertEqual(qwen4.engines, ["llamacpp"])

        # Incompatible / incomplete folders explicitly documented
        inc_names = {i.folder_or_name for i in incompatible}
        self.assertIn("alesha-pro_Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", inc_names)
        self.assertIn("Qwen3.8-9b-uncensored", inc_names)
        self.assertIn("prism-ml_Ternary-Bonsai-2-27B-gguf", inc_names)
        self.assertIn("amd_instella", inc_names)

    def test_build_recipe_toml_strict_single_gpu_and_fallback(self):
        models, _ = suite.build_model_catalog()
        qwen4 = next(m for m in models if m.slug == "qwen4-35b-a3b-abliterated-mix33g")
        gpu = {
            "index": 1,
            "name": "NVIDIA GeForce RTX 3090",
            "uuid": "GPU-TEST-3090",
            "vram_mib": 24576,
            "pci_bus_id": "0000:59:00.0",
        }
        toml_txt, meta = suite.build_recipe_toml(
            qwen4, "llamacpp", gpu, Path("/mock/gguf"), use_fallback_no_draft=False
        )
        self.assertIn('mode = "single"', toml_txt)
        self.assertIn('gpu_uuids = ["GPU-TEST-3090"]', toml_txt)
        self.assertIn('load_mode = "mmap"', toml_txt)
        self.assertIn("--spec-type", toml_txt)
        self.assertEqual(meta["gpu_config"]["gpu_indices"], [1])

        fb_txt, _ = suite.build_recipe_toml(
            qwen4, "llamacpp", gpu, Path("/mock/gguf"), use_fallback_no_draft=True
        )
        self.assertNotIn("--spec-type", fb_txt)

    def test_verify_coding_workspace_and_slugify(self):
        self.assertEqual(
            suite.slugify_rs("gemma4-uncensored:26b-a4b-q4-mm", 48),
            "gemma4-uncensored-26b-a4b-q4-mm",
        )
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "index.html").write_text("<html></html>", encoding="utf-8")
            (ws / "engine.js").write_text("export const ok = true;\n", encoding="utf-8")
            (ws / "verify.mjs").write_text("console.log('PASS');\n", encoding="utf-8")
            (ws / "opencode.json").write_text("{}", encoding="utf-8")
            v = suite.verify_coding_workspace("circuit", ws)
            self.assertTrue(v["exists"])
            self.assertEqual(v["files"], ["engine.js", "index.html", "verify.mjs"])
            self.assertTrue(v["js_syntax_ok"])
            self.assertTrue(v["verify_script_ok"])
            self.assertIn("VERIFY_PASS", v["summary"])


if __name__ == "__main__":
    unittest.main()
