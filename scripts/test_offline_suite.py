#!/usr/bin/env python3
"""Unit tests for the offline RTX 3090 benchmark suite orchestrator & 30-prompt IF verifier."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path

import run_offline_rtx3090_suite as suite
import verify_if_eval as if_eval


class TestOfflineSuiteOrchestrator(unittest.TestCase):
    def test_catalog_tier_ordering_and_size_sorting(self):
        models, incompatible = suite.build_model_catalog()
        slugs = [m.slug for m in models]

        # Verify strict tier progression: tier1 -> tier2_default -> tier2_custom -> tier3_ext_default -> tier3_ext_custom
        tier_rank = {
            "tier1_standard": 0,
            "tier2_default": 1,
            "tier2_custom": 2,
            "tier3_ext_default": 3,
            "tier3_ext_custom": 4,
        }
        ranks = [tier_rank[m.tier] for m in models]
        self.assertEqual(ranks, sorted(ranks), "Tiers must strictly progress tier1 -> tier2 -> tier3")

        # Within each tier, models must be sorted SMALL -> BIG by approx_vram_gb
        for tier_name, min_count in [
            ("tier1_standard", 13),
            ("tier2_default", 6),
            ("tier2_custom", 6),
            ("tier3_ext_default", 3),
            ("tier3_ext_custom", 3),
        ]:
            tier_models = [m for m in models if m.tier == tier_name]
            self.assertGreaterEqual(len(tier_models), min_count, f"Expected >={min_count} models in {tier_name}")
            sizes = [m.approx_vram_gb for m in tier_models]
            self.assertEqual(sizes, sorted(sizes), f"{tier_name} must be sorted small -> big: {sizes}")

        # Tier 1 must include all standard Ollama (including e2b, e4b, qwen3.8 q4) + LFM + Qwen3.6 models
        t1_slugs = {m.slug for m in models if m.tier == "tier1_standard"}
        for req in [
            "phi4-mini-q4",
            "lfm2.5-2.6b-q8",
            "lfm2.5-8b-a1b-q4",
            "gemma4-uncensored-e2b-q8-mm",
            "lfm2-12b-a1b-q4",
            "gemma4-uncensored-e4b-q8-mm",
            "qwen3.5-mythos-distilled-9b-q8",
            "qwen3-coder-30b-a3b-q2",
            "qwen3.8-uncensored-27b-q2-mm-mtp",
            "gemma4-uncensored-26b-a4b-q4-mm",
            "qwen3.6-35b-a3b-iq4xs",
            "muse-glimmer-uncensored-30b-q4-mm",
            "qwen3.8-uncensored-27b-q4-mm-mtp",
        ]:
            self.assertIn(req, t1_slugs)

        # Tier 3 external HDD models must use source_kind="ext_gguf"
        t3_models = [m for m in models if m.tier.startswith("tier3_ext_")]
        self.assertEqual(len(t3_models), 6)
        for m in t3_models:
            self.assertEqual(m.source_kind, "ext_gguf")
            self.assertTrue(m.supports_vision)
        for req in [
            "hauhaucs-qwen3.8-27b-iq2m-default",
            "qwen3.6-27b-fable-fusion-default",
            "hauhaucs-qwen3.8-27b-q5kp-default",
            "hauhaucs-qwen3.8-27b-iq2m-custom",
            "qwen3.6-27b-fable-fusion-custom",
            "hauhaucs-qwen3.8-27b-q5kp-custom",
        ]:
            self.assertIn(req, slugs)

        # Confirm Inkling is the Uncensored build and Qwythos-9B-v2 is present
        inkling = next(m for m in models if m.slug == "inkling-2-mini-default")
        self.assertIn("Inkling-2-Mini-Uncensored", inkling.gguf_rel_path or "")
        qwythos = next(m for m in models if m.slug == "qwythos-9b-v2-default")
        self.assertIn("empero-ai_Qwythos-9B-v2-GGUF", qwythos.gguf_rel_path or "")

        # Tier 2 default-first models must use engine defaults and test both llamacpp & ollama
        t2_def = [m for m in models if m.tier == "tier2_default"]
        for m in t2_def:
            self.assertTrue(m.use_engine_defaults, f"{m.slug} must use engine defaults")
            self.assertEqual(m.llama_extra_args, [], f"{m.slug} should not pass custom llama args")
            self.assertIsNone(m.draft_rel_path, f"{m.slug} should not pass draft model")
            self.assertEqual(m.ollama_modelfile_directives, [], f"{m.slug} should not pass custom Modelfile directives")
            self.assertEqual(m.engines, ["llamacpp", "ollama"])

        # Tier 2 custom models must carry README settings
        bonsai = next(m for m in models if m.slug == "bonsai-2.5-27b-custom")
        self.assertEqual(bonsai.min_p, 0.0)
        self.assertEqual(bonsai.temperature, 1.0)
        self.assertIn("--min-p", bonsai.llama_extra_args)

        qwen4 = next(m for m in models if m.slug == "qwen4-35b-a3b-custom")
        self.assertIn("per_layer_token_embd=CPU", qwen4.llama_extra_args)
        self.assertEqual(qwen4.engines, ["llamacpp"])

        # Incompatible / incomplete folders explicitly documented
        inc_names = {i.folder_or_name for i in incompatible}
        self.assertIn("alesha-pro_Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", inc_names)
        self.assertIn("Qwen3.8-9b-uncensored", inc_names)
        self.assertIn("prism-ml_Ternary-Bonsai-2-27B-gguf", inc_names)
        self.assertIn("amd_instella", inc_names)
        # Ensure unique slugs
        self.assertEqual(len(slugs), len(set(slugs)))

    def test_build_recipe_toml_strict_single_gpu_default_and_custom(self):
        models, _ = suite.build_model_catalog()
        gpu = {
            "index": 1,
            "name": "NVIDIA GeForce RTX 3090",
            "uuid": "GPU-TEST-3090",
            "vram_mib": 24576,
            "pci_bus_id": "0000:59:00.0",
        }
        qwen4_custom = next(m for m in models if m.slug == "qwen4-35b-a3b-custom")
        toml_txt, meta = suite.build_recipe_toml(
            qwen4_custom, "llamacpp", gpu, Path("/mock/gguf"), use_fallback_no_draft=False
        )
        self.assertIn('mode = "single"', toml_txt)
        self.assertIn('gpu_uuids = ["GPU-TEST-3090"]', toml_txt)
        self.assertIn('load_mode = "mmap"', toml_txt)
        self.assertIn("--spec-type", toml_txt)
        self.assertEqual(meta["gpu_config"]["gpu_indices"], [1])

        fb_txt, _ = suite.build_recipe_toml(
            qwen4_custom, "llamacpp", gpu, Path("/mock/gguf"), use_fallback_no_draft=True
        )
        self.assertNotIn("--spec-type", fb_txt)

        # Tier 2 default must NOT inject --min-p or --spec-type
        bonsai_def = next(m for m in models if m.slug == "bonsai-2.5-27b-default")
        def_txt, _ = suite.build_recipe_toml(bonsai_def, "llamacpp", gpu, Path("/mock/gguf"))
        self.assertNotIn("--min-p", def_txt)
        self.assertNotIn("--spec-type", def_txt)

    def test_offline_env_forbids_external_downloads(self):
        env = suite.clean_offline_env()
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(env["OLLAMA_NO_CLOUD"], "1")
        self.assertEqual(env["OPENCODE_DISABLE_AUTOCOMPACT"], "1")
        self.assertNotIn("HTTP_PROXY", env)

    def test_external_hdd_root_and_wake_helper(self):
        models, _ = suite.build_model_catalog()
        ext_spec = next(m for m in models if m.slug == "hauhaucs-qwen3.8-27b-q5kp-custom")
        self.assertEqual(
            suite.resolve_gguf_root(ext_spec, Path("/nvme"), Path("/ext_hdd")),
            Path("/ext_hdd"),
        )
        with self.assertRaises(FileNotFoundError):
            suite.resolve_gguf_root(ext_spec, Path("/nvme"), None)

        with tempfile.TemporaryDirectory() as td:
            fake_gguf = Path(td) / "model.gguf"
            fake_gguf.write_bytes(b"GGUF" + b"\x00" * 1024)
            ok, msg = suite.wake_external_hdd_file(fake_gguf, lambda _: None, max_wait_s=5, poll_interval_s=0.1)
            self.assertTrue(ok, msg)
            missing_ok, _ = suite.wake_external_hdd_file(
                Path(td) / "missing.gguf", lambda _: None, max_wait_s=0, poll_interval_s=0.05
            )
            self.assertFalse(missing_ok)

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


class TestInstructionFollowingVerifier(unittest.TestCase):
    def test_toml_suite_has_20_en_and_10_vi_prompts(self):
        toml_path = suite.SUITES_DIR / "rtx3090_instruction_following.toml"
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        prompts = data["prompts"]
        ids = [p["id"] for p in prompts]
        self.assertEqual(len(prompts), 30)
        self.assertEqual([i for i in ids if i.startswith("if_en_")], if_eval.IF_EN_IDS)
        self.assertEqual([i for i in ids if i.startswith("if_vi_")], if_eval.IF_VI_IDS)

    def test_all_30_valid_responses_pass(self):
        valid_samples = {
            "if_en_01": json.dumps(
                {
                    "name": "Copper Kettle Coffee",
                    "founded_year": 2018,
                    "open_daily": True,
                    "drinks": ["Espresso", "Cortado", "Cold Brew", "Matcha Latte"],
                    "rating": 4.7,
                }
            ),
            "if_en_02": "\n".join(
                [
                    "- **Cap Charge Level**: Limit charging to eighty percent to slow chemical aging.",
                    "- **Avoid High Heat**: Keep vents unobstructed so cells remain cool under load.",
                    "- **Lower Screen Brightness**: Dim the display indoors to reduce continuous battery drain.",
                    "- **Close Background Apps**: Quit idle programs that wake the processor unnecessarily.",
                    "- **Avoid Deep Discharge**: Plug in before the battery falls below twenty percent.",
                ]
            ),
            "if_en_03": (
                "Warm sunlight spills across our log cabin high in rocky hills at dawn. "
                "Crisp air drifts past tall firs, carrying wood ash and bright bird song. "
                "A small brook runs down mossy rocks, sparkling brightly as morning clouds float far away."
            ),
            "if_en_04": (
                "A CPU cache is a small ultra-fast memory layer located directly inside the processor chip "
                "that stores frequently accessed instructions and data so the core avoids slow trips to main "
                "system RAM during active computation."
            ),
            "if_en_05": (
                "Beneath the dark ocean, hydrothermal vents sustain thriving ecosystems without sunlight. "
                "Autonomous submersibles scan abyssal trenches with high-resolution sonar every year. "
                "Vast expanses of the seafloor remain unexplored and waiting to be mapped."
            ),
            "if_en_06": "\n".join(
                [
                    "| Engine | Model | Primary Use | License |",
                    "| --- | --- | --- | --- |",
                    "| PostgreSQL | Relational | OLTP applications | PostgreSQL |",
                    "| SQLite | Embedded relational | Local storage | Public Domain |",
                    "| Redis | In-memory key-value | Caching and queues | RSALv2 / SSPLv1 |",
                    "| DuckDB | Columnar OLAP | Local analytics | MIT |",
                ]
            ),
            "if_en_07": "\n".join(
                [
                    "Seeking answers beyond every quiet horizon",
                    "Pushing past doubt with steady wonder",
                    "Asking why stars burn through midnight",
                    "Reaching boldly toward uncharted ideas",
                    "Kindling bright lanterns inside open minds",
                ]
            ),
            "if_en_08": "\n".join(
                [
                    "item,qty,unit_price,total",
                    "Hammer,2,14.50,29.00",
                    "Wood Screws,3,4.25,12.75",
                    "Tape Measure,1,9.99,9.99",
                    "Work Gloves,4,6.50,26.00",
                ]
            ),
            "if_en_09": (
                "A MAJOR COASTAL STORM IS APPROACHING THE SHORELINE TONIGHT. "
                "RESIDENTS IN LOW LYING ZONES MUST EVACUATE BEFORE DUSK. "
                "STORE CLEAN WATER BATTERIES AND MEDICAL SUPPLIES IN A SAFE INTERIOR ROOM. "
                "MONITOR OFFICIAL LOCAL RADIO BROADCASTS FOR CONTINUOUS SAFETY UPDATES."
            ),
            "if_en_10": "\n".join(
                [
                    "PROS:",
                    "1. Eliminates daily commuting and saves several hours weekly.",
                    "2. Enables deep focus blocks with fewer office interruptions.",
                    "3. Expands hiring access to distributed global engineering talent.",
                    "===",
                    "CONS:",
                    "1. Spontaneous whiteboard collaboration takes more deliberate effort.",
                    "2. Onboarding junior engineers requires structured mentoring routines.",
                    "3. Work and personal boundaries can blur without clear habits.",
                ]
            ),
            "if_en_11": (
                "Inside his quiet workshop, the elderly artisan adjusted a brass clock on the oak bench. "
                "Every spring demanded patience because lost time could never be rewound once a gear slipped. "
                "He wound a tall mantel clock beside the window and listened for steady ticks. "
                "When dusk fell, the third wooden clock chimed softly, reminding him that careful craft outlasts time itself "
                "and brings warmth to every home in the village."
            ),
            "if_en_12": json.dumps(
                [
                    {"country": "Brazil", "capital": "Brasilia", "continent": "South America"},
                    {"country": "Canada", "capital": "Ottawa", "continent": "North America"},
                    {"country": "Japan", "capital": "Tokyo", "continent": "Asia"},
                    {"country": "Kenya", "capital": "Nairobi", "continent": "Africa"},
                    {"country": "Norway", "capital": "Oslo", "continent": "Europe"},
                ]
            ),
            "if_en_13": (
                "Public-key cryptography uses a mathematically linked pair of keys so anyone can encrypt data "
                "with a server public key while only the server private key can decrypt it during the initial "
                "TLS handshake. Certificate authorities sign digital certificates that bind a domain name to "
                "that public key so browsers can verify server identity against impersonation.\n\n"
                "Once the client verifies the certificate chain both parties securely negotiate a shared "
                "ephemeral session key using key exchange algorithms such as ECDHE. All subsequent HTTP traffic "
                "is encrypted with fast symmetric ciphers that protect confidentiality and integrity across "
                "untrusted networks."
            ),
            "if_en_14": (
                "<category>damaged_item</category>\n"
                "<priority>high</priority>\n"
                "<reply>We are very sorry your ceramic mug from order #8841 arrived cracked. "
                "We have already created a free replacement shipment today and will email tracking details shortly. "
                "No return is needed.</reply>"
            ),
            "if_en_15": "\n".join(
                [
                    "5. rinse the paper filter with hot water and warm the carafe.",
                    "4. add medium-fine ground coffee evenly into the dripper.",
                    "3. pour twice the coffee weight in water to bloom for thirty seconds.",
                    "2. continue pouring slowly in concentric circles until target weight.",
                    "1. let the drawdown finish completely and serve immediately.",
                ]
            ),
            "if_en_16": "\n".join(
                [
                    'ALICE: "What should we make for dinner tonight?"',
                    'BOB: "How about garlic tomato pasta with fresh basil?"',
                    'ALICE: "That sounds great, do we have parmesan left?"',
                    'BOB: "Yes, plenty in the fridge, let us boil water now."',
                ]
            ),
            "if_en_17": (
                "def is_balanced(s: str) -> bool:\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    stack = []\n"
                "    for ch in s:\n"
                "        if ch in '([{':\n"
                "            stack.append(ch)\n"
                "        elif ch in pairs:\n"
                "            if not stack or stack.pop() != pairs[ch]:\n"
                "                return False\n"
                "    return not stack\n"
            ),
            "if_en_18": "\n".join(
                [
                    "PLANET=Mars",
                    "MOONS_COUNT=2",
                    "DAY_LENGTH_HOURS=24.62",
                    "ATMOSPHERE_MAIN_GAS=Carbon Dioxide (CO2)",
                    "ONE_LINE_FACT=Mars hosts Olympus Mons, the tallest known volcano in our entire solar system.",
                ]
            ),
            "if_en_19": (
                "Hey Sam, can you join us at Oak Park this Sunday at noon for a fun picnic? "
                "We will pack fresh fruit, warm rolls, cold tea, and a soft mat by the pond. "
                "Bring a hat and a book so we can chat and relax in the sun."
            ),
            "if_en_20": "STEP1: 51\nSTEP2: 62\nSTEP3: 31\nSTEP4: 24\nFINAL: 24",
            # Vietnamese 10 samples
            "if_vi_01": json.dumps(
                {
                    "ten_mon": "Phở Bò Hà Nội",
                    "vung_mien": "Miền Bắc",
                    "nguyen_lieu": ["Bánh phở", "Thịt bò", "Xương ống", "Hành lá", "Gừng nướng"],
                    "an_nong": True,
                },
                ensure_ascii=False,
            ),
            "if_vi_02": "\n".join(
                [
                    "1. Đọc sách hằng ngày giúp mở rộng vốn từ vựng và cải thiện khả năng diễn đạt rõ ràng.",
                    "2. Thói quen đọc đều đặn rèn luyện sự tập trung sâu và giảm căng thẳng sau giờ làm việc.",
                    "3. Sách mang lại nguồn kiến thức phong phú về lịch sử khoa học và nhiều nền văn hóa.",
                    "4. Việc đọc thường xuyên kích thích tư duy phản biện và khả năng phân tích vấn đề logic.",
                    "5. Duy trì đọc sách mỗi tối hỗ trợ giấc ngủ sâu hơn so với việc nhìn màn hình điện thoại.",
                ]
            ),
            "if_vi_03": "\n".join(
                [
                    "| Thành phố | Miền | Đặc sản nổi tiếng |",
                    "| --- | --- | --- |",
                    "| Hà Nội | Miền Bắc | Phở bò và bún chả |",
                    "| Đà Nẵng | Miền Trung | Mì Quảng và bánh tráng cuốn thịt heo |",
                    "| Cần Thơ | Miền Nam | Bánh xèo và lẩu mắm |",
                ]
            ),
            "if_vi_04": (
                "Khi mặt trời vừa ló rạng sau hàng cây cổ thụ, những chiếc ghế nhựa nhỏ đã xếp ngay ngắn trên góc phố nhộn nhịp. "
                "Người dân ghé lại nhâm nhi ly trà đá mát lạnh, trò chuyện rôm rả về công việc và thời tiết trong ngày mới. "
                "Âm thanh xe cộ hòa cùng tiếng cười tạo nên nhịp sống thân quen khó quên của đô thị Việt Nam."
            ),
            "if_vi_05": (
                "Rừng ngập mặn đóng vai trò như bức tường sinh học vững chắc giúp chắn sóng lớn, hạn chế xói lở bờ biển "
                "và giảm thiệt hại do bão lũ gây ra cho các cộng đồng ven bờ. Hệ rễ chằng chịt còn lọc sạch phù sa "
                "và cung cấp nơi sinh sản an toàn cho nhiều loài thủy sản quý.\n\n"
                "Bên cạnh đó, hệ sinh thái này hấp thụ lượng lớn khí các-bon, góp phần thiết thực vào nỗ lực ứng phó "
                "biến đổi khí hậu toàn cầu. Bảo vệ và trồng mới rừng ngập mặn chính là giữ gìn sinh kế bền vững "
                "cho thế hệ tương lai."
            ),
            "if_vi_06": "\n".join(
                [
                    "ƯU ĐIỂM:",
                    "- Không phát thải khí độc tại chỗ giúp cải thiện chất lượng không khí đô thị.",
                    "- Chi phí sạc điện và bảo dưỡng thấp hơn đáng kể so với xe chạy xăng.",
                    "- Vận hành êm ái, giảm ô nhiễm tiếng ồn trên các tuyến phố đông đúc.",
                    "---",
                    "NHƯỢC ĐIỂM:",
                    "- Hạ tầng trạm sạc công cộng tại nhiều khu chung cư cũ vẫn còn hạn chế.",
                    "- Quãng đường di chuyển mỗi lần sạc và thời gian nạp đầy pin cần lên kế hoạch.",
                    "- Chi phí thay thế bộ pin sau vài năm sử dụng còn khá cao với người dùng.",
                ]
            ),
            "if_vi_07": (
                "Mùa hè năm nay gia đình tôi có một chuyến nghỉ dưỡng tuyệt vời tại vùng biển miền Trung đầy nắng. "
                "Buổi chiều chúng tôi đi dạo dọc bờ biển xanh biếc, ngắm những con sóng trắng vỗ nhẹ vào cát mịn "
                "trong khi làn gió mát thổi qua hàng dừa cao vút. Tối đến cả nhà thưởng thức hải sản tươi, lắng nghe "
                "tiếng gió rì rào ngoài khơi và cảm thấy yêu vẻ đẹp bình yên của biển quê hương biết bao."
            ),
            "if_vi_08": (
                "<cam_xuc>trung_lap</cam_xuc>\n"
                "<van_de_chinh>giao_hang</van_de_chinh>\n"
                "<phan_hoi>Cảm ơn bạn đã khen chất vải và đường may của áo sơ mi, đồng thời chúng tôi chân thành xin lỗi "
                "vì đơn hàng giao chậm 4 ngày và sẽ cải thiện quy trình vận chuyển ngay.</phan_hoi>"
            ),
            "if_vi_09": "\n".join(
                [
                    "ten_hang,so_luong,don_gia_vnd,thanh_tien_vnd",
                    "Rau muống,2,15000,30000",
                    "Thịt ba rọi,1,145000,145000",
                    "Cà chua,3,12000,36000",
                    "Trứng gà ta,10,4000,40000",
                ]
            ),
            "if_vi_10": "BUOC1: 33\nBUOC2: 60\nBUOC3: 10\nBUOC4: 40\nKET_QUA: 40",
        }
        self.assertEqual(len(valid_samples), 30)
        for pid, text in valid_samples.items():
            res = if_eval.verify_prompt(pid, text)
            self.assertTrue(res["passed"], f"{pid} unexpectedly failed: {res['summary']}")

    def test_verifier_catches_failures_and_strips_think_blocks(self):
        # Thinking wrapper stripped cleanly
        res_think = if_eval.verify_prompt(
            "if_en_20", "<think>17*3=51, +11=62, /2=31, -7=24</think>\nSTEP1: 51\nSTEP2: 62\nSTEP3: 31\nSTEP4: 24\nFINAL: 24"
        )
        self.assertTrue(res_think["passed"])
        self.assertTrue(res_think["thought_stripped"])

        # Code fence fails raw JSON check
        self.assertFalse(if_eval.verify_prompt("if_en_01", '```json\n{"name":"A"}\n```')["passed"])
        # Letter 'e' fails lipogram
        self.assertFalse(if_eval.verify_prompt("if_en_03", "The sunny mountain cabin has green trees " * 10)["passed"])
        # Wrong math fails CSV check
        self.assertFalse(
            if_eval.verify_prompt("if_en_08", "item,qty,unit_price,total\nA,2,10.00,99.00\nB,1,2.00,2.00\nC,1,3.00,3.00\nD,1,4.00,4.00")[
                "passed"
            ]
        )
        # Forbidden Vietnamese word fails if_vi_04
        self.assertFalse(
            if_eval.verify_prompt("if_vi_04", "Buổi sáng uống cà phê rất ngon. Câu hai dài hơn một chút cho đủ chữ. Câu ba cũng vậy.")[
                "passed"
            ]
        )
        # Wrong Vietnamese math fails if_vi_10
        self.assertFalse(if_eval.verify_prompt("if_vi_10", "BUOC1: 33\nBUOC2: 60\nBUOC3: 10\nBUOC4: 41\nKET_QUA: 41")["passed"])
        # Unsafe Python import fails if_en_17
        self.assertFalse(if_eval.verify_prompt("if_en_17", "import os\ndef is_balanced(s): return True")["passed"])


if __name__ == "__main__":
    unittest.main()
