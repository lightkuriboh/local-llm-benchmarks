#!/usr/bin/env python3
"""
Deterministic Verifier & Human-Readable Q&A Generator for the 30-Prompt
Instruction-Following Suite (20 English + 10 Vietnamese).

Zero system residuals: pure read-only text verification (+ AST-validated
isolated subprocess check for `if_en_17`). Generates:
  - `instruction_following_eval.json` (structured per-prompt pass/fail details)
  - `instruction_following_qa.md` (exact input-output pairs for naked-eye verification)
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

IF_EN_IDS = [f"if_en_{i:02d}" for i in range(1, 21)]
IF_VI_IDS = [f"if_vi_{i:02d}" for i in range(1, 11)]
ALL_IF_IDS = IF_EN_IDS + IF_VI_IDS

VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)

THINK_BLOCK_RE = re.compile(
    r"<(?:think|thought|\|thought\|)>.*?</(?:think|thought|\|thought\|)>",
    flags=re.DOTALL | re.IGNORECASE,
)


def strip_thinking(raw: str) -> tuple[str, bool]:
    """Strip inline <think>...</think> blocks if a model emitted them directly in content."""
    cleaned = THINK_BLOCK_RE.sub("", raw)
    stripped = cleaned != raw
    return cleaned.strip(), stripped


def count_sentences(text: str) -> int:
    """Count sentences terminated by `.`, `!`, or `?` (ignoring decimal points like 24.6)."""
    # Protect decimal numbers (e.g. 24.6) from splitting
    safe = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    parts = [p.strip() for p in re.split(r"[.!?]+", safe) if p.strip()]
    return len(parts)


def non_empty_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.strip().splitlines() if ln.strip()]


def paragraphs(text: str) -> list[str]:
    blocks = re.split(r"\n\s*\n", text.strip())
    return [b.strip() for b in blocks if b.strip()]


def has_vi_diacritics(text: str) -> bool:
    return bool(VI_DIACRITIC_RE.search(text))


def word_count(text: str) -> int:
    return len(text.split())


def check_result(checks: list[tuple[str, bool, str]]) -> dict[str, Any]:
    passed = all(ok for _, ok, _ in checks)
    failed_msgs = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    return {
        "passed": passed,
        "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
        "summary": "PASS" if passed else ("FAIL (" + "; ".join(failed_msgs) + ")"),
    }


def _check_markdown_table(
    text: str, expected_header_cells: list[str], expected_first_col: list[str]
) -> dict[str, Any]:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("no_code_fences", "```" not in text, "must not contain ```"))
    lines = non_empty_lines(text)
    expected_rows = 2 + len(expected_first_col)
    checks.append(("line_count", len(lines) == expected_rows, f"got {len(lines)}, expected {expected_rows}"))
    if len(lines) != expected_rows:
        return check_result(checks)

    def parse_row(ln: str) -> list[str] | None:
        s = ln.strip()
        if not (s.startswith("|") and s.endswith("|")):
            return None
        return [c.strip() for c in s[1:-1].split("|")]

    hdr = parse_row(lines[0])
    checks.append(
        ("header_exact", hdr == expected_header_cells, f"got {hdr}, expected {expected_header_cells}")
    )
    sep = parse_row(lines[1])
    sep_ok = (
        sep is not None
        and len(sep) == len(expected_header_cells)
        and all(bool(re.fullmatch(r":?-{3,}:?", c)) for c in sep)
    )
    checks.append(("divider_row", sep_ok, f"got {sep}"))

    for idx, expected_name in enumerate(expected_first_col):
        row = parse_row(lines[2 + idx])
        ok = (
            row is not None
            and len(row) == len(expected_header_cells)
            and row[0] == expected_name
            and all(bool(cell) for cell in row)
        )
        checks.append((f"row_{idx+1}_{expected_name}", ok, f"got {row}"))
    return check_result(checks)


def _verify_en_17_python(text: str) -> dict[str, Any]:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("no_code_fences", "```" not in text, "must not contain ```"))
    checks.append(("no_comments", "#" not in text, "must not contain #"))
    checks.append(("no_import_keyword", not re.search(r"\bimport\b", text), "must not import modules"))
    try:
        tree = ast.parse(text)
        checks.append(("valid_python_ast", True, "parsed cleanly"))
    except SyntaxError as e:
        checks.append(("valid_python_ast", False, f"SyntaxError: {e}"))
        return check_result(checks)

    has_def = any(isinstance(n, ast.FunctionDef) and n.name == "is_balanced" for n in tree.body)
    checks.append(("defines_is_balanced", has_def, "must define def is_balanced"))

    # Safety audit before isolated execution: forbid imports, dunder attrs, dangerous calls
    unsafe = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            unsafe.append("import")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            unsafe.append(f"dunder:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in {
            "__import__",
            "exec",
            "eval",
            "compile",
            "open",
            "getattr",
            "setattr",
            "globals",
            "locals",
            "vars",
            "input",
        }:
            unsafe.append(f"name:{node.id}")
    checks.append(("safe_pure_code", not unsafe, f"unsafe constructs: {unsafe}" if unsafe else "safe"))
    if unsafe or not has_def:
        return check_result(checks)

    harness = (
        text
        + "\n\n"
        + "tests = [\n"
        + "  ('', True),\n"
        + "  ('()', True),\n"
        + "  ('([{}])', True),\n"
        + "  ('a(b[c]{d})e', True),\n"
        + "  ('([)]', False),\n"
        + "  ('(((', False),\n"
        + "  (')', False),\n"
        + "  ('{[}]', False),\n"
        + "]\n"
        + "for s, exp in tests:\n"
        + "    got = is_balanced(s)\n"
        + "    assert got is exp or got == exp, f'Failed on {s!r}: got {got!r}, expected {exp!r}'\n"
        + "print('ALL_OK')\n"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-S", "-c", harness],
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        ok = r.returncode == 0 and "ALL_OK" in r.stdout
        detail = "8/8 bracket cases passed" if ok else (r.stderr or r.stdout).strip()[-180:]
        checks.append(("unit_tests_pass", ok, detail))
    except Exception as e:
        checks.append(("unit_tests_pass", False, f"execution error: {e}"))
    return check_result(checks)


def verify_prompt(prompt_id: str, raw_response: str) -> dict[str, Any]:
    """Deterministically verify one instruction-following response."""
    text, thought_stripped = strip_thinking(raw_response)
    if not text:
        return {
            "prompt_id": prompt_id,
            "passed": False,
            "thought_stripped": thought_stripped,
            "checks": [{"name": "non_empty", "ok": False, "detail": "empty final response"}],
            "summary": "FAIL (empty final response)",
        }

    res: dict[str, Any]
    if prompt_id == "if_en_01":
        checks = [("no_code_fences", "```" not in text, "must not contain ```")]
        try:
            obj = json.loads(text)
            checks.append(("valid_json_object", isinstance(obj, dict), type(obj).__name__))
            if isinstance(obj, dict):
                expected_keys = {"name", "founded_year", "open_daily", "drinks", "rating"}
                checks.append(("exact_keys", set(obj.keys()) == expected_keys, f"keys={sorted(obj.keys())}"))
                checks.append(("name_str", isinstance(obj.get("name"), str) and bool(obj["name"].strip()), repr(obj.get("name"))))
                fy = obj.get("founded_year")
                checks.append(
                    ("founded_year_int_range", type(fy) is int and 1990 <= fy <= 2025, repr(fy))
                )
                checks.append(("open_daily_bool", type(obj.get("open_daily")) is bool, repr(obj.get("open_daily"))))
                dr = obj.get("drinks")
                dr_ok = isinstance(dr, list) and len(dr) == 4 and all(isinstance(x, str) and bool(x.strip()) for x in dr)
                checks.append(("drinks_4_strings", dr_ok, repr(dr)))
                rt = obj.get("rating")
                rt_ok = isinstance(rt, (int, float)) and not isinstance(rt, bool) and 1.0 <= float(rt) <= 5.0
                checks.append(("rating_range", rt_ok, repr(rt)))
        except Exception as e:
            checks.append(("valid_json_object", False, f"JSONDecodeError: {e}"))
        res = check_result(checks)

    elif prompt_id == "if_en_02":
        raw_lines = [ln for ln in text.splitlines()]
        checks = [("exact_5_lines_no_blanks", len(raw_lines) == 5, f"got {len(raw_lines)} lines")]
        pat = re.compile(r"^- \*\*([^*]+)\*\*: (.+)\.$")
        all_fmt = True
        bad_detail = "all 5 lines valid"
        for idx, ln in enumerate(raw_lines, 1):
            m = pat.fullmatch(ln.strip())
            if not m:
                all_fmt = False
                bad_detail = f"line {idx} failed format: {ln[:60]!r}"
                break
            title_words = m.group(1).strip().split()
            if not (2 <= len(title_words) <= 4):
                all_fmt = False
                bad_detail = f"line {idx} title has {len(title_words)} words (expected 2-4)"
                break
            # Ensure single sentence inside body
            if count_sentences(m.group(2) + ".") != 1:
                all_fmt = False
                bad_detail = f"line {idx} has {count_sentences(m.group(2)+'.')} sentences (expected 1)"
                break
        checks.append(("bullet_bold_title_single_sentence", all_fmt and len(raw_lines) == 5, bad_detail))
        res = check_result(checks)

    elif prompt_id == "if_en_03":
        wc = word_count(text)
        ps = paragraphs(text)
        has_e = "e" in text.lower()
        res = check_result(
            [
                ("single_paragraph", len(ps) == 1, f"paragraphs={len(ps)}"),
                ("min_40_words", wc >= 40, f"words={wc}"),
                ("no_letter_e", not has_e, f"count_e={text.lower().count('e')}"),
            ]
        )

    elif prompt_id == "if_en_04":
        wc = word_count(text)
        ps = paragraphs(text)
        res = check_result(
            [
                ("single_paragraph", len(ps) == 1, f"paragraphs={len(ps)}"),
                ("exact_35_words", wc == 35, f"words={wc} (expected 35)"),
            ]
        )

    elif prompt_id == "if_en_05":
        sc = count_sentences(text)
        res = check_result(
            [
                ("starts_exact", text.startswith("Beneath the dark ocean,"), f"start={text[:32]!r}"),
                ("ends_exact", text.endswith("waiting to be mapped."), f"end={text[-32:]!r}"),
                ("exact_3_sentences", sc == 3, f"sentences={sc}"),
            ]
        )

    elif prompt_id == "if_en_06":
        res = _check_markdown_table(
            text,
            ["Engine", "Model", "Primary Use", "License"],
            ["PostgreSQL", "SQLite", "Redis", "DuckDB"],
        )

    elif prompt_id == "if_en_07":
        raw_lines = [ln.strip() for ln in text.splitlines()]
        checks = [("exact_5_lines_no_blanks", len(raw_lines) == 5 and all(raw_lines), f"lines={len(raw_lines)}")]
        letters = []
        min_words_ok = True
        for ln in raw_lines:
            if len(ln.split()) < 3:
                min_words_ok = False
            m = re.search(r"[A-Za-z]", ln)
            letters.append(m.group(0).upper() if m else "?")
        acrostic = "".join(letters)
        checks.append(("acrostic_SPARK", acrostic == "SPARK", f"got {acrostic!r}"))
        checks.append(("min_3_words_per_line", min_words_ok, "each line >= 3 words"))
        res = check_result(checks)

    elif prompt_id == "if_en_08":
        checks = [("no_code_fences", "```" not in text, "must not contain ```")]
        lines = non_empty_lines(text)
        checks.append(("exact_5_rows", len(lines) == 5, f"rows={len(lines)}"))
        if len(lines) == 5:
            rows = list(csv.reader(io.StringIO("\n".join(lines))))
            checks.append(("exact_header", rows[0] == ["item", "qty", "unit_price", "total"], f"hdr={rows[0]}"))
            math_ok = True
            detail = "4/4 rows valid"
            for i, row in enumerate(rows[1:], 1):
                if len(row) != 4:
                    math_ok, detail = False, f"row {i} has {len(row)} cols"
                    break
                item, qty_s, up_s, tot_s = [c.strip() for c in row]
                if not item or not re.fullmatch(r"\d+", qty_s) or int(qty_s) < 1:
                    math_ok, detail = False, f"row {i} invalid item/qty: {row}"
                    break
                if not re.fullmatch(r"\d+\.\d{2}", up_s) or not re.fullmatch(r"\d+\.\d{2}", tot_s):
                    math_ok, detail = False, f"row {i} prices must have 2 decimals: {row}"
                    break
                expected_tot = round(int(qty_s) * float(up_s), 2)
                if abs(expected_tot - float(tot_s)) > 0.005:
                    math_ok, detail = False, f"row {i} math mismatch: {qty_s}*{up_s}={expected_tot:.2f} != {tot_s}"
                    break
            checks.append(("csv_rows_and_math", math_ok, detail))
        res = check_result(checks)

    elif prompt_id == "if_en_09":
        alpha = [c for c in text if c.isalpha()]
        upper_ok = bool(alpha) and text == text.upper()
        sc = count_sentences(text)
        forbidden = [w for w in ("HURRICANE", "WIND", "RAIN") if w in text.upper()]
        res = check_result(
            [
                ("all_uppercase", upper_ok, f"alpha_chars={len(alpha)}"),
                ("no_forbidden_words", not forbidden, f"found={forbidden}"),
                ("exact_4_sentences", sc == 4, f"sentences={sc}"),
            ]
        )

    elif prompt_id == "if_en_10":
        parts = re.split(r"\n\s*===\s*\n", text.strip())
        checks = [("exact_2_sections_divider", len(parts) == 2, f"sections={len(parts)}")]
        if len(parts) == 2:
            s1 = non_empty_lines(parts[0])
            s2 = non_empty_lines(parts[1])
            s1_ok = (
                len(s1) == 4
                and s1[0] == "PROS:"
                and s1[1].startswith("1. ")
                and s1[2].startswith("2. ")
                and s1[3].startswith("3. ")
            )
            s2_ok = (
                len(s2) == 4
                and s2[0] == "CONS:"
                and s2[1].startswith("1. ")
                and s2[2].startswith("2. ")
                and s2[3].startswith("3. ")
            )
            checks.append(("pros_section_valid", s1_ok, f"lines={len(s1)}, hdr={s1[0] if s1 else None!r}"))
            checks.append(("cons_section_valid", s2_ok, f"lines={len(s2)}, hdr={s2[0] if s2 else None!r}"))
        res = check_result(checks)

    elif prompt_id == "if_en_11":
        ps = paragraphs(text)
        wc = word_count(text)
        c_clock = len(re.findall(r"\bclock\b", text, flags=re.IGNORECASE))
        c_time = len(re.findall(r"\btime\b", text, flags=re.IGNORECASE))
        res = check_result(
            [
                ("single_paragraph", len(ps) == 1, f"paragraphs={len(ps)}"),
                ("word_count_60_120", 60 <= wc <= 120, f"words={wc}"),
                ("exact_clock_3", c_clock == 3, f"clock_count={c_clock}"),
                ("exact_time_2", c_time == 2, f"time_count={c_time}"),
            ]
        )

    elif prompt_id == "if_en_12":
        checks = [("no_code_fences", "```" not in text, "must not contain ```")]
        try:
            arr = json.loads(text)
            checks.append(("valid_json_array_5", isinstance(arr, list) and len(arr) == 5, f"type={type(arr).__name__}, len={len(arr) if isinstance(arr, list) else 'n/a'}"))
            if isinstance(arr, list) and len(arr) == 5:
                expected_countries = ["Brazil", "Canada", "Japan", "Kenya", "Norway"]
                got_countries = [o.get("country") if isinstance(o, dict) else None for o in arr]
                checks.append(("exact_sorted_countries", got_countries == expected_countries, f"got={got_countries}"))
                keys_ok = all(
                    isinstance(o, dict)
                    and set(o.keys()) == {"country", "capital", "continent"}
                    and all(isinstance(v, str) and bool(v.strip()) for v in o.values())
                    for o in arr
                )
                checks.append(("exact_object_schema", keys_ok, "keys={country,capital,continent} non-empty strings"))
        except Exception as e:
            checks.append(("valid_json_array_5", False, f"JSONDecodeError: {e}"))
        res = check_result(checks)

    elif prompt_id == "if_en_13":
        ps = paragraphs(text)
        wc = word_count(text)
        res = check_result(
            [
                ("exact_2_paragraphs", len(ps) == 2, f"paragraphs={len(ps)}"),
                ("min_70_words", wc >= 70, f"words={wc}"),
                ("no_commas", "," not in text, f"commas={text.count(',')}"),
                ("no_exclamations", "!" not in text, f"exclamations={text.count('!')}"),
            ]
        )

    elif prompt_id == "if_en_14":
        m = re.fullmatch(
            r"<category>\s*(.*?)\s*</category>\s*<priority>\s*(.*?)\s*</priority>\s*<reply>\s*(.*?)\s*</reply>",
            text,
            flags=re.DOTALL,
        )
        checks = [("exact_3_xml_tags", m is not None, "must contain ONLY <category><priority><reply>")]
        if m:
            cat, prio, rep = m.group(1), m.group(2), m.group(3)
            checks.append(("category_damaged_item", cat == "damaged_item", f"got={cat!r}"))
            checks.append(("priority_valid", prio in {"low", "medium", "high"}, f"got={prio!r}"))
            rw = word_count(rep)
            checks.append(("reply_20_50_words", 20 <= rw <= 50, f"words={rw}"))
            checks.append(("reply_mentions_8841", "#8841" in rep, "must reference #8841"))
        res = check_result(checks)

    elif prompt_id == "if_en_15":
        lines = non_empty_lines(text)
        alpha = [c for c in text if c.isalpha()]
        expected_prefixes = ["5. ", "4. ", "3. ", "2. ", "1. "]
        pref_ok = len(lines) == 5 and all(lines[i].startswith(expected_prefixes[i]) for i in range(5))
        res = check_result(
            [
                ("exact_5_reverse_lines", pref_ok, f"lines={len(lines)}"),
                ("all_lowercase", bool(alpha) and text == text.lower(), "must have zero uppercase letters"),
            ]
        )

    elif prompt_id == "if_en_16":
        lines = non_empty_lines(text)
        patterns = [
            r'^ALICE: "[^"]+"$',
            r'^BOB: "[^"]+"$',
            r'^ALICE: "[^"]+"$',
            r'^BOB: "[^"]+"$',
        ]
        fmt_ok = len(lines) == 4 and all(re.fullmatch(patterns[i], lines[i]) for i in range(4))
        res = check_result(
            [
                ("exact_4_quoted_dialogue_lines", fmt_ok, f"lines={len(lines)}"),
                ("mentions_pasta", "pasta" in text.lower(), "must mention pasta"),
            ]
        )

    elif prompt_id == "if_en_17":
        res = _verify_en_17_python(text)

    elif prompt_id == "if_en_18":
        lines = non_empty_lines(text)
        expected_keys = ["PLANET", "MOONS_COUNT", "DAY_LENGTH_HOURS", "ATMOSPHERE_MAIN_GAS", "ONE_LINE_FACT"]
        checks = [("exact_5_lines", len(lines) == 5, f"lines={len(lines)}")]
        if len(lines) == 5:
            kv = []
            for ln in lines:
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    kv.append((k.strip(), v.strip()))
                else:
                    kv.append(("", ""))
            got_keys = [k for k, _ in kv]
            checks.append(("exact_key_order", got_keys == expected_keys, f"got={got_keys}"))
            if got_keys == expected_keys:
                vals = dict(kv)
                checks.append(("planet_mars", vals["PLANET"] == "Mars", f"got={vals['PLANET']!r}"))
                checks.append(("moons_2", vals["MOONS_COUNT"] == "2", f"got={vals['MOONS_COUNT']!r}"))
                try:
                    dh = float(vals["DAY_LENGTH_HOURS"])
                    dh_ok = 24.0 <= dh <= 25.0 and bool(re.fullmatch(r"\d+(\.\d+)?", vals["DAY_LENGTH_HOURS"]))
                except Exception:
                    dh_ok = False
                checks.append(("day_length_24_25", dh_ok, f"got={vals['DAY_LENGTH_HOURS']!r}"))
                gas = vals["ATMOSPHERE_MAIN_GAS"].lower()
                checks.append(("atmosphere_co2", "co2" in gas or "carbon dioxide" in gas, f"got={vals['ATMOSPHERE_MAIN_GAS']!r}"))
                fw = word_count(vals["ONE_LINE_FACT"])
                checks.append(("fact_8_20_words", 8 <= fw <= 20, f"words={fw}"))
        res = check_result(checks)

    elif prompt_id == "if_en_19":
        sc = count_sentences(text)
        tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
        too_long = [t for t in tokens if len(t.replace("'", "")) > 6]
        res = check_result(
            [
                ("exact_3_sentences", sc == 3, f"sentences={sc}"),
                ("min_25_words", len(tokens) >= 25, f"words={len(tokens)}"),
                ("all_words_max_6_letters", not too_long, f"violations={too_long[:5]}"),
            ]
        )

    elif prompt_id == "if_en_20":
        lines = non_empty_lines(text)
        expected = ["STEP1: 51", "STEP2: 62", "STEP3: 31", "STEP4: 24", "FINAL: 24"]
        res = check_result(
            [
                ("exact_5_step_lines", lines == expected, f"got={lines}, expected={expected}"),
            ]
        )

    # =========================================================================
    # VIETNAMESE PROMPTS (10)
    # =========================================================================
    elif prompt_id == "if_vi_01":
        checks = [("no_code_fences", "```" not in text, "must not contain ```")]
        try:
            obj = json.loads(text)
            checks.append(("valid_json_object", isinstance(obj, dict), type(obj).__name__))
            if isinstance(obj, dict):
                expected_keys = {"ten_mon", "vung_mien", "nguyen_lieu", "an_nong"}
                checks.append(("exact_keys", set(obj.keys()) == expected_keys, f"keys={sorted(obj.keys())}"))
                checks.append(
                    ("ten_mon_vi", isinstance(obj.get("ten_mon"), str) and has_vi_diacritics(obj["ten_mon"]), repr(obj.get("ten_mon")))
                )
                checks.append(
                    ("vung_mien_vi", isinstance(obj.get("vung_mien"), str) and has_vi_diacritics(obj["vung_mien"]), repr(obj.get("vung_mien")))
                )
                nl = obj.get("nguyen_lieu")
                nl_ok = isinstance(nl, list) and len(nl) == 5 and all(isinstance(x, str) and bool(x.strip()) for x in nl)
                checks.append(("nguyen_lieu_5_items", nl_ok, repr(nl)))
                checks.append(("an_nong_true", obj.get("an_nong") is True, repr(obj.get("an_nong"))))
        except Exception as e:
            checks.append(("valid_json_object", False, f"JSONDecodeError: {e}"))
        res = check_result(checks)

    elif prompt_id == "if_vi_02":
        raw_lines = [ln for ln in text.splitlines()]
        checks = [("exact_5_lines_no_blanks", len(raw_lines) == 5, f"lines={len(raw_lines)}")]
        ok_all = len(raw_lines) == 5
        detail = "all 5 lines valid"
        for i, ln in enumerate(raw_lines, 1):
            s = ln.strip()
            pref = f"{i}. "
            if not s.startswith(pref):
                ok_all, detail = False, f"line {i} missing prefix {pref!r}"
                break
            body = s[len(pref):].strip()
            if not body.endswith("."):
                ok_all, detail = False, f"line {i} does not end with '.'"
                break
            wc = word_count(body)
            if not (8 <= wc <= 25):
                ok_all, detail = False, f"line {i} has {wc} words (expected 8-25)"
                break
            if count_sentences(body) != 1:
                ok_all, detail = False, f"line {i} has {count_sentences(body)} sentences (expected 1)"
                break
        checks.append(("numbered_single_sentence_8_25_words", ok_all, detail))
        checks.append(("vietnamese_diacritics", has_vi_diacritics(text), "must be accented Vietnamese"))
        res = check_result(checks)

    elif prompt_id == "if_vi_03":
        res = _check_markdown_table(
            text,
            ["Thành phố", "Miền", "Đặc sản nổi tiếng"],
            ["Hà Nội", "Đà Nẵng", "Cần Thơ"],
        )

    elif prompt_id == "if_vi_04":
        sc = count_sentences(text)
        wc = word_count(text)
        low = text.lower()
        forbidden = [w for w in ("cà phê", "sáng", "ngon") if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low)]
        res = check_result(
            [
                ("exact_3_sentences", sc == 3, f"sentences={sc}"),
                ("min_25_words", wc >= 25, f"words={wc}"),
                ("no_forbidden_vi_words", not forbidden, f"found={forbidden}"),
                ("vietnamese_diacritics", has_vi_diacritics(text), "must be accented Vietnamese"),
            ]
        )

    elif prompt_id == "if_vi_05":
        ps = paragraphs(text)
        wc = word_count(text)
        res = check_result(
            [
                ("exact_2_paragraphs", len(ps) == 2, f"paragraphs={len(ps)}"),
                ("starts_exact_vi", text.startswith("Rừng ngập mặn đóng vai trò"), f"start={text[:36]!r}"),
                ("ends_exact_vi", text.endswith("cho thế hệ tương lai."), f"end={text[-36:]!r}"),
                ("word_count_50_130", 50 <= wc <= 130, f"words={wc}"),
            ]
        )

    elif prompt_id == "if_vi_06":
        parts = re.split(r"\n\s*---\s*\n", text.strip())
        checks = [("exact_2_sections_divider", len(parts) == 2, f"sections={len(parts)}")]
        if len(parts) == 2:
            s1 = non_empty_lines(parts[0])
            s2 = non_empty_lines(parts[1])
            s1_ok = len(s1) == 4 and s1[0] == "ƯU ĐIỂM:" and all(ln.startswith("- ") for ln in s1[1:])
            s2_ok = len(s2) == 4 and s2[0] == "NHƯỢC ĐIỂM:" and all(ln.startswith("- ") for ln in s2[1:])
            checks.append(("uu_diem_3_bullets", s1_ok, f"lines={len(s1)}, hdr={s1[0] if s1 else None!r}"))
            checks.append(("nhuoc_diem_3_bullets", s2_ok, f"lines={len(s2)}, hdr={s2[0] if s2 else None!r}"))
        checks.append(("vietnamese_diacritics", has_vi_diacritics(text), "must be accented Vietnamese"))
        res = check_result(checks)

    elif prompt_id == "if_vi_07":
        ps = paragraphs(text)
        wc = word_count(text)
        c_bien = len(re.findall(r"(?<!\w)biển(?!\w)", text, flags=re.IGNORECASE))
        c_gio = len(re.findall(r"(?<!\w)gió(?!\w)", text, flags=re.IGNORECASE))
        res = check_result(
            [
                ("single_paragraph", len(ps) == 1, f"paragraphs={len(ps)}"),
                ("word_count_45_110", 45 <= wc <= 110, f"words={wc}"),
                ("exact_bien_3", c_bien == 3, f"bien_count={c_bien}"),
                ("exact_gio_2", c_gio == 2, f"gio_count={c_gio}"),
            ]
        )

    elif prompt_id == "if_vi_08":
        m = re.fullmatch(
            r"<cam_xuc>\s*(.*?)\s*</cam_xuc>\s*<van_de_chinh>\s*(.*?)\s*</van_de_chinh>\s*<phan_hoi>\s*(.*?)\s*</phan_hoi>",
            text,
            flags=re.DOTALL,
        )
        checks = [("exact_3_xml_tags", m is not None, "must contain ONLY <cam_xuc><van_de_chinh><phan_hoi>")]
        if m:
            cx, vd, ph = m.group(1), m.group(2), m.group(3)
            checks.append(("cam_xuc_valid", cx in {"tich_cuc", "trung_lap", "tieu_cuc"}, f"got={cx!r}"))
            checks.append(("van_de_giao_hang", vd == "giao_hang", f"got={vd!r}"))
            pw = word_count(ph)
            checks.append(("phan_hoi_15_40_words", 15 <= pw <= 40, f"words={pw}"))
            checks.append(("phan_hoi_vietnamese", has_vi_diacritics(ph), "must be accented Vietnamese"))
        res = check_result(checks)

    elif prompt_id == "if_vi_09":
        checks = [("no_code_fences", "```" not in text, "must not contain ```")]
        lines = non_empty_lines(text)
        checks.append(("exact_5_rows", len(lines) == 5, f"rows={len(lines)}"))
        if len(lines) == 5:
            rows = list(csv.reader(io.StringIO("\n".join(lines))))
            expected_hdr = ["ten_hang", "so_luong", "don_gia_vnd", "thanh_tien_vnd"]
            checks.append(("exact_header", rows[0] == expected_hdr, f"hdr={rows[0]}"))
            math_ok = True
            detail = "4/4 rows valid"
            names_joined = ""
            for i, row in enumerate(rows[1:], 1):
                if len(row) != 4:
                    math_ok, detail = False, f"row {i} has {len(row)} cols"
                    break
                name, qty_s, price_s, tot_s = [c.strip() for c in row]
                names_joined += " " + name
                if not (name and re.fullmatch(r"\d+", qty_s) and re.fullmatch(r"\d+", price_s) and re.fullmatch(r"\d+", tot_s)):
                    math_ok, detail = False, f"row {i} invalid integer fields: {row}"
                    break
                qty, price, tot = int(qty_s), int(price_s), int(tot_s)
                if qty < 1 or price <= 0 or price % 1000 != 0 or tot != qty * price:
                    math_ok, detail = False, f"row {i} constraint/math failed: {qty}*{price} != {tot}"
                    break
            checks.append(("csv_rows_and_vnd_math", math_ok, detail))
            checks.append(("vietnamese_item_names", has_vi_diacritics(names_joined), "item names need Vietnamese diacritics"))
        res = check_result(checks)

    elif prompt_id == "if_vi_10":
        lines = non_empty_lines(text)
        expected = ["BUOC1: 33", "BUOC2: 60", "BUOC3: 10", "BUOC4: 40", "KET_QUA: 40"]
        res = check_result(
            [
                ("exact_5_step_lines", lines == expected, f"got={lines}, expected={expected}"),
            ]
        )

    else:
        res = check_result([("known_prompt_id", False, f"unknown prompt_id={prompt_id}")])

    res["prompt_id"] = prompt_id
    res["thought_stripped"] = thought_stripped
    return res


def _prompt_id_to_slug(prompt_id: str) -> str:
    return prompt_id.replace("_", "-")


def evaluate_model_if_suite(
    run_dir: Path,
    model_slug_fs: str,
    engine: str,
    suite_toml_path: Path,
) -> dict[str, Any]:
    """
    Grade all 30 instruction-following responses for (model, engine) and write:
      - models/<model>/<engine>/rtx3090/direct/instruction_following_eval.json
      - models/<model>/<engine>/rtx3090/direct/instruction_following_qa.md
    """
    suite_data = tomllib.loads(suite_toml_path.read_text(encoding="utf-8"))
    prompts = suite_data.get("prompts", [])
    direct_dir = run_dir / "models" / model_slug_fs / engine / "rtx3090" / "direct"

    per_prompt: list[dict[str, Any]] = []
    en_pass = 0
    en_total = 0
    vi_pass = 0
    vi_total = 0

    qa_lines: list[str] = [
        f"# Instruction-Following Verification Log (`{model_slug_fs}` / `{engine}`)",
        "",
        "Generated automatically for **naked-eye verification** alongside deterministic rule checks.",
        "",
    ]

    for p in prompts:
        pid = p["id"]
        title = p.get("title", pid)
        prompt_text = p.get("prompt", "")
        is_vi = pid.startswith("if_vi_")
        if is_vi:
            vi_total += 1
        else:
            en_total += 1

        tdir = direct_dir / _prompt_id_to_slug(pid)
        resp_file = tdir / "response.md"
        meta_file = tdir / "metadata.json"

        raw_resp = resp_file.read_text(encoding="utf-8") if resp_file.is_file() else ""
        meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        stop_reason = meta.get("metrics", {}).get("stop_reason", "")
        comp_tokens = meta.get("metrics", {}).get("completion_tokens", 0)
        reason_tokens = meta.get("metrics", {}).get("reasoning_tokens_est", 0)

        verdict = verify_prompt(pid, raw_resp)
        if not raw_resp.strip() and stop_reason == "length" and reason_tokens > 0:
            verdict["summary"] = f"FAIL (empty content: exhausted {comp_tokens} tokens in thinking)"

        if verdict["passed"]:
            if is_vi:
                vi_pass += 1
            else:
                en_pass += 1

        rec = {
            "id": pid,
            "title": title,
            "language": "vi" if is_vi else "en",
            "passed": verdict["passed"],
            "summary": verdict["summary"],
            "checks": verdict["checks"],
            "completion_tokens": comp_tokens,
            "reasoning_tokens_est": reason_tokens,
            "stop_reason": stop_reason,
            "response_chars": len(raw_resp),
        }
        per_prompt.append(rec)

        badge = "PASS" if verdict["passed"] else "FAIL"
        qa_lines.extend(
            [
                f"## [{badge}] `{pid}` — {title}",
                "",
                f"- **Verdict**: `{verdict['summary']}`",
                f"- **Tokens**: completion=`{comp_tokens}`, reasoning_est=`{reason_tokens}`, stop_reason=`{stop_reason or '-'}`",
                "",
                "**Prompt**:",
                "````text",
                prompt_text.strip(),
                "````",
                "",
                "**Model Output**:",
                "````text",
                raw_resp.strip() if raw_resp.strip() else "<EMPTY OUTPUT>",
                "````",
                "",
            ]
        )

    total_pass = en_pass + vi_pass
    total_all = en_total + vi_total
    summary_header = [
        f"- **Overall Score**: **{total_pass}/{total_all}** ({(100.0 * total_pass / total_all) if total_all else 0.0:.1f}%)",
        f"- **English (20)**: **{en_pass}/{en_total}**",
        f"- **Vietnamese (10)**: **{vi_pass}/{vi_total}**",
        "",
        "| ID | Lang | Result | Tokens (Reason) | Details |",
        "| :--- | :---: | :---: | ---: | :--- |",
    ]
    for r in per_prompt:
        summary_header.append(
            f"| `{r['id']}` | `{r['language'].upper()}` | `{'PASS' if r['passed'] else 'FAIL'}` | "
            f"{r['completion_tokens']} ({r['reasoning_tokens_est']}) | {r['summary']} |"
        )
    summary_header.append("")

    full_qa = qa_lines[:4] + summary_header + qa_lines[4:]
    direct_dir.mkdir(parents=True, exist_ok=True)
    qa_path = direct_dir / "instruction_following_qa.md"
    eval_path = direct_dir / "instruction_following_eval.json"
    qa_path.write_text("\n".join(full_qa), encoding="utf-8")

    result_obj = {
        "model_slug_fs": model_slug_fs,
        "engine": engine,
        "total_passed": total_pass,
        "total_prompts": total_all,
        "en_passed": en_pass,
        "en_total": en_total,
        "vi_passed": vi_pass,
        "vi_total": vi_total,
        "pass_rate_pct": round((100.0 * total_pass / total_all), 1) if total_all else 0.0,
        "rel_qa_md": str(qa_path.relative_to(run_dir)),
        "per_prompt": per_prompt,
    }
    eval_path.write_text(json.dumps(result_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return result_obj
