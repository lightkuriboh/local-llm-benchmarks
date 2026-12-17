# Design Document: Task/Dataset CRUD, Annotation Write-Back & Result Inspection Ratings

## 1. Gap Analysis & Goals

Previously, `llm-bench-dashboard` could read predefined `suites/*.toml` files, load one custom `.toml`, or enter a single transient inline prompt — and only select **one** suite at launch time. It lacked full task/dataset lifecycle management (CRUD, dataset import/export, prompt-level annotation write-back, agentic task authoring, multi-suite startup selection) and lacked a unified run-folder result inspector with persistent notes and 0–5 star ratings.

This design adds both capabilities natively in Rust with **zero new external crate dependencies** and **100% backwards-compatible SQLite & TOML schemas**:

1. **Task & Dataset Studio (`Tasks` tab)**: Full CRUD on suites/datasets (create, duplicate from preset/built-in, rename, edit metadata & system prompt, delete with confirmation), import datasets (`TOML`, `JSONL`, `JSON`, `CSV`), add/edit/duplicate/reorder/delete prompts one by one, author dedicated **agentic tasks** (`seed_dir`, `verification_cmd`, starter workspace-isolation template), and annotate individual prompts (`0–5` stars, `difficulty`, `tags`, `expected_output`, `notes`) with one-click **Apply Back to Dataset** (SQLite + optional atomic write-back to source `.toml` file, plus TOML/JSONL export).
2. **Multi-Select Task Checklist (`Run Setup` tab)**: Check multiple predefined, repo, and SQLite-saved suites/datasets at once (and optionally limit or pick individual prompts); merged cleanly into a single `BenchmarkPlan` via `merge_prompt_suites`.
3. **Lightroom-Style Results Inspector (`Inspector` tab) & Inline Ratings**: Browse every result folder under `runs/<run_id>/`, inspect `response.md`, `prompt.md`, `workspace/` files (with source preview & `Open HTML`), `metadata.json`, `telemetry.json`, `harness.log`, `proxy_trace.jsonl`, and full folder listing. Rate any result (or the entire run) **0–5 stars** using crisp vector stars (or keyboard shortcuts `0`–`5` when not typing in an input), attach tags & free-text notes (persisted to SQLite), filter by minimum star rating / unrated / has-note, navigate `Prev`/`Next`, and export annotations to CSV/JSON. Inline star + note controls also appear inside **Overview** (run-level), **Coding Agents**, and **IF Eval**, sharing the exact same SQLite key.

---

## 2. Schema Extensions (`bench-core`)

### 2.1 `PromptItem` (Backwards-Compatible `#[serde(default)]`)

Seven optional fields are added to `PromptItem` (with `skip_serializing_if` so existing clean TOML files remain uncluttered):

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `is_agentic` | `bool` | Flags multi-step workspace/harness coding tasks. |
| `verification_cmd` | `Option<String>` | Optional verification shell command (e.g. `node verify.mjs`). |
| `tags` | `Vec<String>` | Free-form dataset curation tags (e.g. `["vietnamese", "json"]`). |
| `expected_output` | `Option<String>` | Ground-truth / reference answer or rubric for evaluation. |
| `notes` | `String` | Evaluator or curation annotation note. |
| `difficulty` | `Option<String>` | `easy`, `medium`, or `hard`. |
| `rating` | `u8` | `0..=5` dataset curation quality rating. |

### 2.2 `result_annotations` SQLite Table (Additive)

```sql
CREATE TABLE IF NOT EXISTS result_annotations (
    run_id TEXT NOT NULL,
    target_key TEXT NOT NULL,
    target_kind TEXT NOT NULL DEFAULT 'trial',
    stars INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, target_key)
);
CREATE INDEX IF NOT EXISTS idx_annotations_run ON result_annotations(run_id);
```

- **Canonical `target_key` (`canonical_annotation_key(run_dir, path)`)**: Normalizes paths relative to `runs/<run_id>/` using forward slashes and stripping a trailing `/workspace` suffix (e.g. `models/phi4-mini-q4/llamacpp/rtx3090/direct/if-en-01`). Run-level annotations use `target_key = "run"`. Because `trial_results.output_dir`, `coding_verifications.rel_workspace`, and `if_eval` prompt folders all canonicalize to the same key, rating or annotating a result in any tab updates every other tab immediately.
- **Tidy Upsert**: `stars` is clamped to `0..=5`. When `stars == 0 && note.is_empty() && tags.is_empty()`, `upsert_result_annotation` deletes the row.

---

## 3. Dataset Import, Export & Merge (`bench-core/src/datasets.rs`)

- `import_dataset_file(path, name_override)`:
  - `.toml` / `.toml.template` → `PromptSuite` deserialization.
  - `.jsonl` → one JSON object per line with flexible field aliases (`prompt`/`input`/`question`/`instruction`, `title`/`name`, `id`, `category`/`type`, `expected_output`/`expected`/`answer`/`target`, `system_prompt_override`/`system`, `tags`, `notes`, `difficulty`, `rating`, `is_agentic`, `seed_dir`, `verification_cmd`, `images`).
  - `.json` → full `PromptSuite` object or JSON array of prompt objects.
  - `.csv` → parsed via the existing `csv` crate with the same header aliases (semicolon/comma/pipe-separated `tags`).
- `export_suite_toml(suite, path)` / `export_suite_jsonl(suite, path)` → atomic write (`.tmp` + `rename`) so datasets are never truncated mid-write.
- `merge_prompt_suites(suites, combined_id, combined_name)` → merges multiple checked suites at run launch, preserving distinct `system_prompt_template`s as per-prompt `system_prompt_override` when needed and disambiguating duplicate prompt IDs (`<suite_id>__<prompt_id>`).

---

## 4. UI & CLI Entry Points

- **`Tasks` tab (`dashboard/tasks.rs`)**: Suite CRUD, dataset import/export, prompt-by-prompt CRUD + reorder, **+ Add Agentic Task** builder, and **Dataset Annotation** card with **Apply Back to Dataset** (SQLite + optional write-back to source `.toml`).
- **`Run Setup` tab (`dashboard/setup.rs`)**: Multi-select checkboxes over all repo presets, built-in suite, and SQLite-saved suites (plus optional individual prompt limit, `Select All` / `Clear`, `Open Tasks Studio`, and inline prompt mode).
- **`Inspector` tab (`dashboard/inspector.rs`)**: Run-folder result browser, vector `0–5` star widget (painted via `egui::Painter` so no font glyph is ever missing; `0`–`5` keyboard shortcuts when no text box is focused), tags & notes (`Save` + `Ctrl+S` + auto-save on selection change), `Prev`/`Next`, star/note filters, CSV/JSON export, and 8 artifact sub-views (`Response`, `Prompt`, `Workspace`, `Metadata`, `Telemetry`, `Harness Log`, `Proxy Trace`, `All Files`).
- **Inline Stars & Notes**:
  - `Overview`: Run-level `0–5` stars + note inside `Run Environment Metadata`.
  - `Coding Agents`: `Rating` column, min-star filter, and inline stars + note in the Workspace Preview header.
  - `IF Eval`: Inline stars + note inside the selected prompt detail pane.
- **CLI Commands**:
  - `llm-bench annotate <run_id> <target_key> --stars <0-5> [--note <text>] [--tags <csv>] [--kind <trial|run|coding>]`
  - `llm-bench annotations <run_id> [--min-stars <1-5>] [--export-csv <path>] [--export-json <path>]`
  - `llm-bench import-dataset <file> [--name <name>] [--save] [--out-toml <path>]`
