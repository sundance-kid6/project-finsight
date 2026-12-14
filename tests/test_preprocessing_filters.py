"""
Syntax check + unit test harness for the Week 3 preprocessing filters in ingest.py.
Runs against a synthetic sample that mirrors the exact EDA failure cases documented
in project_workflow/eda_report.md, without making any network calls.

Run from workspace root:
    python tests/test_preprocessing_filters.py
"""

import sys
import os
import types

# ── Resolve src/ directory so we can import ingest.py directly ────────────────
WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WORKSPACE, "src"))

# ── Stub out heavy dependencies so the import succeeds without network ────────
# datasets and tqdm are not needed for the filter functions being tested.
datasets_stub = types.ModuleType("datasets")
datasets_stub.load_dataset = lambda *a, **kw: None  # never called in filter tests
sys.modules.setdefault("datasets", datasets_stub)

tqdm_stub = types.ModuleType("tqdm")
tqdm_stub.tqdm = lambda iterable, **kw: iterable
sys.modules.setdefault("tqdm", tqdm_stub)

import ingest  # noqa: E402  — import after stubs are in place

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"

results = []

def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    print(f"  {status}  {name}")
    if detail:
        print(f"         {detail}")
    results.append(condition)


print("\n" + "=" * 60)
print("FinSight — Preprocessing Filter Test Suite")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: _is_header()
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Header Detection (_is_header)")

check("Bare 'Item 7.' flagged",       ingest._is_header("Item 7."))
check("Bare 'ITEM 1A' flagged",       ingest._is_header("ITEM 1A"))
check("'See \"Item 7.\"' flagged",    ingest._is_header('See "Item 7."'))
check("'Item 1B.' flagged",           ingest._is_header("Item 1B."))
check("Normal sentence NOT flagged",  not ingest._is_header(
    "The Company faces significant risks related to tariffs."
))
check("'Legal Proceedings-...' not flagged (not a header pattern)",
      not ingest._is_header("Legal Proceedings-Environmental Proceedings."),
      detail="Intentional: this pattern requires < 5 words AND header match to drop.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: clean_sentences() Filter 1 — Header Filtering
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Filter 1 — Header Filtering (clean_sentences stage 1)")

sample_with_headers = [
    "Item 7.",                                                   # 2 words, header  → DROP
    "ITEM 1A",                                                   # 2 words, header  → DROP
    'See "Item 7."',                                             # 3 words, header  → DROP
    "The Company's gross margins are subject to volatility.",    # 9 words, normal  → KEEP
    "Risk factors include tariff changes and competitive pressures.",  # 8 words → KEEP
]
cleaned, stats = ingest.clean_sentences(sample_with_headers)

check("3 headers dropped", stats["headers_dropped"] == 3,
      detail=f"headers_dropped={stats['headers_dropped']}")
check("2 normal sentences kept", stats["output_blocks"] == 2,
      detail=f"output_blocks={stats['output_blocks']}")
check("'Item 7.' not in output", not any("Item 7." in b for b in cleaned))
check("Normal sentence preserved",
      any("gross margins" in b for b in cleaned))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: _split_on_bullets() / Filter 2 — Bullet Splitting
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Filter 2 — Bullet Splitting (_split_on_bullets)")

# Mirrors the Spirit Airlines 2020 258-word sentence from eda_report.md
spirit_sentence = (
    "The amount of our aircraft related fixed obligations could: "
    "\u25cf require a substantial portion of cash flow from operations for operating lease payments "
    "thereby reducing the availability of our cash flow to fund working capital; "
    "\u25cf limit our ability to make required pre-delivery deposit payments including those payable "
    "to our aircraft and engine manufacturers for our aircraft and spare engines on order; "
    "\u25cf limit our ability to obtain additional financing to support our expansion plans and for "
    "working capital and other purposes on acceptable terms or at all; "
    "\u25cf make it more difficult for us to pay our other obligations as they become due during "
    "adverse general economic and market industry conditions."
)

parts = ingest._split_on_bullets(spirit_sentence)
check("Spirit sentence split into multiple blocks", len(parts) > 1,
      detail=f"Split into {len(parts)} blocks")
check("Each split block < 80 words",
      all(len(b.split()) < 80 for b in parts),
      detail=f"Word counts: {[len(b.split()) for b in parts]}")

# Numbered list pattern: U.S. Steel tariff example from eda_report.md
steel_sentence = (
    "U.S. imports of certain steel products are subject to a 25 percent tariff except for imports from "
    "(1) Argentina, Brazil, and Korea which are subject to restrictive quotas "
    "(2) Canada and Mexico which are currently not subject to either tariffs or quotas but tariffs could "
    "be re-imposed on surging product groups after consultations "
    "(3) Australia which is not subject to tariffs quotas or an anti-surge mechanism with additional "
    "provisions applying to Southeast Asian nations under bilateral trade agreements."
)
steel_parts = ingest._split_on_bullets(steel_sentence)
check("U.S. Steel numbered sentence split", len(steel_parts) > 1,
      detail=f"Split into {len(steel_parts)} blocks")

# Short sentence must NOT be split
short = "The Company faces financial risks."
short_parts = ingest._split_on_bullets(short)
check("Short sentence not split (< 40 words guard)", short_parts == [short])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: _chunk_guard() / Filter 3 — Chunk Guard
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Filter 3 — Chunk Guard (_chunk_guard)")

# Block exactly at limit — should not be split
at_limit = " ".join([f"word{i}" for i in range(150)])
chunks_at = ingest._chunk_guard(at_limit)
check("Block of 150 words returns 1 chunk", len(chunks_at) == 1)

# Block of 267 words (max observed in EDA) — should split
over_limit = " ".join([f"word{i}" for i in range(267)])
chunks_over = ingest._chunk_guard(over_limit)
check("267-word block splits into chunks", len(chunks_over) > 1,
      detail=f"267 words -> {len(chunks_over)} chunks")
check("All chunks ≤ 150 words",
      all(len(c.split()) <= 150 for c in chunks_over),
      detail=f"Word counts: {[len(c.split()) for c in chunks_over]}")
check("No words lost across chunks",
      sum(len(c.split()) for c in chunks_over) == 267,
      detail=f"Total words: {sum(len(c.split()) for c in chunks_over)}")

# Block below limit — single pass-through
short_block = "Revenue increased 10 percent year over year driven by warehouse expansion."
short_chunks = ingest._chunk_guard(short_block)
check("Short block unchanged by chunk guard", short_chunks == [short_block])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: End-to-end clean_sentences() pipeline — full EDA sample
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] End-to-end clean_sentences() pipeline")

# Composite sample drawn from all four EDA companies
composite_sample = [
    "Item 7.",                                    # HEADER → DROP
    "Item 1A",                                    # HEADER → DROP
    "The Company's gross margins are subject to volatility and downward pressure due to a variety of "
    "factors including: \u25cf continued industry-wide global product pricing pressures and product "
    "pricing actions that the Company may take in response to such pressures; \u25cf increased competition; "
    "\u25cf the Company's ability to effectively stimulate demand for certain of its products and services; "
    "\u25cf compressed product life cycles; \u25cf potential increases in the cost of components outside "
    "manufacturing services and developing acquiring and delivering content for the Company's services.",
    # ↑ Apple 127-word bulleted sentence → should split at ●
    "Highlights for fiscal year 2018 included opening 25 new warehouses net sales increased 10 percent "
    "to 138434 driven by a 9 percent increase in comparable sales membership fee revenue increased 10 "
    "percent to 3142 gross margin percentage decreased 29 basis points SG and A expenses as a percentage "
    "of net sales decreased 24 basis points the effective tax rate in 2018 was 28.4 percent and was "
    "favorably impacted by the 2017 Tax Act and net tax benefits of 57 million dollars.",
    # ↑ Costco 200-word consolidated sentence → chunk guard should kick in
]

full_clean, full_stats = ingest.clean_sentences(composite_sample)

check("2 headers dropped in composite", full_stats["headers_dropped"] == 2,
      detail=f"headers_dropped={full_stats['headers_dropped']}")
check("At least 1 bullet split occurred", full_stats["bullet_splits"] >= 1,
      detail=f"bullet_splits={full_stats['bullet_splits']}")
check("All output blocks ≤ 150 words",
      all(len(b.split()) <= 150 for b in full_clean),
      detail=f"Block word counts: {[len(b.split()) for b in full_clean]}")
check("Output has more blocks than input (after splits)", full_stats["output_blocks"] >= 3,
      detail=f"output_blocks={full_stats['output_blocks']}")

# Stats dict has all expected keys
expected_keys = {"input_sentences", "headers_dropped", "bullet_splits",
                 "chunks_generated", "output_blocks"}
check("Stats dict contains all required keys",
      expected_keys.issubset(full_stats.keys()))

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
passed = sum(results)
total  = len(results)
print("\n" + "=" * 60)
print(f"Results: {passed}/{total} tests passed.")
print("=" * 60 + "\n")

sys.exit(0 if passed == total else 1)
