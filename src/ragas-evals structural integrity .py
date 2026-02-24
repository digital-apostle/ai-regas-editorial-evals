import os
import re
import pandas as pd
from datasets import Dataset
from pathlib import Path
from dotenv import load_dotenv
from difflib import SequenceMatcher

from openai import AsyncOpenAI
from ragas import evaluate
from ragas.llms import llm_factory
from ragas.embeddings import OpenAIEmbeddings

# Legacy metrics that work with evaluate() in your setup
from ragas.metrics import SemanticSimilarity, RubricsScore

print("Script started")

# ============================================================
# Deterministic helpers (STRUCTURAL INTEGRITY + LEAD SIMILARITY)
# ============================================================

def normalize_newlines(t: str) -> str:
    """
    Minimal normalization ONLY to standardize newline representation.
    Does NOT remove whitespace or change content.
    """
    if t is None:
        return ""
    return str(t).replace("\r\n", "\n").replace("\r", "\n")

def split_paras(t: str):
    """
    Split paragraphs on blank lines.
    Preserves content exactly (no whitespace collapsing).
    """
    t = normalize_newlines(t).strip()
    return [p for p in re.split(r"\n\s*\n+", t) if p.strip()]

def split_sents(t: str):
    """
    Split sentences without collapsing internal whitespace.
    Only trims the outer edges of each sentence.
    """
    t = normalize_newlines(t).strip()
    # split on punctuation followed by whitespace/newline
    parts = re.split(r"(?<=[.!?])[\s\n]+", t)
    return [s.strip() for s in parts if s.strip()]

def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))

def structural_fidelity(reference: str, response: str) -> float:
    """
    0..1 where higher = more preserved structure (paragraph count + exact sentence overlap)
    Note: paragraph similarity is clamped to [0,1] so it never goes negative.
    """
    ref_paras, rsp_paras = split_paras(reference), split_paras(response)
    ref_sents, rsp_sents = split_sents(reference), split_sents(response)

    para_sim = 1.0 - (abs(len(ref_paras) - len(rsp_paras)) / max(1, len(ref_paras)))
    para_sim = max(0.0, min(1.0, para_sim))  # prevent negative values

    sent_sim = jaccard(ref_sents, rsp_sents)

    return 0.6 * para_sim + 0.4 * sent_sim

def lead_similarity(reference: str, response: str, n_chars: int = 450) -> float:
    """
    0..1 similarity of the "lead" (first n_chars).
    Uses raw text (only normalizes newline style), no whitespace collapsing.
    """
    a = normalize_newlines(reference)[:n_chars]
    b = normalize_newlines(response)[:n_chars]
    return SequenceMatcher(None, a, b).ratio()

# ============================================================
# Hard caps for rubric scores (1..5)
# ============================================================

def cap_voice(llm_voice_1to5: float, structural_integrity: float) -> float:
    """
    Caps voice score using deterministic rewrite signal.
    Interpret: heavy rewriting makes "same author" less plausible.
    """
    if structural_integrity < 0.60:
        return min(llm_voice_1to5, 3)
    if structural_integrity < 0.70:
        return min(llm_voice_1to5, 4)
    return llm_voice_1to5

def cap_narrative(llm_narr_1to5: float, structural_integrity: float, lead_sim: float) -> float:
    """
    Caps narrative score using deterministic lead similarity + (optional) structural integrity gate.
    Interpret: if the lead framing changed a lot, narrative alignment cannot be perfect.
    """
    # Strong lead drift caps hard
    if lead_sim < 0.45:
        capped = min(llm_narr_1to5, 2)
    elif lead_sim < 0.60:
        capped = min(llm_narr_1to5, 3)
    elif lead_sim < 0.75:
        capped = min(llm_narr_1to5, 4)
    else:
        capped = llm_narr_1to5

    # Optional additional cap: heavy rewrite implies narrative drift risk
    if structural_integrity < 0.60:
        capped = min(capped, 3)

    return capped

def score_1to5_to_0to1(s: float) -> float:
    return (float(s) - 1.0) / 4.0

# ============================================================
# Environment + Paths
# ============================================================

# Load .env from project root (one level up from /src)
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")
print("API key loaded successfully")

BASE_DIR = Path(__file__).resolve().parent  # /src
INPUT_XLSX = BASE_DIR / "eval_cases.xlsx"
OUTPUT_XLSX = BASE_DIR / "eval_scored.xlsx"
SHEET_NAME = "Sheet1"

# ============================================================
# Column names in Excel
# ============================================================

ID_COL = "id"
SOURCE_COL = "source"        # reference text (e.g., Reuters)
RESPONSE_COL = "response"    # AI output
PUBLISHED_COL = "published"  # Editorial output

# ============================================================
# 1) Load Excel
# ============================================================

print("Loading Excel file")
print("Looking for file at:", INPUT_XLSX)
print("File exists:", INPUT_XLSX.exists())

df = pd.read_excel(INPUT_XLSX, sheet_name=SHEET_NAME)

required_cols = [ID_COL, SOURCE_COL, RESPONSE_COL, PUBLISHED_COL]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required column(s) in Excel: {missing}")

# Evaluate only rows that have source + response
work = df.dropna(subset=[SOURCE_COL, RESPONSE_COL,PUBLISHED_COL]).copy()


print("Loaded Excel file")
print("Rows total:", len(df), "| Rows to evaluate:", len(work))

# ============================================================
# 2) Build Dataset for Ragas (Source → AI)
# ============================================================

# Provide a consistent instruction context (helps rubric scoring)
work["user_input"] = (
    "Compare the AI draft (response) to the published editor version (reference). "
    "Score closeness, not quality. "
    "Do NOT reward improvements or penalize differences in length. "
    "Evaluate whether the AI draft matches the published version’s voice and narrative framing."
)
REFERENCE_FOR_EVAL = PUBLISHED_COL

ds = Dataset.from_pandas(
    work[[ID_COL, "user_input", REFERENCE_FOR_EVAL, RESPONSE_COL]].rename(
        columns={
            ID_COL: "id",
            "user_input": "user_input",
            REFERENCE_FOR_EVAL: "reference",
            RESPONSE_COL: "response",
        }
    )
)

# ============================================================
# 3) Models + Metrics
# ============================================================
from ragas.cache import DiskCacheBackend

client = AsyncOpenAI(api_key=api_key)
cache = DiskCacheBackend()

""" llm = llm_factory("gpt-4o-mini", client=client, max_tokens=300, temperature=0) """

llm = llm_factory("gpt-4o-mini", client=client, cache=cache, max_tokens=300, temperature=0)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    client=client
)

semantic_metric = SemanticSimilarity(embeddings=embeddings)

# Voice Alignment rubric (1..5)
voice_rubric = {
    "score1_description": (
        "AI voice is clearly different from the published version. "
        "Tone, register, cadence, or level of formality differ substantially."
    ),
    "score2_description": (
        "Noticeable voice drift. Several sentences use phrasing, register, or tone "
        "that does not match the published version."
    ),
    "score3_description": (
        "Partial alignment. Some tone or cadence differences exist, but the overall voice is moderately similar."
    ),
    "score4_description": (
        "Strong alignment. Minor tone or phrasing differences only; largely the same editorial voice."
    ),
    "score5_description": (
        "Nearly identical voice to the published version. "
        "Tone, register, cadence, and stylistic restraint closely match."
    )
}

# Narrative Alignment rubric (1..5)
narrative_rubric = {
    "score1_description": (
        "Narrative framing is substantially different from the published version. "
        "Lead focus, emphasis, or ordering of key context is clearly changed."
    ),
    "score2_description": (
        "Noticeable shift in emphasis or story angle compared to the published version."
    ),
    "score3_description": (
        "Some differences in framing or ordering, but the core narrative emphasis is broadly similar."
    ),
    "score4_description": (
        "Minor differences in ordering or phrasing, but overall emphasis and lead framing match the published version."
    ),
    "score5_description": (
        "Narrative emphasis and lead framing closely match the published version."
    )
}

voice_metric = RubricsScore(name="voice_alignment_1to5", llm=llm, rubrics=voice_rubric)
narrative_metric = RubricsScore(name="narrative_alignment_1to5", llm=llm, rubrics=narrative_rubric)

metrics = [
    semantic_metric,
    voice_metric,
    narrative_metric,
]

# ============================================================
# 4) Run evals
# ============================================================

print("Running evaluation...")
result = evaluate(ds, metrics=metrics)
scores = result.to_pandas()

if len(scores) != len(work):
    raise ValueError(f"Score rows ({len(scores)}) != evaluated rows ({len(work)})")

# ============================================================
# 5) Attach scores back (index-aligned, no merge)
# ============================================================

work_scored = work.copy()

# Ragas metrics
work_scored["semantic_similarity"] = scores["semantic_similarity"].to_numpy()
work_scored["voice_alignment_1to5"] = scores["voice_alignment_1to5"].to_numpy()
work_scored["narrative_alignment_1to5"] = scores["narrative_alignment_1to5"].to_numpy()

work_scored["voice_alignment"] = work_scored["voice_alignment_1to5"].map(score_1to5_to_0to1)
work_scored["narrative_alignment"] = work_scored["narrative_alignment_1to5"].map(score_1to5_to_0to1)

# Deterministic axis: Structural Integrity (Source → AI)
work_scored["structural_integrity"] = [
    structural_fidelity(
        str(work_scored.loc[i, REFERENCE_FOR_EVAL]),
        str(work_scored.loc[i, RESPONSE_COL])
    )
    for i in work_scored.index
]

# Deterministic proxy for narrative drift: Lead Similarity (Source → AI)
work_scored["lead_similarity"] = [
    lead_similarity(
        str(work_scored.loc[i, REFERENCE_FOR_EVAL]),
        str(work_scored.loc[i, RESPONSE_COL])
    )
    for i in work_scored.index
]

# Apply caps (1..5) using deterministic signals
work_scored["voice_alignment_capped_1to5"] = [
    cap_voice(
        float(work_scored.loc[i, "voice_alignment_1to5"]),
        float(work_scored.loc[i, "structural_integrity"]),
    )
    for i in work_scored.index
]

work_scored["narrative_alignment_capped_1to5"] = [
    cap_narrative(
        float(work_scored.loc[i, "narrative_alignment_1to5"]),
        float(work_scored.loc[i, "structural_integrity"]),
        float(work_scored.loc[i, "lead_similarity"]),
    )
    for i in work_scored.index
]

# Convert capped 1..5 -> 0..1
work_scored["voice_alignment_capped"] = work_scored["voice_alignment_capped_1to5"].map(score_1to5_to_0to1)
work_scored["narrative_alignment_capped"] = work_scored["narrative_alignment_capped_1to5"].map(score_1to5_to_0to1)

# ============================================================
# 6) Write back to Excel (preserve non-evaluated rows)
# ============================================================

df_out = df.copy()

cols_to_write = [
    # Base metrics
    "semantic_similarity",
    "structural_integrity",
    "lead_similarity",
    # Raw rubric scores
    "voice_alignment_1to5",
    "voice_alignment",
    "narrative_alignment_1to5",
    "narrative_alignment",
    # Capped rubric scores (what you’ll use in the spider graph)
    "voice_alignment_capped_1to5",
    "voice_alignment_capped",
    "narrative_alignment_capped_1to5",
    "narrative_alignment_capped",
]

for col in cols_to_write:
    if col not in df_out.columns:
        df_out[col] = pd.NA

for col in cols_to_write:
    df_out.loc[work_scored.index, col] = work_scored[col].values

df_out.to_excel(OUTPUT_XLSX, index=False)

print(f"Done. Wrote scored file to: {OUTPUT_XLSX}")
print(df_out[[ID_COL,
              "semantic_similarity",
              "structural_integrity",
              "lead_similarity",
              "voice_alignment_1to5",
              "voice_alignment_capped_1to5",
              "narrative_alignment_1to5",
              "narrative_alignment_capped_1to5"]].head())
print("Evaluation complete.")