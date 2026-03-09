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
from ragas.metrics import SemanticSimilarity, RubricsScore, Faithfulness

print("Script started")

# ============================================================
# Deterministic helper (SURFACE SIMILARITY)
# ============================================================

def surface_similarity(reference: str, response: str) -> float:
    """
    0..1 surface-level similarity between editor published version
    and AI output. Higher = closer wording.
    No normalization, no manipulation of content.
    """
    if reference is None or response is None:
        return 0.0
    return SequenceMatcher(None, str(reference), str(response)).ratio()

def score_1to5_to_0to1(s: float) -> float:
    return (float(s) - 1.0) / 4.0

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

def chunk_text_into_contexts(text: str, max_chars: int = 8000) -> list[str]:
    if text is None:
        return []
    parts = [p.strip() for p in re.split(r"\n\s*\n+", str(text)) if p.strip()]
    contexts = []
    buf = ""
    for p in parts:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= max_chars:
            buf += "\n\n" + p
        else:
            contexts.append(buf)
            buf = p
    if buf:
        contexts.append(buf)
    return contexts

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
INPUT_XLSX = BASE_DIR / "cases" / "eval_cases.xlsx"
OUTPUT_XLSX = BASE_DIR / "output" / "eval_scored.xlsx"
SHEET_NAME = "Sheet1"

# ============================================================
# Column names in Excel
# ============================================================

ID_COL = "id"
USE_CASE_COL = "use_case"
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
# 2a) Build Dataset for Faithfulness (Source context → AI)
# ============================================================

work["faithfulness_user_input"] = (
    "Check whether the AI draft (response) is fully supported by the source article context. "
    "Penalize any claims not directly supported or inferable from the context."
)

# Ragas Faithfulness expects retrieved_contexts as a LIST of strings
work["retrieved_contexts"] = work[SOURCE_COL].apply(lambda x: chunk_text_into_contexts(x))

ds_faith = Dataset.from_pandas(
    work[[ID_COL, "faithfulness_user_input", "retrieved_contexts", RESPONSE_COL]].rename(
        columns={
            ID_COL: "id",
            "faithfulness_user_input": "user_input",
            "retrieved_contexts": "retrieved_contexts",
            RESPONSE_COL: "response",
        }
    )
)

# ============================================================
# 2b) Build Dataset for Ragas (AI --> Published Editor version)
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
# 2b) Build Dataset for Faithfulness (Source context → AI)
# ============================================================

work["faithfulness_user_input"] = (
    "Check whether the AI draft (response) is fully supported by the source article context. "
    "Penalize any claims not directly supported or inferable from the context."
)

# Ragas Faithfulness expects retrieved_contexts as a LIST of strings
work["retrieved_contexts"] = work[SOURCE_COL].apply(lambda x: [str(x)])

ds_faith = Dataset.from_pandas(
    work[[ID_COL, "faithfulness_user_input", "retrieved_contexts", RESPONSE_COL]].rename(
        columns={
            ID_COL: "id",
            "faithfulness_user_input": "user_input",
            "retrieved_contexts": "retrieved_contexts",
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
faithfulness_metric = Faithfulness(llm=llm)

# Voice Alignment rubric (1..5)
voice_rubric = {
    "score1_description": (
        "Editorial voice is fundamentally different in emotional intensity, register, and stylistic mode. "
        "One reads as a human-interest narrative while the other reads as analytical or institutional."
    ),
    "score2_description": (
        "Noticeable stylistic shift. Emotional proximity, sentence energy, or narrative intimacy differs significantly."
    ),
    "score3_description": (
        "Moderate stylistic differences. Overall journalistic voice similar but emotional tone differs."
    ),
    "score4_description": (
        "Minor tonal variation only. Emotional proximity and stylistic restraint broadly align."
    ),
    "score5_description": (
        "Nearly identical voice, emotional intensity, and stylistic mode."
    )
}

# Narrative Alignment rubric (1..5)
narrative_rubric = {
    "score1_description": (
        "Narrative positioning is substantially different. One article frames the story around personal emotion "
        "while the other frames it around legal/policy or institutional analysis."
    ),
    "score2_description": (
        "Clear shift in primary emphasis (e.g., emotional case study vs systemic policy issue)."
    ),
    "score3_description": (
        "Some differences in emphasis and structure, but the central story angle remains similar."
    ),
    "score4_description": (
        "Minor ordering or emphasis differences, but both position the story in the same journalistic mode."
    ),
    "score5_description": (
        "Narrative positioning, emphasis, and story angle are nearly identical."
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

print("Running faithfulness evaluation (response grounded in source)...")
result_faith = evaluate(ds_faith, metrics=[faithfulness_metric])
scores_faith = result_faith.to_pandas()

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

# Deterministic axis: Surface Similarity (Editor vs AI)
work_scored["surface_similarity"] = [
    surface_similarity(
        work_scored.loc[i, REFERENCE_FOR_EVAL],
        work_scored.loc[i, RESPONSE_COL]
    )
    for i in work_scored.index
]

work_scored["faithfulness"] = scores_faith["faithfulness"].to_numpy()


# ============================================================
# 6) Write back to Excel (preserve non-evaluated rows)
# ============================================================

df_out = df.copy()

cols_to_write = [
    "faithfulness",
    "semantic_similarity",
    "surface_similarity",
    "voice_alignment_1to5",
    "voice_alignment",
    "narrative_alignment_1to5",
    "narrative_alignment"
]

for col in cols_to_write:
    if col not in df_out.columns:
        df_out[col] = pd.NA

for col in cols_to_write:
    df_out.loc[work_scored.index, col] = work_scored[col].values

df_out.to_excel(OUTPUT_XLSX, index=False)

print(f"Done. Wrote scored file to: {OUTPUT_XLSX}")
print(df_out[[ID_COL,
    "faithfulness",
    "semantic_similarity",
    "surface_similarity",
    "voice_alignment_1to5",
    "voice_alignment",
    "narrative_alignment_1to5",
    "narrative_alignment"]].head())
print("Evaluation complete.")