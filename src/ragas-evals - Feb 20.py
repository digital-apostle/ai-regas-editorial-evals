import os
import pandas as pd
from datasets import Dataset

from ragas import evaluate
#from ragas.metrics import SemanticSimilarity, FactualCorrectness
#from ragas.metrics.collections import SemanticSimilarity, FactualCorrectness

#from openai import OpenAI
from openai import AsyncOpenAI
#from ragas.llms import llm_factory
#from ragas.embeddings import embedding_factory

#from ragas import evaluate
from ragas.llms import llm_factory
from ragas.embeddings import OpenAIEmbeddings

""" # NOTE: these are the *legacy* metric classes that work with evaluate()
from ragas.metrics import SemanticSimilarity, FactualCorrectness  """

from dotenv import load_dotenv
from pathlib import Path

# Legacy metric classes that work with `evaluate()`
# Semantic similarity (legacy metric works with evaluate())
from ragas.metrics import SemanticSimilarity, RubricsScore


print("Script started")

import re

def split_paras(t: str):
    t = t.strip()
    return [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]

def split_sents(t: str):
    t = re.sub(r"\s+", " ", t.strip())
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]

def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))

def structural_fidelity(reference: str, response: str) -> float:
    ref_paras = split_paras(reference)
    rsp_paras = split_paras(response)

    ref_sents = split_sents(reference)
    rsp_sents = split_sents(response)

    # paragraph similarity (penalizes collapsing/merging)
    para_sim = 1.0 - (abs(len(ref_paras) - len(rsp_paras)) / max(1, len(ref_paras)))

    # sentence overlap (penalizes rewrites)
    sent_sim = jaccard(ref_sents, rsp_sents)

    return 0.6 * para_sim + 0.4 * sent_sim

# -----------------------------
# API keys and environment setup
# -----------------------------

load_dotenv()  # loads variables from .env into environment

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")

print("API key loaded successfully")

# -----------------------------
# File paths (relative to this script)
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent   # points to /src

INPUT_XLSX  = BASE_DIR / "eval_cases.xlsx"
OUTPUT_XLSX = BASE_DIR / "eval_scored.xlsx"

SHEET_NAME = "Sheet1"  # change if needed

# -----------------------------
# Column names in your Excel
# -----------------------------
ID_COL        = "id"
SOURCE_COL      = "source"  
RESPONSE_COL  = "response"
#CONSTRAINTS_COL = "constraints"  
PUBLISHED_COL = "published" 

# -----------------------------
# 1) Load local Excel
# -----------------------------
print("Loading Excel file")

df = pd.read_excel(INPUT_XLSX, sheet_name=SHEET_NAME)

# Basic validation
missing = [c for c in [ID_COL, SOURCE_COL, RESPONSE_COL, PUBLISHED_COL] if c not in df.columns]
if missing:
    raise ValueError(f"Missing required column(s) in Excel: {missing}")

# Keep rows that have source + response
work = df.dropna(subset=[SOURCE_COL, RESPONSE_COL]).copy()

# -----------------------------
# Normalize text (remove extra whitespace / line breaks)
# -----------------------------
def norm(x):
    return " ".join(str(x).split())

work[SOURCE_COL] = work[SOURCE_COL].map(norm)
work[RESPONSE_COL] = work[RESPONSE_COL].map(norm)
work[PUBLISHED_COL] = work[PUBLISHED_COL].map(norm)

# Ensure id exists for merge; if not, create one from row number
if ID_COL not in work.columns:
    work[ID_COL] = work.index.astype(str)

import hashlib

def sha10(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]

# Choose what you want to treat as the style reference:
# If you want to judge style vs the published human edit, swap SOURCE_COL -> PUBLISHED_COL below.
REFERENCE_FOR_EVAL = PUBLISHED_COL  # change to PUBLISHED_COL if desired

print("\n=== AUDIT: first 5 evaluated rows (work) ===")
for i in work.index[:5]:
    ref = str(work.loc[i, REFERENCE_FOR_EVAL])
    resp = str(work.loc[i, RESPONSE_COL])
    print(
        f"idx={i} id={work.loc[i, ID_COL]} | "
        f"ref_len={len(ref)} resp_len={len(resp)} | "
        f"ref_sha={sha10(ref)} resp_sha={sha10(resp)}"
    )
    print("REF preview:", ref[:200].replace("\n", "\\n"))
    print("RSP preview:", resp[:200].replace("\n", "\\n"))
    print("---")

print("Loaded Excel file")
print("Rows total:", len(df), "| Rows to evaluate:", len(work))
# -----------------------------
# 2) Convert to Dataset for Ragas
# -----------------------------

""" ds = Dataset.from_pandas(
    work[[ID_COL, SOURCE_COL, RESPONSE_COL]].rename(
        columns={ID_COL: "id", SOURCE_COL: "reference", RESPONSE_COL: "response"}
    )
) """
# IMPORTANT:
# - SemanticSimilarity needs: response, reference
# - RubricsScoreWithReference often expects: user_input, response, reference
# We'll provide a constant user_input for every row.
work["user_input"] = (
    "Shorten the reference by ~50% while preserving the SAME AUTHOR voice. "
    "Prefer deletion over rewriting. Preserve paragraph structure and cadence. "
    "Only minimal punctuation/connectors allowed for readability. "
    "Do NOT reframe or rewrite sentences."
)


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

print("\n=== AUDIT: dataset row 0 keys & preview ===")
print(ds[0].keys())
print("ds[0].id:", ds[0].get("id"))
print("ds[0].reference:", ds[0]["reference"][:200].replace("\n", "\\n"))
print("ds[0].response: ", ds[0]["response"][:200].replace("\n", "\\n"))

print("\n=== AUDIT: dataset row 0 keys & preview ===")
print(ds[1].keys())
print("ds[1].id:", ds[1].get("id"))
print("ds[1].reference:", ds[1]["reference"][:200].replace("\n", "\\n"))
print("ds[1].response: ", ds[1]["response"][:200].replace("\n", "\\n"))
# -----------------------------
# 3) Metrics
# -----------------------------
client = AsyncOpenAI(api_key=api_key)

llm = llm_factory(
    "gpt-4o-mini",
    client=client,
    max_tokens=1200,
    temperature=0,
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    client=client
)

semantic_metric = SemanticSimilarity(embeddings=embeddings)

style_rubric = {
    "score1_description": (
        "DIFFERENT AUTHOR. Heavy rewrite and reframing. Many sentences are paraphrased, "
        "the narrative is re-authored, and paragraph structure is substantially changed. "
        "If the response reads like a newly written summary (even if good), score 1."
    ),
    "score2_description": (
        "MAJOR STYLE DRIFT. Frequent rephrasing and restructuring. Paragraphs are often merged/split "
        "or reordered, and cadence/register noticeably changes. "
        "Hard cap rule: If paragraph boundaries are heavily altered OR many sentences are rewritten, "
        "score must be 2 or lower."
    ),
    "score3_description": (
        "MODERATE DRIFT (MIXED). Some portions are deletion-only and retain the author voice, but there are "
        "several rewritten sentences and/or noticeable structural edits (e.g., multiple paragraph merges). "
        "Hard cap rule: If you see multiple paragraph merges/splits OR multiple sentence rewrites, "
        "the score cannot exceed 3."
    ),
    "score4_description": (
        "MINOR DRIFT. Mostly deletion/compression with only occasional light rephrasing. "
        "Paragraph structure is largely preserved (most original paragraph breaks retained) "
        "and sentence cadence feels native to the reference. "
        "Hard cap rule: If paragraph boundaries are NOT largely preserved, do not give 4."
    ),
    "score5_description": (
        "SAME AUTHOR (STRICT). Primarily deletion-only trimming. The remaining sentences are verbatim or near-verbatim, "
        "and paragraph boundaries are largely preserved (most original paragraph breaks remain). "
        "Only tiny connective edits (commas/and/but) for readability. "
        "Hard cap rule: If there is noticeable sentence rewriting/paraphrasing OR multiple paragraph merges/splits/reordering, "
        "you MUST NOT give 5 (cap at 3)."
    ),
}

style_alignment = RubricsScore(
    name="style_alignment_1to5",
    llm=llm,
    rubrics=style_rubric
)

metrics = [
    semantic_metric,
    style_alignment
]

# -----------------------------
# 4) Run evals
# -----------------------------
print("Running evaluation...")

result = evaluate(ds, metrics=metrics)
scores = result.to_pandas()

# Safety check: ensure 1 score per evaluated row
if len(scores) != len(work):
    raise ValueError(f"Score rows ({len(scores)}) != evaluated rows ({len(work)})")

# -----------------------------
# 5) Attach scores back safely (no merge; rely on row order)
# -----------------------------
work_scored = work.copy()

# Semantic similarity (0..1)
work_scored["semantic_similarity"] = scores["semantic_similarity"].to_numpy()

# Rubric score is typically 1..5
work_scored["style_alignment_1to5"] = scores["style_alignment_1to5"].to_numpy()

# Convert 1..5 -> 0..1 for easier comparison (optional)
work_scored["style_alignment"] = (work_scored["style_alignment_1to5"].astype(float) - 1.0) / 4.0

# -----------------------------
# Structural fidelity score (objective measure)
# -----------------------------
work_scored["structural_fidelity"] = [
    structural_fidelity(
        str(work_scored.loc[i, REFERENCE_FOR_EVAL]),
        str(work_scored.loc[i, RESPONSE_COL])
    )
    for i in work_scored.index
]

def cap_style(score_1to5: float, structural: float) -> float:
    # cap rubric score based on objective disruption
    if structural < 0.60:
        return min(score_1to5, 2)
    if structural < 0.70:
        return min(score_1to5, 3)
    if structural < 0.80:
        return min(score_1to5, 4)
    return score_1to5

work_scored["style_alignment_capped_1to5"] = [
    cap_style(float(work_scored.loc[i, "style_alignment_1to5"]),
              float(work_scored.loc[i, "structural_fidelity"]))
    for i in work_scored.index
]

work_scored["style_alignment_capped"] = (
    (work_scored["style_alignment_capped_1to5"] - 1.0) / 4.0
)


df_out = df.copy()
for col in ["semantic_similarity", "style_alignment_capped_1to5", "style_alignment_capped", "structural_fidelity"]:
    if col not in df_out.columns:
        df_out[col] = pd.NA

df_out.loc[work_scored.index, "semantic_similarity"] = work_scored["semantic_similarity"].values
df_out.loc[work_scored.index, "style_alignment_capped_1to5"] = work_scored["style_alignment_capped_1to5"].values
df_out.loc[work_scored.index, "style_alignment_capped"] = work_scored["style_alignment_capped"].values
df_out.loc[work_scored.index, "structural_fidelity"] = work_scored["structural_fidelity"].values

# -----------------------------
# 6) Write back to Excel
# -----------------------------
df_out.to_excel(OUTPUT_XLSX, index=False)

print(f"Done. Wrote scored file to: {OUTPUT_XLSX}")
print(df_out[[ID_COL, "semantic_similarity", "style_alignment_capped_1to5", "style_alignment_capped", "structural_fidelity"]].head())
print("Evaluation complete.")