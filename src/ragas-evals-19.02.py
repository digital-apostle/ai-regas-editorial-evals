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

# NOTE: these are the *legacy* metric classes that work with evaluate()
from ragas.metrics import SemanticSimilarity, FactualCorrectness 

from dotenv import load_dotenv
from pathlib import Path

print("Script started")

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

print("\n=== AUDIT: first 2 evaluated rows (from work) ===")
audit_cols = [ID_COL, SOURCE_COL, RESPONSE_COL, PUBLISHED_COL]
print(work[audit_cols].head(2).to_string(index=True))

print("\nLengths (chars):")
for i in work.index[:2]:
    print(
        f"row_index={i}, id={work.loc[i, ID_COL]} | "
        f"source_len={len(str(work.loc[i, SOURCE_COL]))} | "
        f"response_len={len(str(work.loc[i, RESPONSE_COL]))} | "
        f"published_len={len(str(work.loc[i, PUBLISHED_COL]))}"
    )


print("Loaded Excel file")
# -----------------------------
# 2) Convert to Dataset for Ragas
# -----------------------------

ds = Dataset.from_pandas(
    work[[ID_COL, SOURCE_COL, RESPONSE_COL]].rename(
        columns={ID_COL: "id", SOURCE_COL: "reference", RESPONSE_COL: "response"}
    )
)

print("\n=== AUDIT: dataset row 0 ===")
print("ds[0].keys():", ds[0].keys())
print("id:", ds[0].get("id"))
print("reference (first 300 chars):", ds[0]["reference"][:300])
print("response  (first 300 chars):", ds[0]["response"][:300])


# -----------------------------
# 3) Metrics
# -----------------------------
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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
metrics = [
    SemanticSimilarity(embeddings=embeddings)
]

#metrics = [
#    SemanticSimilarity(embeddings=embeddings),
 #   FactualCorrectness(llm=llm, mode="f1"),
#]
# -----------------------------
# 3) Metrics
# -----------------------------
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# NOTE: LLM not needed for SemanticSimilarity-only. Keep this commented out for now.
# llm = llm_factory(
#     "gpt-4o-mini",
#     client=client,
#     max_tokens=1200,
#     temperature=0,
# )

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    client=client
)

metrics = [
    SemanticSimilarity(embeddings=embeddings)
]

# Uncomment later if you re-enable factual correctness (may need token tuning)
# metrics = [
#     SemanticSimilarity(embeddings=embeddings),
#     FactualCorrectness(llm=llm, mode="f1"),
# ]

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
# 5) Attach scores back (NO MERGE; scores has no id column)
# -----------------------------
# IMPORTANT: do NOT assign scores to df directly (df may have more rows than evaluated subset)
work_scored = work.copy()
work_scored["semantic_similarity"] = scores["semantic_similarity"].to_numpy()

# Create output df (preserving non-evaluated rows)
df_out = df.copy()
if "semantic_similarity" not in df_out.columns:
    df_out["semantic_similarity"] = pd.NA

# Write scores back to the matching original rows using index alignment
df_out.loc[work_scored.index, "semantic_similarity"] = work_scored["semantic_similarity"].values

# -----------------------------
# 6) Write back to Excel
# -----------------------------
df_out.to_excel(OUTPUT_XLSX, index=False)

print(f"Done. Wrote scored file to: {OUTPUT_XLSX}")
print(df_out[[ID_COL, "semantic_similarity"]].head())
print("Evaluation complete.")
