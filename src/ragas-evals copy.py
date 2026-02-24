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

# Ensure id exists for merge; if not, create one from row number
if ID_COL not in work.columns:
    work[ID_COL] = work.index.astype(str)
print("Loaded Excel file")
# -----------------------------
# 2) Convert to Dataset for Ragas
# -----------------------------
ds = Dataset.from_pandas(
    work[[ID_COL, SOURCE_COL, RESPONSE_COL]].rename(
        columns={ID_COL: "id", SOURCE_COL: "reference", RESPONSE_COL: "response"}
    )
)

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
# 4) Run evals
# -----------------------------
print("Running evaluation...")


result = evaluate(ds, metrics=metrics)
scores = result.to_pandas()

# scores will have: id, semantic_similarity, factual_correctness (plus metadata columns sometimes)
# scores = scores[["id", "semantic_similarity", "factual_correctness"]].copy()
df["semantic_similarity"] = scores["semantic_similarity"].values

# -----------------------------
# 5) Merge scores back into original df
# -----------------------------
# Merge into the "work" subset first (since that's what we evaluated)
work_scored = work.merge(scores, left_on=ID_COL, right_on="id", how="left").drop(columns=["id"])

# Now place scored values back into the full original df (preserving rows that were not evaluated)
df_out = df.copy()
#for col in ["semantic_similarity", "factual_correctness"]:
for col in ["semantic_similarity"]:
    if col not in df_out.columns:
        df_out[col] = pd.NA

df_out.loc[work_scored.index, "semantic_similarity"] = work_scored["semantic_similarity"].values
#df_out.loc[work_scored.index, "factual_correctness"] = work_scored["factual_correctness"].values

# -----------------------------
# 6) Write back to Excel
# -----------------------------
df_out.to_excel(OUTPUT_XLSX, index=False)

print(f"Done. Wrote scored file to: {OUTPUT_XLSX}")
#print(df_out[[ID_COL, "semantic_similarity", "factual_correctness"]].head())
print(df_out[[ID_COL, "semantic_similarity"]].head())
print("Evaluation complete.")