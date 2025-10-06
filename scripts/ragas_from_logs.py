import os, json, glob, re
import pandas as pd
from datasets import Dataset

os.environ["HF_DATASETS_DISABLE_MULTIPROCESSING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# RAGAS (metrics only)
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    answer_relevancy,
    faithfulness
)

# Use only local Hugging Face models
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


# ---------- PATH SETUP ----------
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL_QS = os.path.join(REPO, "data", "eval_questions.jsonl")
LOGS = sorted(glob.glob(os.path.join(REPO, "evaluation", "log_*.json")))


# ---------- HELPERS ----------
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n]


# ---------- LOAD GOLD REFERENCES ----------
gold = {}
if os.path.exists(EVAL_QS):
    with open(EVAL_QS, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            j = json.loads(line)
            q = norm(j.get("question", ""))
            ref = j.get("reference") or j.get("answer") or ""
            if q:
                gold[q] = ref


# ---------- BUILD DATASET ----------
rows = []
for path in LOGS:
    try:
        d = json.load(open(path, encoding="utf-8"))
        q = d.get("query", "")
        a = d.get("answer", "")
        ctx = d.get("contexts", [])
        if not ctx and d.get("support_context"):
            ctx = [d["support_context"]]
        ref = gold.get(norm(q), "")
        rows.append({
            "question": clip(q, 800),
            "answer": clip(a, 1200),
            "contexts": ctx,
            "ground_truth": ref,          # ragas 0.1.9 expects this string
        })
    except Exception as e:
        print(f"⚠️ Skipping {os.path.basename(path)}: {e}")

if not rows:
    raise SystemExit("No usable logs found in evaluation/")

df = pd.DataFrame(rows)
df = df[df["contexts"].map(lambda c: bool(c) and isinstance(c, list))]
print(f"Loaded {len(df)} logs for evaluation.")

ds = Dataset.from_pandas(df)


# ---------- LOCAL MODELS ----------
print("Loading local models…")
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

model_id = "google/flan-t5-small"
tok = AutoTokenizer.from_pretrained(model_id)
mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id)
gen = pipeline("text2text-generation", model=mdl, tokenizer=tok, max_new_tokens=128)
llm = HuggingFacePipeline(pipeline=gen)


# ---------- RUN EVALUATION ----------
print("Running offline RAGAS evaluation… (no OpenAI API used)")
result = evaluate(
    ds,
    metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    embeddings=emb,
    llm=llm,
    raise_exceptions=False,
)

print("\n=== OVERALL SCORES ===")
for k, v in result.items():
    print(f"{k:20s}: {v:.4f}")

# Save
out_path = os.path.join(REPO, "evaluation", "ragas_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f"\nSaved results → {out_path}")