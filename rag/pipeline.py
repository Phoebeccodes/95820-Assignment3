from __future__ import annotations
import os, re, json
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def read_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    # Try a few encodings; fall back to byte decode with ignore
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return p.read_text(encoding=enc)
        except UnicodeDecodeError:
            pass
    return p.read_bytes().decode("utf-8", errors="ignore")

def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+max_chars]
        chunks.append(chunk)
        i += max(1, max_chars - overlap)
    return [c.strip() for c in chunks if c.strip()]

@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    meta: Dict[str, Any]

class SimpleIndex:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunks: List[Chunk] = []
        self.matrix = None

    def build(self, chunks: List[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in order]

def load_corpus(corpus_csv: str, repo_root: str) -> List[Chunk]:
    import pandas as pd
    df = pd.read_csv(corpus_csv)
    chunks: List[Chunk] = []
    for _, row in df.iterrows():
        url = str(row["url"])
        if not url or not url.startswith("docs/"):
            # skip external urls in demo; user can replace with local files
            continue
        text = read_text(os.path.join(repo_root, url))
        for j, piece in enumerate(chunk_text(text)):
            chunks.append(Chunk(
                doc_id=row["id"],
                chunk_id=f"{row['id']}_c{j+1}",
                text=piece,
                meta={"title": row["title"], "source": url}
            ))
    return chunks

def answer_with_citations(query: str, hits: List[Tuple[Chunk, float]], max_chars: int = 900) -> Dict[str, Any]:
    joined = ""
    citations = []
    for ch, score in hits:
        snippet = ch.text.strip().replace("\n", " ")
        citations.append({
            "doc_id": ch.doc_id,
            "title": ch.meta["title"],
            "source": ch.meta["source"],
            "score": round(score, 3),
        })
        if len(joined) + len(snippet) < max_chars:
            joined += " " + snippet

    # Clean up repeated spaces and trim
    joined = re.sub(r"\s+", " ", joined.strip())

    # Split into sentences and join into a readable paragraph
    sentences = re.split(r'(?<=[.!?])\s+', joined)
    paragraph = " ".join(sentences[:6])

    answer = (
        "Here’s what the corpus suggests based on retrieved sources: "
        + paragraph
        if paragraph
        else "Not enough context found in the corpus. Please add more sources under docs/."
    )

    return {
        "answer": answer,
        "citations": citations,
        "support_context": joined,
    }

class RAGPipeline:
    def __init__(self, repo_root: str):
        self.repo_root = repo_root
        self.index = SimpleIndex()
        self.ready = False

    def build(self, corpus_csv: str):
        chunks = load_corpus(corpus_csv, self.repo_root)
        if not chunks:
            self.ready = True  # allow running but answers will abstain
            self.index.build([Chunk("EMPTY","EMPTY_c1","",{"title":"Empty","source":""})])
            return
        self.index.build(chunks)
        self.ready = True

    def ask(self, query: str, k: int = 5) -> Dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Call build() first")
        hits = self.index.search(query, k=k)

        out = answer_with_citations(query, hits)
        out["query"] = query
        out["retrieved_ids"] = [h[0].chunk_id for h in hits]

        # NEW: provide contexts RAGAS can use
        out["contexts"] = [h[0].text for h in hits]
        out["contexts_meta"] = [
            {"doc_id": h[0].doc_id, "title": h[0].meta["title"], "source": h[0].meta["source"]}
            for h in hits
        ]

        vec = self.index.vectorizer
        qv = vec.transform([query])
        sv = vec.transform([out["support_context"]])
        from sklearn.metrics.pairwise import cosine_similarity
        out["support_score"] = float(cosine_similarity(qv, sv)[0][0]) if out["support_context"] else 0.0
        return out
