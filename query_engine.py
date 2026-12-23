import math
import os
import re
from collections import Counter
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

import chromadb
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types

MODEL_NAME = "gemini-3.5-flash-lite"
REFUSAL_STRING = "I cannot answer this based on the provided NASA ARSET course materials."

_COLLECTION_CACHE = None
_BM25_CACHE = None

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "and", "or", "with", "by", "from", "at", "as", "be", "that", "this", "it",
    "what", "how", "why", "when", "where", "which", "who", "do", "does", "can",
}


def tokenize(text: str):
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1]


def get_chroma_collection():
    """Returns cached persistent ChromaDB collection."""
    global _COLLECTION_CACHE
    if _COLLECTION_CACHE is not None:
        return _COLLECTION_CACHE

    current_dir = os.path.dirname(os.path.abspath(__file__))
    db_folder = os.path.join(current_dir, "chroma_db")
    if not os.path.exists(db_folder):
        raise FileNotFoundError(
            f"Database directory '{db_folder}' not found. Run 'python build_index.py' first."
        )

    client = chromadb.PersistentClient(path=db_folder)
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()
    _COLLECTION_CACHE = client.get_collection(
        name="nasa_remote_sensing",
        embedding_function=embedding_fn,
    )
    return _COLLECTION_CACHE


def _get_bm25_index():
    """Builds and caches a lightweight BM25 index over all Chroma chunks."""
    global _BM25_CACHE
    if _BM25_CACHE is not None:
        return _BM25_CACHE

    collection = get_chroma_collection()
    all_data = collection.get(include=["documents", "metadatas"])
    ids = all_data["ids"]
    docs = all_data["documents"]
    metas = all_data["metadatas"]

    tokenized_docs = [tokenize(d) for d in docs]
    doc_lens = [len(t) for t in tokenized_docs]
    avgdl = sum(doc_lens) / max(len(doc_lens), 1)
    df = Counter()
    tf_list = []
    for toks in tokenized_docs:
        counts = Counter(toks)
        tf_list.append(counts)
        for term in counts:
            df[term] += 1

    _BM25_CACHE = {
        "ids": ids,
        "docs": docs,
        "metas": metas,
        "tf": tf_list,
        "df": df,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "N": len(docs),
    }
    return _BM25_CACHE


def bm25_rank(query: str, top_k: int = 20):
    """Ranks all chunks by Okapi BM25 lexical relevance."""
    idx = _get_bm25_index()
    q_terms = tokenize(query)
    if not q_terms or idx["N"] == 0:
        return []

    k1, b = 1.5, 0.75
    scores = []
    N = idx["N"]
    avgdl = idx["avgdl"]

    for i in range(N):
        score = 0.0
        dl = idx["doc_lens"][i]
        tf = idx["tf"][i]
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            n_q = idx["df"][term]
            idf = math.log(1.0 + (N - n_q + 0.5) / (n_q + 0.5))
            score += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-6)))))
        if score > 0.0:
            scores.append((score, i))

    scores.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": idx["ids"][i],
            "document": idx["docs"][i],
            "metadata": idx["metas"][i],
            "score": sc,
        }
        for sc, i in scores[:top_k]
    ]


def reciprocal_rank_fusion(dense_items, bm25_items, k: int = 60, top_n: int = 8):
    """Fuses dense semantic ranks and BM25 lexical ranks via Reciprocal Rank Fusion."""
    fused = {}
    for rank, item in enumerate(dense_items, start=1):
        cid = item["id"]
        entry = fused.setdefault(cid, {"item": item, "rrf": 0.0})
        entry["rrf"] += 1.0 / (k + rank)

    for rank, item in enumerate(bm25_items, start=1):
        cid = item["id"]
        entry = fused.setdefault(cid, {"item": item, "rrf": 0.0})
        entry["rrf"] += 1.0 / (k + rank)

    ranked = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)
    return [x["item"] for x in ranked[:top_n]]


def retrieve_context(query: str, n_results: int = 8, mode: str = "hybrid"):
    """Retrieves top-N chunks via dense-only or hybrid (Dense + BM25 RRF)."""
    collection = get_chroma_collection()
    fetch_k = n_results if mode == "dense" else max(n_results * 3, 20)
    raw = collection.query(query_texts=[query], n_results=fetch_k)

    dense_items = [
        {
            "id": raw["ids"][0][i],
            "document": raw["documents"][0][i],
            "metadata": raw["metadatas"][0][i],
        }
        for i in range(len(raw["ids"][0]))
    ]

    if mode == "dense":
        selected = dense_items[:n_results]
    else:
        bm25_items = bm25_rank(query, top_k=fetch_k)
        selected = reciprocal_rank_fusion(dense_items, bm25_items, k=60, top_n=n_results)

    formatted_blocks = []
    for item in selected:
        src = item["metadata"]["source"]
        page = item["metadata"]["page"]
        formatted_blocks.append(f"[{src} p.{page}]: {item['document'].strip()}")

    results_compat = {
        "ids": [[x["id"] for x in selected]],
        "documents": [[x["document"] for x in selected]],
        "metadatas": [[x["metadata"] for x in selected]],
    }
    return "\n\n---\n\n".join(formatted_blocks), results_compat


def ask_nasa_engine(query: str, n_results: int = 8, mode: str = "hybrid"):
    """Retrieves context and generates a citation-grounded Gemini response."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

    context_text, raw_results = retrieve_context(query, n_results=n_results, mode=mode)
    system_instruction = (
        "You are an expert NASA Remote Sensing and Earth Observation Operations Assistant. "
        "Answer technical questions accurately and concisely using ONLY the provided excerpts.\n\n"
        "STRICT GROUNDING PROTOCOL:\n"
        "1. Base your answer EXCLUSIVELY on the provided context excerpts. Do not use external knowledge.\n"
        f"2. If the excerpts do not contain sufficient evidence to answer the question, reply with ONLY:\n   {REFUSAL_STRING}\n"
        "3. Every factual claim MUST include an inline citation matching the exact bracketed tag from the excerpts (e.g., [NASA_ARSET_Course_Notes2.pdf p.13]).\n"
    )
    prompt = f"CONTEXT EXCERPTS:\n{context_text}\n\nUSER QUESTION:\n{query}"

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
    )
    return response.text.strip(), raw_results


if __name__ == "__main__":
    import sys
    user_query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is Aerosol Optical Depth and how do satellites measure it?"
    ans, meta = ask_nasa_engine(user_query)
    print(ans)
