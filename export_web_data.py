#!/usr/bin/env python3
"""Export NASA ARSET chunks, embeddings, and benchmark data for the static VERA web app."""
import json
import math
import os
import shutil
import sqlite3
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "public" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_env_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def load_chunks():
    """Load deduplicated chunks via ingest.py, falling back to chroma_db/chroma.sqlite3."""
    try:
        from ingest import process_pdf_folder
        raw = process_pdf_folder(str(ROOT / "data"), chunk_size=600, chunk_overlap=120)
        if raw:
            return [
                {
                    "id": c["chunk_id"],
                    "text": c["text"],
                    "source": c["metadata"]["source"],
                    "page": int(c["metadata"]["page"]),
                }
                for c in raw
            ]
    except Exception as exc:
        print(f"[!] ingest.py skipped ({exc}); reading from chroma_db/chroma.sqlite3...")

    db_path = ROOT / "chroma_db" / "chroma.sqlite3"
    if not db_path.exists():
        raise RuntimeError("Neither ingest.py nor chroma_db/chroma.sqlite3 could provide chunks.")

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("""
        SELECT e.embedding_id,
               MAX(CASE WHEN m.key = 'chroma:document' THEN m.string_value END) AS doc,
               MAX(CASE WHEN m.key = 'source' THEN m.string_value END) AS src,
               MAX(CASE WHEN m.key = 'page' THEN m.int_value END) AS pg
        FROM embeddings e
        JOIN embedding_metadata m ON e.id = m.id
        GROUP BY e.id
        ORDER BY src, pg, e.embedding_id
    """)
    rows = cur.fetchall()
    conn.close()
    return [
        {"id": r[0], "text": r[1] or "", "source": r[2] or "Unknown", "page": int(r[3] or 0)}
        for r in rows
        if r[1]
    ]


def normalize_vec(vec):
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 4) for v in vec]


def embed_batch(texts, api_key: str, model: str, dim: int = 256):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents?key={api_key}"
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": t}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": dim,
            }
            for t in texts
        ]
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [normalize_vec(e["values"]) for e in data["embeddings"]]


def build_embeddings(chunks, api_key: str):
    if not api_key:
        print("[!] GEMINI_API_KEY not found — exporting BM25-only index (no dense vectors).")
        return None, None
    for model in ("gemini-embedding-001", "text-embedding-004"):
        try:
            vectors = []
            batch_size = 40
            for i in range(0, len(chunks), batch_size):
                batch_texts = [c["text"] for c in chunks[i : i + batch_size]]
                vectors.extend(embed_batch(batch_texts, api_key, model, dim=256))
            print(f"[+] Embedded {len(vectors)} chunks with {model} (256-dim normalized)")
            return model, vectors
        except Exception as exc:
            print(f"[!] Embedding model {model} failed: {exc}")
    return None, None


def main():
    chunks = load_chunks()
    print(f"[*] Loaded {len(chunks)} chunks across {len({c['source'] for c in chunks})} PDFs")

    api_key = load_env_key()
    embed_model, vectors = build_embeddings(chunks, api_key)

    if vectors:
        for c, vec in zip(chunks, vectors):
            c["embedding"] = vec

    index_payload = {
        "embedding_model": embed_model,
        "embedding_dim": 256 if vectors else 0,
        "chunk_count": len(chunks),
        "sources": sorted({c["source"] for c in chunks}),
        "chunks": chunks,
    }
    out_index = OUT_DIR / "index.json"
    out_index.write_text(json.dumps(index_payload, separators=(",", ":")), encoding="utf-8")
    print(f"[+] Wrote {out_index} ({out_index.stat().st_size // 1024} KB)")

    for fname in ("benchmark_results.json", "retrieval_ablation.json"):
        src = ROOT / "eval" / fname
        if src.exists():
            shutil.copy2(src, OUT_DIR / fname)
            print(f"[+] Copied eval/{fname} -> public/data/{fname}")


if __name__ == "__main__":
    main()
