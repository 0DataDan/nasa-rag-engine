#!/usr/bin/env python3
"""Zero-API-call retrieval ablation: Dense vs BM25 vs Hybrid RRF (Recall@1, @3, @5, MRR)."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from query_engine import bm25_rank, retrieve_context


def evaluate_mode(dataset, mode, ks=(1, 3, 5, 8)):
    in_domain = [x for x in dataset if x["category"] == "in_domain"]
    hits = {k: 0 for k in ks}
    rrs = []
    latencies = []

    for item in in_domain:
        exp_sources = set(item["expected_sources"])
        exp_pages = set(item["expected_pages"])

        t0 = time.perf_counter()
        if mode == "bm25":
            ranked = bm25_rank(item["query"], top_k=max(ks))
            metas = [x["metadata"] for x in ranked]
        else:
            _, raw = retrieve_context(item["query"], n_results=max(ks), mode=mode)
            metas = raw["metadatas"][0]
        latencies.append((time.perf_counter() - t0) * 1000.0)

        first_rank = None
        for rank, m in enumerate(metas, start=1):
            if m["source"] in exp_sources and int(m["page"]) in exp_pages:
                first_rank = rank
                break

        rrs.append(1.0 / first_rank if first_rank else 0.0)
        for k in ks:
            if first_rank is not None and first_rank <= k:
                hits[k] += 1

    n = len(in_domain)
    return {
        "mode": mode,
        "recall_at_1": round(100.0 * hits[1] / n, 1),
        "recall_at_3": round(100.0 * hits[3] / n, 1),
        "recall_at_5": round(100.0 * hits[5] / n, 1),
        "recall_at_8": round(100.0 * hits[8] / n, 1),
        "mrr": round(sum(rrs) / n, 3),
        "avg_retrieval_ms": round(sum(latencies) / n, 2),
    }


def main():
    dataset = json.loads((ROOT / "eval" / "golden_dataset.json").read_text(encoding="utf-8"))
    results = [evaluate_mode(dataset, m) for m in ("dense", "bm25", "hybrid")]

    out_path = ROOT / "eval" / "retrieval_ablation.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 76)
    print("RETRIEVAL ABLATION (18 In-Domain Golden Queries — 0 API Calls)")
    print("=" * 76)
    print(f"| Retriever   | Recall@1 | Recall@3 | Recall@5 | Recall@8 |   MRR | Avg Latency |")
    print(f"| :---------- | :------: | :------: | :------: | :------: | :---: | :---------: |")
    for r in results:
        print(
            f"| {r['mode']:<11} | {r['recall_at_1']:>7.1f}% | {r['recall_at_3']:>7.1f}% | "
            f"{r['recall_at_5']:>7.1f}% | {r['recall_at_8']:>7.1f}% | {r['mrr']:>5.3f} | {r['avg_retrieval_ms']:>8.2f} ms |"
        )
    print("=" * 76 + "\n")


if __name__ == "__main__":
    main()
