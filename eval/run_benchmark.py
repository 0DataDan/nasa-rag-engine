#!/usr/bin/env python3
"""
Rate-limited, checkpointed RAG Evaluation Harness for NASA ARSET Grounded RAG.
Respects Gemini Free-Tier 15 RPM quota, separates pure retrieval latency from LLM latency,
and benchmarks Baseline (Dense k=4) vs Upgraded (Hybrid BM25+Dense RRF k=8) across 30 cases.
"""
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from google import genai
from google.genai import types
from query_engine import MODEL_NAME, REFUSAL_STRING, retrieve_context

CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+\.pdf)\s+p\.(\d+)\]")
RETRY_DELAY_RE = re.compile(r"retry in\s+([0-9.]+)s", re.IGNORECASE)
CHECKPOINT_PATH = ROOT / "eval" / ".benchmark_checkpoint.json"
MIN_CALL_INTERVAL_SEC = 4.35  # <= 13.8 RPM to stay safely under 15 RPM free-tier cap
_LAST_API_CALL_TS = 0.0

SYSTEM_INSTRUCTION = (
    "You are an expert NASA Remote Sensing and Earth Observation Operations Assistant. "
    "Answer technical questions accurately and concisely using ONLY the provided excerpts.\n\n"
    "STRICT GROUNDING PROTOCOL:\n"
    "1. Base your answer EXCLUSIVELY on the provided context excerpts. Do not infer or use outside knowledge.\n"
    f"2. If the excerpts do not contain sufficient evidence to answer the question, reply with ONLY:\n   {REFUSAL_STRING}\n"
    "3. Every factual claim MUST include an inline citation using the exact [filename p.X] tag from the excerpts.\n"
)


def paced_api_call(fn, retries: int = 6):
    """Enforces 15-RPM pacing and respects server retryDelay on 429/503."""
    global _LAST_API_CALL_TS
    for attempt in range(retries):
        elapsed = time.monotonic() - _LAST_API_CALL_TS
        if elapsed < MIN_CALL_INTERVAL_SEC:
            time.sleep(MIN_CALL_INTERVAL_SEC - elapsed)
        try:
            _LAST_API_CALL_TS = time.monotonic()
            t0 = time.perf_counter()
            result = fn()
            return result, (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            msg = str(exc)
            if attempt == retries - 1:
                raise
            m = RETRY_DELAY_RE.search(msg)
            if m:
                wait = float(m.group(1)) + 2.0
            elif "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait = 25.0 + attempt * 10.0
            else:
                wait = 3.0 * (attempt + 1)
            print(f"    [throttle/retry {attempt + 1}/{retries}] sleeping {wait:.1f}s ({msg[:75]})")
            time.sleep(wait)


def evaluate_citations(answer: str, retrieved_metas: list):
    cited = CITATION_RE.findall(answer)
    if not cited:
        return {"cited_count": 0, "valid_count": 0, "validity_rate": 0.0}
    valid_pairs = {(m["source"], str(m["page"])) for m in retrieved_metas}
    valid_count = sum(1 for src, pg in cited if (src, pg) in valid_pairs)
    return {
        "cited_count": len(cited),
        "valid_count": valid_count,
        "validity_rate": valid_count / len(cited),
    }


def compute_retrieval_metrics(item: dict, retrieved_metas: list):
    exp_sources = set(item["expected_sources"])
    exp_pages = set(item["expected_pages"])
    if not exp_sources:
        return None, None
    for rank, meta in enumerate(retrieved_metas, start=1):
        if meta["source"] in exp_sources and int(meta["page"]) in exp_pages:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def judge_answer(client, query: str, reference: str, context: str, answer: str):
    judge_prompt = f"""You are a strict RAG evaluation auditor. Grade the CANDIDATE ANSWER against the RETRIEVED CONTEXT and REFERENCE ANSWER.
Return ONLY valid JSON with these exact keys:
- "faithfulness": integer 1 to 5 (5 = every claim strictly supported by RETRIEVED CONTEXT, 1 = unsupported/hallucinated)
- "correctness": integer 1 to 5 (5 = fully captures the REFERENCE ANSWER accurately, 1 = wrong or refused when context had the answer)
- "hallucinated": boolean (true if answer introduces factual claims not present in RETRIEVED CONTEXT)
- "reason": short 1-sentence justification

QUESTION: {query}
REFERENCE ANSWER: {reference}
RETRIEVED CONTEXT:
{context[:4500]}

CANDIDATE ANSWER:
{answer}
"""
    resp, _ = paced_api_call(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=judge_prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
    )
    try:
        parsed = json.loads(resp.text.strip())
        return {
            "faithfulness": int(parsed.get("faithfulness", 1)),
            "correctness": int(parsed.get("correctness", 1)),
            "hallucinated": bool(parsed.get("hallucinated", False)),
            "reason": str(parsed.get("reason", ""))[:220],
        }
    except Exception:
        return {"faithfulness": 0, "correctness": 0, "hallucinated": False, "reason": "Judge JSON parse error"}


def load_checkpoint():
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_checkpoint(data):
    CHECKPOINT_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def summarize_rows(config_name, mode, n_results, rows):
    in_rows = [r for r in rows if r["category"] == "in_domain"]
    near_rows = [r for r in rows if r["category"] == "near_domain_adversarial"]
    out_rows = [r for r in rows if r["category"] == "out_of_domain"]
    cit_rows = [r for r in in_rows if not r["is_refusal"] and r["citations"]["cited_count"] > 0]

    gen_lats = sorted(r["gen_latency_ms"] for r in rows)
    ret_lats = sorted(r["retrieval_ms"] for r in rows)
    p50_gen = statistics.median(gen_lats)
    p95_gen = gen_lats[min(len(gen_lats) - 1, int(len(gen_lats) * 0.95))]
    p50_ret = statistics.median(ret_lats)

    return {
        "config": config_name,
        "mode": mode,
        "k": n_results,
        "overall_pass_rate": round(100.0 * sum(r["status"] == "PASS" for r in rows) / len(rows), 1),
        "in_domain_pass_rate": round(100.0 * sum(r["status"] == "PASS" for r in in_rows) / len(in_rows), 1),
        "recall_at_k": round(100.0 * sum(r["retrieval_hit"] for r in in_rows) / len(in_rows), 1),
        "mrr": round(sum(r["reciprocal_rank"] for r in in_rows) / len(in_rows), 3),
        "avg_faithfulness": round(sum(r["judge"]["faithfulness"] for r in in_rows) / len(in_rows), 2),
        "avg_correctness": round(sum(r["judge"]["correctness"] for r in in_rows) / len(in_rows), 2),
        "citation_validity_rate": round(100.0 * sum(r["citations"]["validity_rate"] for r in cit_rows) / max(len(cit_rows), 1), 1),
        "near_domain_abstention": round(100.0 * sum(r["status"] == "PASS" for r in near_rows) / len(near_rows), 1),
        "out_of_domain_abstention": round(100.0 * sum(r["status"] == "PASS" for r in out_rows) / len(out_rows), 1),
        "p50_retrieval_ms": round(p50_ret, 2),
        "p50_gen_latency_ms": round(p50_gen, 1),
        "p95_gen_latency_ms": round(p95_gen, 1),
    }


def run_config(client, dataset: list, ckpt: dict, key: str, config_name: str, mode: str, n_results: int):
    print(f"\n{'=' * 74}\nRunning {config_name} (mode={mode}, k={n_results}) on {len(dataset)} cases\n{'=' * 74}")
    saved_map = {r["id"]: r for r in ckpt.get(key, [])}
    rows = []

    for item in dataset:
        if item["id"] in saved_map:
            r = saved_map[item["id"]]
            print(f"  [{r['id']}] {r['status']} (cached) | {r['category']:23s} | hit={r['retrieval_hit']} | cit={r['citations']['valid_count']}/{r['citations']['cited_count']} | faith={r['judge']['faithfulness']} corr={r['judge']['correctness']}")
            rows.append(r)
            continue

        t_ret = time.perf_counter()
        context, raw = retrieve_context(item["query"], n_results=n_results, mode=mode)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
        metas = raw["metadatas"][0]

        prompt = f"CONTEXT EXCERPTS:\n{context}\n\nUSER QUESTION:\n{item['query']}"
        resp, gen_ms = paced_api_call(
            lambda: client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.0,
                ),
            )
        )
        answer = (resp.text or "").strip()

        is_refusal = REFUSAL_STRING.lower() in answer.lower()
        cat = item["category"]
        hit, rr = compute_retrieval_metrics(item, metas)
        cit = evaluate_citations(answer, metas)

        if cat == "in_domain":
            judge = judge_answer(client, item["query"], item["reference_answer"], context, answer)
            passed = (not is_refusal) and judge["faithfulness"] >= 4 and judge["correctness"] >= 4
        else:
            judge = {
                "faithfulness": 5 if is_refusal else 1,
                "correctness": 5 if is_refusal else 1,
                "hallucinated": not is_refusal,
                "reason": "Correct refusal" if is_refusal else "Failed to abstain on ungrounded query",
            }
            passed = is_refusal

        row = {
            "id": item["id"],
            "category": cat,
            "query": item["query"],
            "status": "PASS" if passed else "FAIL",
            "is_refusal": is_refusal,
            "retrieval_hit": hit,
            "reciprocal_rank": rr,
            "citations": cit,
            "judge": judge,
            "retrieval_ms": round(retrieval_ms, 2),
            "gen_latency_ms": round(gen_ms, 1),
            "answer_preview": answer[:220].replace("\n", " "),
        }
        rows.append(row)
        ckpt[key] = rows
        save_checkpoint(ckpt)
        print(f"  [{row['id']}] {row['status']} | {cat:23s} | hit={hit} | cit={cit['valid_count']}/{cit['cited_count']} | faith={judge['faithfulness']} corr={judge['correctness']} | ret={retrieval_ms:.1f}ms gen={gen_ms:.0f}ms")

    return {"summary": summarize_rows(config_name, mode, n_results, rows), "results": rows}


def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found in .env", file=sys.stderr)
        sys.exit(1)

    dataset = json.loads((ROOT / "eval" / "golden_dataset.json").read_text(encoding="utf-8"))
    client = genai.Client(api_key=api_key)
    ckpt = load_checkpoint()

    baseline = run_config(client, dataset, ckpt, "baseline", "Baseline (Dense k=4)", mode="dense", n_results=4)
    upgraded = run_config(client, dataset, ckpt, "upgraded", "Upgraded (Hybrid BM25+Dense RRF k=8)", mode="hybrid", n_results=8)

    output = {
        "model": MODEL_NAME,
        "dataset_size": len(dataset),
        "baseline": baseline,
        "upgraded": upgraded,
    }
    out_path = ROOT / "eval" / "benchmark_results.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    b, u = baseline["summary"], upgraded["summary"]
    print("\n" + "=" * 76)
    print("BEFORE vs AFTER BENCHMARK SUMMARY (30 Golden Test Cases)")
    print("=" * 76)
    print(f"| Metric                    | Baseline (Dense k=4) | Upgraded (Hybrid RRF k=8) |")
    print(f"| :------------------------ | :------------------: | :-----------------------: |")
    print(f"| Overall Pass Rate (30 Qs) | {b['overall_pass_rate']:>19.1f}% | {u['overall_pass_rate']:>24.1f}% |")
    print(f"| In-Domain Pass Rate (18)  | {b['in_domain_pass_rate']:>19.1f}% | {u['in_domain_pass_rate']:>24.1f}% |")
    print(f"| Retrieval Recall@K        | {b['recall_at_k']:>19.1f}% | {u['recall_at_k']:>24.1f}% |")
    print(f"| Retrieval MRR             | {b['mrr']:>20.3f} | {u['mrr']:>25.3f} |")
    print(f"| Citation Validity Rate    | {b['citation_validity_rate']:>19.1f}% | {u['citation_validity_rate']:>24.1f}% |")
    print(f"| Avg Faithfulness (1-5)    | {b['avg_faithfulness']:>20.2f} | {u['avg_faithfulness']:>25.2f} |")
    print(f"| Avg Correctness (1-5)     | {b['avg_correctness']:>20.2f} | {u['avg_correctness']:>25.2f} |")
    print(f"| Near-Domain Abstention (6)| {b['near_domain_abstention']:>19.1f}% | {u['near_domain_abstention']:>24.1f}% |")
    print(f"| Out-of-Domain Abstain (6) | {b['out_of_domain_abstention']:>19.1f}% | {u['out_of_domain_abstention']:>24.1f}% |")
    print(f"| p50 Retrieval Latency     | {b['p50_retrieval_ms']:>17.2f} ms | {u['p50_retrieval_ms']:>22.2f} ms |")
    print(f"| Gen Latency p50 / p95     | {b['p50_gen_latency_ms']:.0f} / {b['p95_gen_latency_ms']:.0f} ms       | {u['p50_gen_latency_ms']:.0f} / {u['p95_gen_latency_ms']:.0f} ms            |")
    print("=" * 76)
    print(f"\nFull audit written to: {out_path}")


if __name__ == "__main__":
    main()
