import json
import unittest
from pathlib import Path

from eval.run_benchmark import evaluate_citations
from query_engine import get_chroma_collection, reciprocal_rank_fusion, retrieve_context


ROOT = Path(__file__).resolve().parent.parent


class TestNasaRagPipeline(unittest.TestCase):
    def test_chroma_has_no_duplicate_source_paths(self):
        col = get_chroma_collection()
        data = col.get(include=["metadatas"])
        sources = {m["source"] for m in data["metadatas"]}
        self.assertEqual(
            sources,
            {
                "NASA_ARSET_Course_Notes.pdf",
                "NASA_ARSET_Course_Notes2.pdf",
                "NASA_ARSET_Course_Notes3.pdf",
            },
        )
        for src in sources:
            self.assertNotIn("/", src, f"Non-canonical source path found: {src}")

    def test_golden_dataset_schema(self):
        dataset = json.loads((ROOT / "eval" / "golden_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(len(dataset), 30)
        cats = [x["category"] for x in dataset]
        self.assertEqual(cats.count("in_domain"), 18)
        self.assertEqual(cats.count("near_domain_adversarial"), 6)
        self.assertEqual(cats.count("out_of_domain"), 6)
        self.assertEqual(len({x["id"] for x in dataset}), 30)

    def test_rrf_prioritizes_consensus_documents(self):
        dense = [{"id": "A"}, {"id": "B"}, {"id": "C"}]
        bm25 = [{"id": "B"}, {"id": "D"}, {"id": "A"}]
        fused = reciprocal_rank_fusion(dense, bm25, k=60, top_n=3)
        self.assertIn(fused[0]["id"], {"A", "B"})
        self.assertEqual(len(fused), 3)

    def test_citation_validator_flags_invented_pages(self):
        metas = [{"source": "NASA_ARSET_Course_Notes2.pdf", "page": 13}]
        ans = "AE uses 440 nm and 870 nm [NASA_ARSET_Course_Notes2.pdf p.13] and fake [NASA_ARSET_Course_Notes2.pdf p.99]."
        res = evaluate_citations(ans, metas)
        self.assertEqual(res["cited_count"], 2)
        self.assertEqual(res["valid_count"], 1)
        self.assertAlmostEqual(res["validity_rate"], 0.5)

    def test_hybrid_retrieval_finds_angstrom_exponent_page(self):
        _, raw = retrieve_context("What wavelengths calculate the Angstrom Exponent (AE)?", n_results=5, mode="hybrid")
        hits = {(m["source"], m["page"]) for m in raw["metadatas"][0]}
        self.assertIn(("NASA_ARSET_Course_Notes2.pdf", 13), hits)


if __name__ == "__main__":
    unittest.main()
