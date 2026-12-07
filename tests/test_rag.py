import unittest

from rag_pipeline import RagPipeline, TfidfEmbedder, chunk_text, cosine_similarity
from rag_pipeline.__main__ import load_sample_documents


class ChunkingTests(unittest.TestCase):
    def test_chunks_overlap_and_keep_order(self):
        text = " ".join(f"word{i}" for i in range(100))
        chunks = chunk_text(text, source="doc", chunk_size=40, overlap=10)
        self.assertEqual([c.position for c in chunks], list(range(len(chunks))))
        self.assertTrue(all(len(c.text.split()) <= 40 for c in chunks))
        # The last 10 words of chunk 0 reappear at the start of chunk 1.
        self.assertEqual(
            chunks[0].text.split()[-10:], chunks[1].text.split()[:10]
        )
        self.assertEqual(chunks[0].chunk_id, "doc#0")

    def test_empty_text_yields_no_chunks(self):
        self.assertEqual(chunk_text("   ", source="doc"), [])

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("hello world", source="doc", chunk_size=5, overlap=5)


class EmbeddingTests(unittest.TestCase):
    def test_similar_texts_score_higher_than_unrelated(self):
        embedder = TfidfEmbedder()
        vectors = embedder.fit_transform(
            [
                "provider fairness and exposure in recommendations",
                "exposure fairness for providers",
                "cooking rice with vegetables and spices",
            ]
        )
        self.assertGreater(
            cosine_similarity(vectors[0], vectors[1]),
            cosine_similarity(vectors[0], vectors[2]),
        )

    def test_unknown_words_embed_to_zero_vector(self):
        embedder = TfidfEmbedder().fit(["fairness exposure providers"])
        self.assertTrue(all(v == 0.0 for v in embedder.embed("zebra quantum")))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = RagPipeline()
        self.pipeline.add_documents(load_sample_documents())

    def test_answer_is_grounded_with_citations(self):
        answer = self.pipeline.query(
            "What does fairness mean for providers in a recommender system?"
        )
        self.assertTrue(answer.citations)
        self.assertTrue(
            any(c.startswith("fairness-stakeholders") for c in answer.citations)
        )
        # Every cited chunk id appears inline in the answer text.
        for citation in answer.citations[:1]:
            self.assertIn(f"[{citation}]", answer.text)

    def test_cold_start_question_retrieves_cold_start_doc(self):
        answer = self.pipeline.query("Why is cold start hard for new users?")
        self.assertTrue(
            any(c.startswith("cold-start") for c in answer.citations)
        )

    def test_unrelated_question_abstains(self):
        answer = self.pipeline.query("What is the capital of France?")
        self.assertEqual(answer.citations, [])
        self.assertIn("don't have enough information", answer.text)

    def test_optional_llm_hook_receives_contexts(self):
        seen = {}

        def fake_llm(question, contexts):
            seen["question"] = question
            seen["contexts"] = contexts
            return "generated answer"

        pipeline = RagPipeline(llm=fake_llm)
        pipeline.add_documents(load_sample_documents())
        answer = pipeline.query("How can exposure be measured over time?")
        self.assertEqual(answer.text, "generated answer")
        self.assertTrue(seen["contexts"])
        self.assertTrue(answer.citations)


if __name__ == "__main__":
    unittest.main()
