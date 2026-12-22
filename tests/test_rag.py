import unittest

from src.data import load_corpus, load_questions
from src.rag import (HashingVectorStore, OptionalLLMInterface, RagChatbot,
                     TfidfVectorStore, chunk_document)


class TestChunking(unittest.TestCase):
    def test_chunks_have_ids_and_overlap(self):
        text = "One sentence here. Two sentence here. Three sentence here. Four."
        chunks = chunk_document("doc", text, max_sentences=2, overlap=1)
        self.assertEqual(chunks[0].chunk_id, "doc#0")
        self.assertIn("Two", chunks[0].text)
        self.assertIn("Two", chunks[1].text)  # overlap window


class TestStores(unittest.TestCase):
    def setUp(self):
        self.bot = RagChatbot(load_corpus())

    def test_tfidf_retrieves_relevant_doc(self):
        hits = self.bot.store.search("annual leave days", k=3)
        self.assertEqual(hits[0][0].doc_id, "leave")

    def test_hashing_store_searches(self):
        store = HashingVectorStore(self.bot.chunks)
        hits = store.search("password security authentication", k=3)
        self.assertTrue(hits)


class TestChatbot(unittest.TestCase):
    def setUp(self):
        self.bot = RagChatbot(load_corpus())

    def test_answer_is_grounded_and_cited(self):
        result = self.bot.answer("How many days of annual leave are there?")
        self.assertTrue(result["grounded"])
        self.assertTrue(result["citations"])
        self.assertIn(result["citations"][0], result["answer"])

    def test_out_of_scope_refusal(self):
        result = self.bot.answer("What is the capital of France?")
        self.assertEqual(result["citations"], [])

    def test_llm_interface_labelled_unused(self):
        with self.assertRaises(NotImplementedError):
            OptionalLLMInterface().generate("q", [])

    def test_evaluation_questions_covered(self):
        self.assertGreaterEqual(len(load_questions()), 20)




class TestSecurityHardening(unittest.TestCase):
    def test_dim_validation(self):
        for bad in [0, -1, 8193, 1.5, True, "256"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                HashingVectorStore([], dim=bad)
        self.assertEqual(HashingVectorStore([], dim=8).dim, 8)

    def test_k_and_query_validation(self):
        bot = RagChatbot(load_corpus())
        for bad_k in [0, -1, 101, 1.5, True]:
            with self.assertRaises(ValueError, msg=repr(bad_k)):
                bot.answer("annual leave", k=bad_k)
            with self.assertRaises(ValueError, msg=repr(bad_k)):
                bot.store.search("annual leave", k=bad_k)
        with self.assertRaises(ValueError):
            bot.answer("x" * 10_001)

    def test_empty_corpus_is_clean(self):
        bot = RagChatbot([])
        result = bot.answer("anything at all?")
        self.assertEqual(result["citations"], [])
        self.assertEqual(TfidfVectorStore([]).search("q"), [])
        self.assertEqual(HashingVectorStore([]).search("q"), [])

    def test_size_caps(self):
        with self.assertRaises(ValueError):
            chunk_document("d", "Sentence. " * 30_000)
        with self.assertRaises(ValueError):
            chunk_document("d", "One. Two.", max_sentences=0)
        with self.assertRaises(ValueError):
            chunk_document("d", "One. Two.", max_sentences=2, overlap=2)


if __name__ == "__main__":
    unittest.main()
