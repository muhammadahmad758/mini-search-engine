import unittest
from engine.inverted_index import InvertedIndex
from engine.ranker import BM25Ranker


class TestBM25Ranker(unittest.TestCase):
    def test_bm25_relevance_ordering(self):
        index = InvertedIndex()
        index.add_document(
            1,
            "Redis Streams Architecture",
            "Redis streams provide consumer groups and decoupled message pipelines for event-driven systems."
        )
        index.add_document(
            2,
            "PostgreSQL Relational DB",
            "PostgreSQL uses B-Tree indexes for fast tabular queries."
        )

        ranker = BM25Ranker(index)
        results = ranker.search("redis consumer groups")

        self.assertGreater(len(results), 0)
        # Document 1 must be ranked at #1
        self.assertEqual(results[0].doc_id, 1)
        self.assertGreater(results[0].score, 0)
        # Verify query stems are recorded in the relevance breakdown
        query_stems = index.preprocessor.tokenize_query("redis")
        self.assertTrue(any(stem in results[0].score_breakdown for stem in query_stems))

    def test_bm25_title_weight_boost(self):
        index = InvertedIndex()
        # Document 1 has 'consensus' in title and body
        index.add_document(1, "Consensus Algorithms", "Understanding distributed consensus.")
        # Document 2 has 'consensus' only in body
        index.add_document(2, "General Computing", "Overview of distributed consensus mechanisms.")

        ranker = BM25Ranker(index, title_weight=3.0)
        results = ranker.search("consensus")

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].doc_id, 1)
        self.assertGreater(results[0].score, results[1].score)


    def test_quoted_phrase_with_no_match_returns_nothing(self):
        index = InvertedIndex()
        # Both words exist in the corpus, but never next to each other.
        index.add_document(
            1,
            "Cloud Talk",
            "Distributed computing is popular. Many systems run in the cloud today."
        )
        index.add_document(
            2,
            "Remote Work",
            "Systems are everywhere now. Distributed teams work remotely."
        )

        ranker = BM25Ranker(index)
        # A quoted phrase that matches no document must return no results,
        # not silently fall back to bag-of-words results for the two words.
        self.assertEqual(ranker.search('"distributed systems"'), [])
        # The unquoted query still returns both documents.
        self.assertEqual(len(ranker.search("distributed systems")), 2)

    def test_quoted_phrase_with_match_returns_only_matching_docs(self):
        index = InvertedIndex()
        index.add_document(
            1,
            "Distributed Systems Intro",
            "Distributed systems are hard. This guide explains distributed systems from scratch."
        )
        index.add_document(
            2,
            "Systems Talk",
            "Distributed computing is popular. Many systems run in the cloud today."
        )

        ranker = BM25Ranker(index)
        results = ranker.search('"distributed systems"')
        self.assertEqual([r.doc_id for r in results], [1])

if __name__ == "__main__":
    unittest.main()
