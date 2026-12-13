import numpy as np

from fakes import FakeModels, document
from gapscout.retrieval import HybridIndex, Models, chunk_document, rrf


def test_chunks_overlap_and_cover_the_document():
    doc = document("Alpha", "web", " ".join(f"w{i}" for i in range(250)))
    chunks = chunk_document(doc, size=100, overlap=20)
    assert [c.text.split()[0] for c in chunks] == ["w0", "w80", "w160"]
    assert chunks[-1].text.split()[-1] == "w249"
    assert len({c.id for c in chunks}) == 3


def test_rrf_favours_items_ranked_by_both_lists():
    assert rrf([[1, 2, 3], [3, 2, 4]])[:2] == [3, 2]


def test_every_mode_finds_the_relevant_passage():
    docs = [document("Alpha", "hn", text, n) for n, text in enumerate(
        ["the weather was nice today", "pricing is far too expensive for small teams",
         "installation took one minute"])]
    index = HybridIndex([c for d in docs for c in chunk_document(d)], FakeModels())
    for mode in ("bm25", "dense", "hybrid", "rerank"):
        assert "expensive" in index.search("expensive pricing", k=1, mode=mode)[0].text


def test_bm25_returns_nothing_without_a_shared_word():
    index = HybridIndex(chunk_document(document("Alpha", "hn", "one two three")), FakeModels())
    assert index.search("zebra", mode="bm25") == []
    assert HybridIndex([], FakeModels()).search("zebra") == []


def test_passages_are_embedded_in_small_batches():
    seen = {}

    class Embedder:
        def embed(self, texts, **kwargs):
            seen.update(kwargs)
            return [np.ones(4) for _ in texts]

    models = Models("unused")
    models._embedder = Embedder()
    assert models.embed(["a", "b"]).shape == (2, 4)
    assert seen["batch_size"] <= 32
