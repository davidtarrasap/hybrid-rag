import numpy as np

from hybrid_rag.models import FakeEmbedder, FakeReranker


def test_fake_embedder_is_deterministic_and_normalised() -> None:
    e = FakeEmbedder(dim=64)
    a = e.embed_documents(["net revenue grew", "net revenue grew"])
    assert a.shape == (2, 64)
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_fake_embedder_puts_shared_words_closer() -> None:
    e = FakeEmbedder(dim=256)
    q = e.embed_query("total revenue 2018")
    near, far = e.embed_documents(["revenue in 2018 was high", "pension obligations decreased"])
    assert float(q @ near) > float(q @ far)


def test_fake_reranker_prefers_overlap() -> None:
    scores = FakeReranker().score(
        "capital expenditure 2022", ["pension plan", "capital expenditure"]
    )
    assert scores[1] > scores[0]
