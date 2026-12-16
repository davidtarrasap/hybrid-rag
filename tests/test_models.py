import numpy as np
import pytest

from hybrid_rag.models import FakeEmbedder, FakeReranker, batch_device, devices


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


def test_devices_default_to_the_reranker_on_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HRAG_DEVICE", raising=False)
    monkeypatch.delenv("HRAG_RERANK_DEVICE", raising=False)
    assert devices(has_gpu=True) == ("cpu", "cuda")
    assert devices(has_gpu=False) == ("cpu", "cpu")


def test_devices_can_be_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRAG_DEVICE", "cuda")
    monkeypatch.setenv("HRAG_RERANK_DEVICE", "cpu")
    assert devices(has_gpu=True) == ("cuda", "cpu")


def test_batch_device_uses_the_gpu_only_if_there_is_one() -> None:
    assert batch_device("auto", has_gpu=True) == "cuda"
    assert batch_device("auto", has_gpu=False) == "cpu"
    assert batch_device("cpu", has_gpu=True) == "cpu"
