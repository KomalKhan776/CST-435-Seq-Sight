"""The hand-written attention block and the attention matrix the API returns."""
import math

import pytest
import torch

from models.attention import AttentionClassifier, scaled_dot_product_attention


@pytest.mark.parametrize("text", ["great", "a truly wonderful and moving film", "not good " * 40])
def test_api_attention_matrix_shape(client, text):
    r = client.post("/predict", json={"text": text}).json()
    n = r["n_tokens"]
    attn = r["attention"]
    assert len(attn["labels"]) == n + 1 and attn["labels"][0] == "<cls>"
    assert len(attn["matrix"]) == n + 1 and all(len(row) == n + 1 for row in attn["matrix"])
    assert attn["cls"] == attn["matrix"][0]
    for row in attn["matrix"]:
        assert sum(row) == pytest.approx(1.0, abs=1e-3)
        assert min(row) >= 0


def test_batch_returns_one_matrix_per_input_with_its_own_length(client):
    preds = client.post("/predict_batch", json={"texts": ["good", "a long and rather dull film"]}).json()["predictions"]
    assert [len(p["attention"]["matrix"]) for p in preds] == [2, 7]


def test_lstm_has_no_attention(client):
    r = client.post("/predict", json={"text": "great film", "model": "lstm"}).json()
    assert r["attention"] is None and r["model_type"] == "lstm"


def test_matches_reference_formula():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 5, 8), torch.randn(2, 5, 3)
    out, w = scaled_dot_product_attention(q, k, v)
    ref_w = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(8), dim=-1)
    assert w.shape == (2, 5, 5) and out.shape == (2, 5, 3)
    torch.testing.assert_close(w, ref_w)
    torch.testing.assert_close(out, ref_w @ v)
    # independent oracle: PyTorch's fused kernel (used only in tests, never in the model)
    torch.testing.assert_close(out, torch.nn.functional.scaled_dot_product_attention(q, k, v), atol=1e-5, rtol=1e-5)


def test_mask_zeroes_padding_keys_and_rows_sum_to_one():
    q = k = v = torch.randn(1, 4, 6)
    mask = torch.tensor([[True, True, True, False]])
    _, w = scaled_dot_product_attention(q, k, v, mask)
    assert torch.all(w[..., 3] == 0)
    torch.testing.assert_close(w.sum(-1), torch.ones(1, 4))


def test_scaling_keeps_score_variance_near_one():
    torch.manual_seed(1)
    d_k = 256
    q, k = torch.randn(4000, d_k), torch.randn(4000, d_k)
    raw = (q * k).sum(-1)
    assert raw.var().item() == pytest.approx(d_k, rel=0.1)
    assert (raw / math.sqrt(d_k)).var().item() == pytest.approx(1.0, rel=0.1)


def test_padding_does_not_change_the_prediction():
    torch.manual_seed(0)
    model = AttentionClassifier(vocab_size=50, d_model=16, d_ff=32, dropout=0.0).eval()
    ids = torch.tensor([[2, 7, 9, 11]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    padded = torch.tensor([[2, 7, 9, 11, 0, 0, 0]])
    pmask = torch.tensor([[True] * 4 + [False] * 3])
    with torch.no_grad():
        a, wa = model(ids, mask)
        b, wb = model(padded, pmask)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(wa[0], wb[0, :4, :4])


def test_no_library_attention_module_in_model():
    model = AttentionClassifier(vocab_size=10)
    assert not any(isinstance(m, torch.nn.MultiheadAttention) for m in model.modules())
