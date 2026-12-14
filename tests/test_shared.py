"""Unit tests for the shared/ sequence-representation module and the packed LSTM."""
import torch

from models.lstm import LSTMClassifier
from shared.privacy import input_hash
from shared.tokenizer import CLS_ID, MAX_LEN, PAD_ID, UNK_ID, Vocab, encode_text, normalize, pad_batch, tokenize


def test_tokenize_lowercases_strips_punctuation_and_html_breaks():
    assert tokenize("Great movie!<br /><br />I LOVED it... didn't you?") == \
        ["great", "movie", "i", "loved", "it", "didn't", "you"]
    assert tokenize("'quoted' words") == ["quoted", "words"]
    assert normalize("  Hello,   WORLD ") == "hello world"


def test_vocab_is_frequency_ranked_with_specials_first(tmp_path):
    v = Vocab.build(["b a a", "a c b", "d"], min_freq=2)
    assert v.itos[:3] == ["<pad>", "<unk>", "<cls>"]
    assert v.itos[3:] == ["a", "b"]           # c and d appear once -> dropped
    assert v.encode(["a", "zzz"]) == [3, UNK_ID]
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos


def test_encode_truncates_to_max_len():
    v = Vocab.build(["word"], min_freq=1)
    toks, ids = encode_text("word " * (MAX_LEN + 50), v)
    assert len(toks) == len(ids) == MAX_LEN


def test_pad_batch_masks_and_lengths():
    ids, mask, lengths = pad_batch([[5, 6, 7], [8]])
    assert ids == [[5, 6, 7], [8, PAD_ID, PAD_ID]]
    assert mask == [[True, True, True], [True, False, False]]
    assert lengths == [3, 1]
    ids, mask, lengths = pad_batch([[5], []], add_cls=True)
    assert ids == [[CLS_ID, 5], [CLS_ID, UNK_ID]] and lengths == [2, 2]   # empty -> <unk>, never length 0


def test_packed_lstm_ignores_padding():
    torch.manual_seed(0)
    m = LSTMClassifier(vocab_size=30, d_model=8, hidden=6, dropout=0.0).eval()
    with torch.no_grad():
        a, _ = m(torch.tensor([[4, 5, 6]]), None, torch.tensor([3]))
        b, _ = m(torch.tensor([[4, 5, 6, 0, 0, 0, 0]]), None, torch.tensor([3]))
    torch.testing.assert_close(a, b)


def test_input_hash_is_keyed_and_normalized():
    assert input_hash("Great film!", "k1") == input_hash("great   FILM", "k1")
    assert input_hash("Great film!", "k1") != input_hash("Great film!", "k2")
    assert len(input_hash("x", "k")) == 64
