from src.vectorize import one_hot_encode


def test_one_hot_encode_basic():
    vocab = {"a": 0, "b": 1, "c": 2}
    lines = ["a", "c", "unknown", "b"]
    X = one_hot_encode(lines, vocab)
    assert X.shape == (4, 3)
    assert X[0, 0] == 1.0
    assert X[1, 2] == 1.0
    assert X[2].sum() == 0.0
    assert X[3, 1] == 1.0
