import numpy as np

from src.vectorize import generate_synthetic_commands, one_hot_encode


def test_generate_shapes_and_onehot():
    combined, labels, vocab = generate_synthetic_commands(
        normal_count=100, anomaly_count=10, n_normal_cmds=5, n_anom_cmds=10, seed=42
    )
    assert combined.shape[0] == 110
    assert labels.shape == (110,)

    # sanity-check vocab
    assert isinstance(vocab, dict)
    assert len(vocab) == 5 + 10

    X = one_hot_encode(combined, vocab)
    assert X.shape == (110, len(vocab))

    # Use isclose for robust float comparisons (allow 0 for unknown tokens)
    row_sums = X.sum(axis=1)
    ok = np.logical_or(np.isclose(row_sums, 1.0), np.isclose(row_sums, 0.0))
    assert np.all(ok)