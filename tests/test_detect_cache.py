import src.detect as detect


def test_assets_cached_identity():
    # call twice with same paths
    m1, v1, t1 = detect._load_assets_cached("models/autoencoder.keras", "models/vocab.json", "models/threshold.npy")
    m2, v2, t2 = detect._load_assets_cached("models/autoencoder.keras", "models/vocab.json", "models/threshold.npy")
    # same objects (cached)
    assert m1 is m2
    assert v1 is v2
    assert t1 == t2
