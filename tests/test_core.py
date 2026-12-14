import numpy as np
from src.review3.adaptation import CORAL, rbf_mmd
from src.review3.features import extract_features, windows_to_features
from src.review3.config import FEATURES
from src.review3.data import make_demo_data
from src.review3.train import run_experiments


def test_feature_extraction_returns_all_nine_features():
    sig = np.sin(np.linspace(0, 200, 4096))
    f = extract_features(sig)
    assert all(k in f for k in FEATURES)
    assert abs(f["rms"] - np.sqrt(np.mean(sig ** 2))) < 1e-9


def test_windowing_count():
    assert len(windows_to_features(np.random.randn(2048 * 3 + 10))) == 3


def test_coral_matches_target_covariance():
    rng = np.random.default_rng(0)
    xs = rng.normal(0, 1, (500, 4))
    xt = rng.normal(2, 3, (500, 4))
    out = CORAL().fit(xs, xt).transform_source(xs)
    assert np.allclose(np.cov(out, rowvar=False), np.cov(xt, rowvar=False), atol=0.8)
    assert np.allclose(out.mean(axis=0), xt.mean(axis=0), atol=1e-6)


def test_mmd_zero_for_identical_and_positive_for_shifted():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (200, 3))
    assert rbf_mmd(a, a) < 1e-9
    assert rbf_mmd(a, a + 3) > 0.1


def test_demo_data_has_both_domains_and_binary_labels():
    df = make_demo_data(rows=400)
    assert set(df.domain) == {"source", "target"}
    assert set(df.label) == {0, 1}


def test_pipeline_runs_and_mmd_drops(tmp_path, monkeypatch):
    from src.review3 import train
    monkeypatch.setattr(train, "MODELS", tmp_path)
    monkeypatch.setattr(train, "REPORTS", tmp_path)
    p = tmp_path / "d.csv"
    make_demo_data(rows=800).to_csv(p, index=False)
    r = run_experiments(p)
    assert r["mmd_after_coral"] < r["mmd_before"]
    assert 0 <= r["target_with_coral"]["f1"] <= 1
