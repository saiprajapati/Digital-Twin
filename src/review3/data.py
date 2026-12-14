import numpy as np
import pandas as pd
from pathlib import Path
from .config import FEATURES, DATA_PROCESSED

def load_feature_csv(path):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + ["label"] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    df = df.dropna(subset=FEATURES + ["label"]).copy()
    df["label"] = df["label"].astype(int)
    return df

def make_demo_data(rows=2400, seed=42):
    rng = np.random.default_rng(seed)
    frames = []
    specs = [("source", 0.0), ("target", 0.85)]
    for domain, shift in specs:
        n = rows // 2
        y = np.tile([0, 1], n // 2)
        if len(y) < n:
            y = np.append(y, 0)
        rng.shuffle(y)
        health = y.astype(float)
        base = rng.normal(0, 1, (n, 9))
        base[:, 0] = 0.15 + 0.55 * health + shift + rng.normal(0, .12, n)
        base[:, 1] = 0.35 + .45 * health + shift * .25 + rng.normal(0, .1, n)
        base[:, 2] = .5 + .85 * health + shift + rng.normal(0, .18, n)
        base[:, 3] = 1.0 + 1.1 * health + shift + rng.normal(0, .2, n)
        base[:, 4] = -1.0 - .5 * health + rng.normal(0, .15, n)
        base[:, 5] = 2.0 + 1.4 * health + shift + rng.normal(0, .25, n)
        base[:, 6] = 2.8 + 1.8 * health + rng.normal(0, .35, n)
        base[:, 7] = 1000 + 250 * health + shift * 100 + rng.normal(0, 60, n)
        base[:, 8] = 3.0 + 2.2 * health + shift + rng.normal(0, .3, n)
        frame = pd.DataFrame(base, columns=[
            "mean", "std", "rms", "max", "min", "peak_to_peak",
            "kurtosis", "dominant_frequency", "spectral_energy"
        ])
        frame["label"] = y
        frame["domain"] = domain
        frame["machine_id"] = [f"{domain}_bearing_{i % 4 + 1}" for i in range(n)]
        frame["timestamp"] = pd.date_range("2025-01-01", periods=n, freq="min").astype(str)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)

def prepare_demo_data(output=None):
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = Path(output) if output else DATA_PROCESSED / "demo_features.csv"
    make_demo_data().to_csv(path, index=False)
    return path
