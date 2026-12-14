from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FEATURES = [
    "mean", "std", "rms", "max", "min", "peak_to_peak",
    "kurtosis", "dominant_frequency", "spectral_energy"
]
TARGET = "label"
