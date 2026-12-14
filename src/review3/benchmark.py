import json
import time
import joblib
import numpy as np
import pandas as pd
import psutil
from .config import MODELS, REPORTS, FEATURES, DATA_PROCESSED
from .data import load_feature_csv

def benchmark(csv_path=None, repetitions=100):
    bundle = joblib.load(MODELS / "coral_model.joblib")
    model, scaler, coral = bundle["model"], bundle["scaler"], bundle["coral"]
    path = csv_path or DATA_PROCESSED / "demo_features.csv"
    df = load_feature_csv(path)
    sample = df[df.domain == "target"].head(1)[FEATURES]
    x = scaler.transform(sample)
    for _ in range(5):
        model.predict(x)
    durations = []
    process = psutil.Process()
    memory_before = process.memory_info().rss / (1024 ** 2)
    cpu_before = psutil.cpu_percent(interval=.2)
    for _ in range(repetitions):
        start = time.perf_counter()
        model.predict(x)
        durations.append((time.perf_counter() - start) * 1000)
    memory_after = process.memory_info().rss / (1024 ** 2)
    cpu_after = psutil.cpu_percent(interval=.2)
    result = {
        "repetitions": repetitions,
        "mean_latency_ms": float(np.mean(durations)),
        "p95_latency_ms": float(np.percentile(durations, 95)),
        "memory_rss_before_mb": float(memory_before),
        "memory_rss_after_mb": float(memory_after),
        "cpu_percent_before": float(cpu_before),
        "cpu_percent_after": float(cpu_after),
        "model_file_size_mb": float((MODELS / "coral_model.joblib").stat().st_size / (1024 ** 2)),
        "note": "These are host-machine measurements, not physical edge-device measurements."
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "benchmark_results.json").write_text(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
