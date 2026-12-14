import numpy as np
from scipy.stats import kurtosis

def extract_features(signal, sampling_rate=20000):
    x = np.asarray(signal, dtype=float).ravel()
    if len(x) < 8:
        raise ValueError("A signal window must contain at least 8 samples.")
    spectrum = np.abs(np.fft.rfft(x))
    frequencies = np.fft.rfftfreq(len(x), d=1.0 / sampling_rate)
    dominant_frequency = float(frequencies[np.argmax(spectrum[1:]) + 1]) if len(spectrum) > 1 else 0.0
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(np.sqrt(np.mean(np.square(x)))),
        "max": float(np.max(x)),
        "min": float(np.min(x)),
        "peak_to_peak": float(np.ptp(x)),
        "kurtosis": float(kurtosis(x, fisher=False, bias=False)) if np.std(x) > 0 else 0.0,
        "dominant_frequency": dominant_frequency,
        "spectral_energy": float(np.sum(spectrum ** 2) / len(spectrum))
    }

def windows_to_features(signal, window_size=2048, sampling_rate=20000):
    x = np.asarray(signal, dtype=float).ravel()
    rows = []
    for start in range(0, len(x) - window_size + 1, window_size):
        row = extract_features(x[start:start + window_size], sampling_rate)
        row["window_index"] = len(rows)
        rows.append(row)
    return rows
