# Digital Twin for Predictive Maintenance

Combined repository for **Phase 1 (Review 2: temporal learning + real-time streaming + feedback control)** and **Phase 2 (Review 3: explainability + domain adaptation + edge benchmarking)**.

The two original repositories are now one Python project. Their implementations remain separated into packages so that similarly named modules and dependencies do not collide.

## What is included

### Phase 1 — `src/review2/`
- Vibration feature engineering, RMS-based proxy labelling and synthetic run generation.
- LSTM sequence model and comparison experiments (LSTM, GRU, 1D-CNN, Transformer and LSTM autoencoder).
- MQTT stream simulator, ingestion service with missing-message handling, and fixed/adaptive feedback controller.
- Streaming dashboard.

### Phase 2 — `src/review3/`
- Source-to-target domain adaptation using CORAL and MMD.
- Gradient Boosting / Random Forest experiments.
- SHAP global and local explanations.
- Inference and memory benchmarking.
- FastAPI prediction endpoint.
- Streamlit research dashboard (`app.py`).

**Research integrity:** the bundled demo data are synthetic. Synthetic scores are software-pipeline checks, not evidence of real industrial performance. Do not claim remaining useful life (RUL) prediction: the current objective is binary normal/degrading classification. Use consistently labelled NASA IMS / FEMTO-ST features and split by run or bearing for final evaluation.

---

## 1. Setup (Windows PowerShell)

Python 3.10 or 3.11 is recommended. Python 3.11 is a safe choice for the scientific / PyTorch stack.

```powershell
# Open PowerShell in the repository root
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in that terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Phase 2 — create data and run the domain-adaptation experiment

From the repository root, with the virtual environment active:

```powershell
python -m scripts.prepare_demo
python -m src.review3.train
```

This generates `data/processed/demo_features.csv`, trains the baseline and CORAL-adapted models, and writes:
- `models/baseline.joblib`
- `models/coral_model.joblib`
- `reports/experiment_results.json`

Run the full Phase 2 pipeline (training, SHAP explanations and benchmark):

```powershell
python -m scripts.run_all
```

SHAP can take some time. If you only need the dashboard, run the data + training steps above first.

## 3. Phase 2 — launch the dashboard

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

The dashboard displays demo telemetry, domain experiment metrics, SHAP images and benchmark results. It creates synthetic demo data automatically if the CSV is missing.

## 4. Phase 2 — launch the prediction API

Train the Phase 2 model first:

```powershell
python -m scripts.prepare_demo
python -m src.review3.train
uvicorn src.review3.api:app --reload
```

Then open `http://127.0.0.1:8000/docs`.

Example request body for `POST /predict`:

```json
{
  "machine_id": "bearing_01",
  "features": {
    "mean": 0.2,
    "std": 0.8,
    "rms": 1.1,
    "max": 2.0,
    "min": -1.0,
    "peak_to_peak": 3.0,
    "kurtosis": 3.2,
    "dominant_frequency": 1100.0,
    "spectral_energy": 4.0
  }
}
```

## 5. Phase 1 — train the LSTM sequence model

```powershell
python -m src.review2.run_lstm_experiment
```

This uses generated synthetic bearing runs and saves model weights, normalization statistics, held-out data and metrics under `artifacts/review2/`.

## 6. Phase 1 — run the live MQTT + feedback demo

The streaming demonstration requires a **local MQTT broker**. Install Eclipse Mosquitto and ensure it is running and listening on port `1883`.

In one PowerShell terminal, start Mosquitto (the command depends on your installation; if it is on PATH):

```powershell
mosquitto -v
```

Keep that terminal open. In a second terminal, activate the same virtual environment, navigate to the repository root, then run:

```powershell
python -m src.review2.run_streaming_demo
```

The demo reads the Phase 1 model artifacts created in step 5. It writes the SQLite database to `data/streaming/digital_twin.db` and the comparison summary to `artifacts/review2/streaming_demo_results.json`.

Launch its dashboard in another terminal:

```powershell
streamlit run src/review2/dashboard.py
```

If Mosquitto is not installed or running, the streaming demo will not connect. The model training and Phase 2 workflow do not require MQTT.

## 7. Optional — compare five deep-learning models (Phase 1)

This is a longer experiment. Start with one seed and fewer epochs to verify your environment:

```powershell
python -m src.review2.run_dl_comparison --seeds 1 --epochs 3
```

For a longer synthetic comparison:

```powershell
python -m src.review2.run_dl_comparison
```

For real IMS data, pass the directory structure expected by `src/review2/ims_loader.py`:

```powershell
python -m src.review2.run_dl_comparison --data-dir "D:\datasets\IMS" --holdout all
```

## 8. Optional — benchmark / explanation commands (Phase 2)

```powershell
python -m src.review3.explain
python -m src.review3.benchmark
```

## 9. Tests and troubleshooting

Run the included tests:

```powershell
python -m pytest -q
```

Common issues:
- **`ModuleNotFoundError`**: run commands from the repository root and use `python -m ...` exactly as shown. Do not run package files by double-clicking them.
- **PyTorch installation issue**: use Python 3.10/3.11 and install the appropriate PyTorch build for your OS from the official PyTorch installation selector.
- **PowerShell cannot activate venv**: use the `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` command above.
- **MQTT connection refused**: confirm Mosquitto is running on `localhost:1883`; MQTT is only needed for Phase 1 streaming.
- **No streaming DB/dashboard data**: run LSTM training, then the MQTT streaming demo, then start the Review 2 dashboard.
- **Real-data claims**: generated demo data and proxy labels are not verified physical fault labels. Document the source, label method, and run-level split.

## Repository structure

```text
Digital-Twin-Combined/
├── app.py                         # Phase 2 Streamlit dashboard
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   ├── processed/
│   └── streaming/
├── artifacts/review2/             # Phase 1 model + experiment artifacts
├── models/                        # Phase 2 trained models (generated)
├── reports/                       # Phase 2 reports / SHAP figures (generated)
├── results/review2/               # Existing Phase 1 comparison results
├── scripts/
│   ├── prepare_demo.py
│   └── run_all.py
├── src/
│   ├── review2/                    # Phase 1 implementation
│   └── review3/                    # Phase 2 implementation
└── tests/
```

## How the two phases fit together

1. **Phase 1** focuses on time-series degradation detection, live telemetry ingestion, missing-message handling and a feedback controller.
2. **Phase 2** focuses on whether a model transfers across operating domains, why it makes predictions, and whether inference is practical on a host machine.
3. Both phases use a common nine-feature bearing-vibration vocabulary, but they are separate experiments and currently have separate training pipelines. Combining the repositories does **not** automatically mean Phase 2 is consuming Phase 1's trained LSTM or streaming database. The README commands make each phase runnable and reproducible independently.
