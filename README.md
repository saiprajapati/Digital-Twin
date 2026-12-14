# Digital Twin for Predictive Maintenance
 
A digital twin that monitors bearing vibration data, detects degradation and feeds decisions back to a simulated machine. It also studies how well the model transfers across operating conditions, why it makes each prediction and how fast it runs.
 
## Features
 
**Monitoring and control** (`src/review2/`)
- Vibration feature engineering, RMS-based proxy labelling and synthetic run generation
- LSTM degradation detector, compared against GRU, 1D-CNN, Transformer and LSTM autoencoder models
- MQTT telemetry streaming with missing-message handling
- Fixed and adaptive feedback controllers
- Live streaming dashboard
 
**Transfer and explainability** (`src/review3/`)
- Source-to-target domain adaptation using CORAL and MMD
- Gradient Boosting and Random Forest models
- Global and local SHAP explanations
- Inference time and memory benchmarks
- FastAPI prediction service and Streamlit research dashboard
 
The two parts share the same nine vibration features but have separate training pipelines. The domain adaptation models do not use the LSTM or the streaming database.
 
## Getting Started
 
### Prerequisites
 
- Python 3.10 or 3.11
- [Eclipse Mosquitto](https://mosquitto.org/) (only for the streaming demo)
 
### Installation
 
Run these from the repository root.
 
Windows (PowerShell):
 
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
 
macOS / Linux:
 
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
 
## Usage
 
### Domain adaptation and explainability
 
Generate the demo data and train the models:
 
```bash
python -m scripts.prepare_demo
python -m src.review3.train
```
 
| Output | Description |
|---|---|
| `data/processed/demo_features.csv` | Demo feature set |
| `models/baseline.joblib` | Baseline model |
| `models/coral_model.joblib` | CORAL-adapted model |
| `reports/experiment_results.json` | Experiment metrics |
 
To run training, SHAP explanations and benchmarking in one step (SHAP can take a while):
 
```bash
python -m scripts.run_all
```
 
Explanations and benchmarks can also be run separately:
 
```bash
python -m src.review3.explain
python -m src.review3.benchmark
```
 
### Research dashboard
 
```bash
streamlit run app.py
```
 
Opens at `http://localhost:8501` by default and shows telemetry, domain adaptation metrics, SHAP plots and benchmark results. Demo data is created automatically if the CSV is missing.
 
### Prediction API
 
After training the models:
 
```bash
uvicorn src.review3.api:app --reload
```
 
Interactive docs are at `http://127.0.0.1:8000/docs`.
 
Example body for `POST /predict`:
 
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
 
### LSTM training
 
```bash
python -m src.review2.run_lstm_experiment
```
 
Trains on synthetic bearing runs and saves the weights, normalization statistics, held-out data and metrics to `artifacts/review2/`.
 
### Streaming and feedback demo
 
Train the LSTM first, then use three terminals with the virtual environment active.
 
```bash
# Terminal 1: MQTT broker on port 1883
mosquitto -v
 
# Terminal 2: simulator, ingestion and feedback controller
python -m src.review2.run_streaming_demo
 
# Terminal 3: live dashboard
streamlit run src/review2/dashboard.py
```
 
Telemetry is stored in `data/streaming/digital_twin.db` and the controller comparison in `artifacts/review2/streaming_demo_results.json`.
 
### Model comparison
 
A quick run to check the setup:
 
```bash
python -m src.review2.run_dl_comparison --seeds 1 --epochs 3
```
 
The full comparison on synthetic data:
 
```bash
python -m src.review2.run_dl_comparison
```
 
On NASA IMS data (see `src/review2/ims_loader.py` for the expected directory layout):
 
```powershell
python -m src.review2.run_dl_comparison --data-dir "D:\datasets\IMS" --holdout all
```
 
## Testing
 
```bash
python -m pytest -q
```
 
## Project Structure
 
```text
Digital-Twin-Combined/
├── app.py               # Research dashboard
├── requirements.txt
├── data/
│   ├── raw/
│   ├── processed/
│   └── streaming/
├── artifacts/review2/   # LSTM model and experiment artifacts
├── models/              # Domain adaptation models (generated)
├── reports/             # Reports and SHAP figures (generated)
├── results/review2/     # Model comparison results
├── scripts/             # Demo data and pipeline runners
├── src/
│   ├── review2/         # Monitoring, streaming and control
│   └── review3/         # Adaptation, explainability and API
└── tests/
```
 
## Limitations
 
- The bundled demo data is synthetic. Scores on it verify the pipeline and do not indicate industrial performance.
- Labels are RMS-based proxies, not verified physical fault labels.
- The task is binary classification (normal or degrading). Remaining useful life is not predicted.
- Final evaluation should use consistently labelled NASA IMS or FEMTO-ST data, split by run or bearing.
 
## Troubleshooting
 
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run from the repository root using `python -m ...` |
| PowerShell blocks activation | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| PyTorch fails to install | Use Python 3.10 or 3.11 and the build listed for your OS on pytorch.org |
| MQTT connection refused | Check that Mosquitto is running on `localhost:1883` |
| Streaming dashboard is empty | Train the LSTM, run the streaming demo, then open the dashboard |
 
