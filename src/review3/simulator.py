import json
import time
import joblib
import pandas as pd
from .config import MODELS, FEATURES, DATA_PROCESSED

def stream_demo(interval=1.0, count=30, mqtt_host=None, topic="capstone/bearing/telemetry"):
    import paho.mqtt.client as mqtt
    bundle = joblib.load(MODELS / "coral_model.joblib")
    df = pd.read_csv(DATA_PROCESSED / "demo_features.csv")
    target = df[df.domain == "target"].head(count)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if mqtt_host:
        client.connect(mqtt_host, 1883, 60)
        client.loop_start()
    for i, (_, row) in enumerate(target.iterrows()):
        x = bundle["scaler"].transform(row[FEATURES].to_frame().T)
        risk = float(bundle["model"].predict_proba(x)[0, 1])
        message = {
            "machine_id": row.get("machine_id", "demo_bearing"),
            "timestamp": str(row.get("timestamp", "")),
            "features": {k: float(row[k]) for k in FEATURES},
            "degradation_score": risk,
            "status": "DEGRADING" if risk >= .5 else "NORMAL"
        }
        payload = json.dumps(message)
        if mqtt_host:
            client.publish(topic, payload)
        print(payload)
        time.sleep(interval)
    if mqtt_host:
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mqtt-host", default=None)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    stream_demo(args.interval, args.count, args.mqtt_host)
