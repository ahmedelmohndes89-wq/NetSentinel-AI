
from pathlib import Path
from io import BytesIO

import joblib
import pandas as pd

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "network_model.joblib"

app = FastAPI(
    title="NetSentinel AI",
    description="Network Anomaly Detection Dashboard",
    version="2.0.0"
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

MODEL_FEATURES = [
    "port",
    "packet_count",
    "flow_duration"
]

model = None

try:
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        print("AI model loaded successfully.")
    else:
        print("AI model file not found. Rule-based analysis only.")
except Exception as exc:
    print(f"Could not load AI model: {exc}")

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "ai_model_loaded": model is not None
    }

@app.post("/analyze")
async def analyze_file(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file"
        )

    try:
        content = await file.read()
        df = pd.read_csv(BytesIO(content))

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file is empty"
            )

        required_columns = {
            "source_ip",
            "destination_ip",
            "protocol",
            "port",
            "packet_count",
            "flow_duration"
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "CSV is missing required columns",
                    "missing_columns": sorted(missing)
                }
            )

        df["port"] = pd.to_numeric(
            df["port"], errors="coerce"
        )
        df["packet_count"] = pd.to_numeric(
            df["packet_count"], errors="coerce"
        )
        df["flow_duration"] = pd.to_numeric(
            df["flow_duration"], errors="coerce"
        )

        # -1 means an unusual pattern; 1 means not flagged.
        # This is anomaly detection, not confirmed attack detection.
        ai_predictions = [1] * len(df)

        if model is not None:
            features = df[MODEL_FEATURES].copy()
            ai_predictions = model.predict(features).tolist()

        alerts = []

        for index, row in df.iterrows():
            reasons = []

            if (
                pd.notna(row["packet_count"])
                and row["packet_count"] > 500
            ):
                reasons.append(
                    "Packet count is above the experimental threshold"
                )

            if (
                pd.notna(row["flow_duration"])
                and row["flow_duration"] <= 2
                and pd.notna(row["packet_count"])
                and row["packet_count"] > 100
            ):
                reasons.append(
                    "High packet count with short flow duration"
                )

            ai_anomaly = ai_predictions[index] == -1

            if ai_anomaly:
                reasons.append(
                    "AI model identified an unusual network pattern"
                )

            if reasons:
                alerts.append({
                    "row": int(index + 1),
                    "source_ip": str(row["source_ip"]),
                    "destination_ip": str(row["destination_ip"]),
                    "reasons": reasons,
                    "status": "Needs investigation",
                    "ai_flagged": bool(ai_anomaly)
                })

        ai_alerts_count = sum(
            1 for prediction in ai_predictions
            if prediction == -1
        )

        return JSONResponse(content={
            "filename": file.filename,
            "rows_analyzed": int(len(df)),
            "alerts_count": len(alerts),
            "alerts": alerts,
            "ai_model_loaded": model is not None,
            "ai_flagged_count": int(ai_alerts_count),
            "note": (
                "Experimental anomaly detection using a model "
                "trained on synthetic sample data. Alerts are "
                "not confirmed attacks and require investigation."
            )
        })

    except HTTPException:
        raise

    except Exception as exc:
        print(f"CSV analysis error: {exc}")
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not analyze the CSV file. "
                "Check its format and numeric values."
            )
        )