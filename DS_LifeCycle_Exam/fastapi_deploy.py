from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import joblib
import monitoring

# -----------------------------
# Loading trained model
# -----------------------------
model = joblib.load("hgb_model.pkl")
print("Model loaded successfully.")

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="HGB Rainfall Prediction API")

# -----------------------------
# Input schema
# -----------------------------
class FeatureInput(BaseModel):
    avg_daily_rainfall_mm: float
    lag_1: float
    lag_3: float
    lag_7: float
    roll_7: float
    roll_14: float
    month: int
    day_of_year: int
    true_label: Optional[int] = None

# -----------------------------
# Requesting body wrapper with default
# -----------------------------
class RequestBody(BaseModel):
    features: List[FeatureInput] = [
        FeatureInput(
            avg_daily_rainfall_mm=0.75,
            lag_1=0.31,
            lag_3=0.20,
            lag_7=0.11,
            roll_7=0.41,
            roll_14=0.32,
            month=5,
            day_of_year=120,
            true_label=1
        )
    ]

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(request: RequestBody):
    df = pd.DataFrame([f.dict() for f in request.features])

    # Validating month/day_of_year
    if (df['month'] <= 0).any() or (df['day_of_year'] <= 0).any():
        raise HTTPException(
            status_code=400,
            detail="Invalid entry: 'month' and 'day_of_year' must be > 0."
        )

    # Labels for monitoring
    labels = None
    if 'true_label' in df.columns:
        labels = df.pop('true_label')

    # Monitoring
    monitoring.monitor_batch(df, new_labels=labels)

    # Predictions
    preds = model.predict(df)

    # Converting to descriptive messages
    results = []
    for i, pred in enumerate(preds):
        rain = df.iloc[i]['avg_daily_rainfall_mm']
        day_of_year = df.iloc[i]['day_of_year']
        month = df.iloc[i]['month']

        if rain < 0.01:
            results.append(f"Day {day_of_year} (month {month}): No rain expected.")
        elif pred == 0:
            results.append(f"Day {day_of_year} (month {month}): Normal rainfall expected.")
        else:
            results.append(f"Day {day_of_year} (month {month}): Extreme rainfall event predicted! Take precautions.")

    return {"predictions": results}

# -----------------------------
# Health check
# -----------------------------
@app.get("/health")
def health_check():
    return {"status": "running"}

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
