# monitoring.py (Evidently 0.7+)

import pandas as pd
import joblib
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset

# -----------------------------
# Loading model & reference data
# -----------------------------
model = joblib.load("hgb_model.pkl")
reference_data = pd.read_csv("X_train.csv")
reference_labels = pd.read_csv("y_train.csv")  # actual labels

# Combining features + target for reference
reference_df = reference_data.copy()
reference_df["target"] = reference_labels
# Adding dummy prediction column for reference (same as target or zeros)
reference_df["prediction"] = reference_labels  

def monitor_batch(new_data: pd.DataFrame, new_labels: pd.Series = None):
    """
    Monitor data drift and model drift for a new batch.
    Saves metrics as CSV and HTML report.
    """
    # -----------------------------
    # Data drift monitoring
    # -----------------------------
    data_drift_report = Report(metrics=[DataDriftPreset()])
    data_drift_report.run(reference_data=reference_data, current_data=new_data)
    
    # Save HTML and CSV metrics
    data_drift_report.save_html("data_drift_report.html")
    data_metrics = pd.json_normalize(data_drift_report.as_dict())
    data_metrics.to_csv("data_drift_metrics.csv", index=False)
    print("Data drift saved (HTML + CSV)")

    # -----------------------------
    # Model drift monitoring (classification)
    # -----------------------------
    if new_labels is not None:
        current_df = new_data.copy()
        current_df["target"] = new_labels
        current_df["prediction"] = model.predict(new_data)  # add predictions

        # Creating column mapping specifying target and prediction
        column_mapping = ColumnMapping(target="target", prediction="prediction")

        model_drift_report = Report(metrics=[ClassificationPreset()])
        model_drift_report.run(reference_data=reference_df, current_data=current_df, column_mapping=column_mapping)
        model_drift_report.save_html("model_drift_report.html")
        model_metrics = pd.json_normalize(model_drift_report.as_dict())
        model_metrics.to_csv("model_drift_metrics.csv", index=False)
        print("Model drift saved (HTML + CSV)")
