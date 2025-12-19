# dask_hgb_deploy.py

import time
import joblib
import pandas as pd
import dask.dataframe as dd
from dask.distributed import Client, LocalCluster
from dask_ml.preprocessing import StandardScaler
import multiprocessing

def predict_partition(df):
    import joblib
    model = joblib.load("hgb_model.pkl")  # each worker loads the model
    return model.predict(df)

if __name__ == "__main__":
    # Required on Windows to safely start child processes
    multiprocessing.freeze_support()

    # -----------------------------
    #  Starting Dask Cluster
    # -----------------------------
    cluster = LocalCluster()
    client = Client(cluster)
    print("Dask cluster started:", client)

    # -----------------------------
    # Loading saved HGB model
    # -----------------------------
    model = joblib.load("hgb_model.pkl")
    print("Model loaded successfully.")

    # -----------------------------
    # Loading test data (X_test)
    # -----------------------------
    X_test = pd.read_csv("X_test.csv")
    features = X_test.columns.tolist()

    # Converting to Dask DataFrame for distributed processing
    ddf = dd.from_pandas(X_test, npartitions=4)  
    
    # -----------------------------
    # Distributed feature scaling
    # -----------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(ddf)

    # -----------------------------
    # Distributed prediction
    # -----------------------------
    start = time.time()
    predictions = X_scaled.map_partitions(predict_partition)
    predictions_result = predictions.compute()
    print("Dask execution time:", round(time.time() - start, 2), "seconds")

    # -----------------------------
    # Local prediction for comparison
    # -----------------------------
    start = time.time()
    local_pred = model.predict(X_test)
    print("Local execution time:", round(time.time() - start, 2), "seconds")

    # -----------------------------
    # Optional: save predictions
    # -----------------------------
    X_test["predictions"] = predictions_result
    X_test.to_csv("predictions_output.csv", index=False)
    print("Predictions saved to CSV.")
