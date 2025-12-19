FROM python:3.11-slim

WORKDIR /app

# Installing system dependencies for netCDF4 and OpenCV
RUN apt-get update && apt-get install -y \
    libnetcdf-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Upgrading pip to ensure 2025 compatibility
RUN pip install --upgrade pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fastapi_deploy.py monitoring.py hgb_model.pkl X_train.csv y_train.csv ./

EXPOSE 8000

CMD ["uvicorn", "fastapi_deploy:app", "--host", "0.0.0.0", "--port", "8000"]
