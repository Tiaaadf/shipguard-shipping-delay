FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1+cpu \
    && pip install --no-cache-dir flask gunicorn "numpy<2.2" pandas scikit-learn joblib catboost shap matplotlib seaborn

COPY src/ ./src/
COPY models/ ./models/
COPY assets/ ./assets/
COPY data/sample_batch_orders.csv ./data/sample_batch_orders.csv

EXPOSE 7860

CMD ["gunicorn", "--chdir", "src", "--bind", "0.0.0.0:7860", "--workers", "2", "--timeout", "120", "app:app"]
