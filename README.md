# HeartPredict — Heart Disease Prediction

A clean web application for heart disease risk prediction built on the `ML-2-Heart.ipynb` K-Nearest Neighbors (`KNeighborsClassifier`) pipeline.

## Project Structure

- `app.py` — FastAPI backend replicating notebook data cleaning, one-hot encoding, scaling, and KNN inference
- `static/` — Frontend UI (`index.html`, `styles.css`, `app.js`, and logo assets)
- `KNN_heart.pkl`, `scaler.pkl`, `columns.pkl` — Trained model artifacts exported from `ML-2-Heart.ipynb`
- `ML-2-Heart.ipynb` — Exploratory data analysis, preprocessing, and 5-model benchmark notebook
- `requirements.txt` — Python dependencies for local execution and hosting

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.
