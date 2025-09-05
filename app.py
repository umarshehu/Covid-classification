from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib

scaler = joblib.load("scaler.pkl")        # StandardScaler or similar
model  = joblib.load("covid_class.pkl")         # the trained classifier
features = joblib.load("features.pkl")    # list of feature names

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True})

@app.route("/predict", methods=["POST"])
def predict():

    payload = request.get_json(force=True)

    rows = [payload] if isinstance(payload, dict) else payload


    X = pd.DataFrame.from_records(rows)


    for f in features:
        if f not in X.columns:
            X[f] = 0
    X = X[features]


    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)


    Xs = scaler.transform(X)

    # get scores
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(Xs)[:, 1]
    elif hasattr(model, "decision_function"):
        s = model.decision_function(Xs)
        probs = 1.0 / (1.0 + np.exp(-s))    
    else:

        probs = model.predict(Xs).astype(float)

    labels = (probs >= 0.5).astype(int)


    out = []
    for p, y in zip(probs, labels):
        out.append({"prob_positive": float(p), "label": int(y)})

    return jsonify(out)

if __name__ == "__main__":
    # run locally: python app.py  -> visit http://127.0.0.1:5000/covid
    app.run(host="0.0.0.0", port=5000, debug=True)
