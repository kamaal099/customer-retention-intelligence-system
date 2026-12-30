"""Train the pipeline used by the Streamlit application."""
import json
import sys

import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
THRESHOLD = 0.4


def train(path):
    data = pd.read_csv(path)
    y = data["Exited"]
    train_x, test_x, train_y, test_y = train_test_split(
        data[FEATURES], y, stratify=y, test_size=0.2, random_state=42
    )
    encoder = make_column_transformer(
        (OneHotEncoder(), ["Geography", "Gender"]), remainder="passthrough"
    )
    model = make_pipeline(
        encoder, RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4)
    )
    model.fit(train_x, train_y)
    scores = model.predict_proba(test_x)[:, 1]
    labels = scores > THRESHOLD
    metrics = dict(train_rows=len(train_y), test_rows=len(test_y), threshold=THRESHOLD,
                   accuracy=accuracy_score(test_y, labels),
                   precision=precision_score(test_y, labels),
                   recall=recall_score(test_y, labels), roc_auc=roc_auc_score(test_y, scores))
    with open("metrics.json", "w") as output:
        json.dump(metrics, output, indent=2)
    joblib.dump(model, "churn_pipeline.pkl", compress=3)


if __name__ == "__main__":
    train(sys.argv[1])
