"""
Trains an XGBoost classifier on real H2H match data,
saves the artifacts, and outputs match outcome probabilities.

Outcomes:
  0 = Team A wins
  1 = Draw
  2 = Team B wins
"""

import os
import numpy as np
import pandas as pd
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import joblib

logger = logging.getLogger(__name__)
MODELS_DIR = "models"


def train(X: pd.DataFrame, y: np.ndarray, matchup_key: str):
    os.makedirs(MODELS_DIR, exist_ok=True)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0,
    )

    # Calibration smooths the raw probabilities — XGBoost alone tends to be overconfident
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)

    # Cross-val accuracy so we know the model isn't just memorising
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy")
    logger.info(f"[{matchup_key}] CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    model.fit(X_scaled, y)

    joblib.dump(model,  f"{MODELS_DIR}/{matchup_key}_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/{matchup_key}_scaler.pkl")
    logger.info(f"[{matchup_key}] Model saved to {MODELS_DIR}/")
    return model, scaler


def load(matchup_key: str):
    model  = joblib.load(f"{MODELS_DIR}/{matchup_key}_model.pkl")
    scaler = joblib.load(f"{MODELS_DIR}/{matchup_key}_scaler.pkl")
    return model, scaler


def predict(model, scaler, inference_row: pd.DataFrame, team_a: str, team_b: str) -> dict:
    X_scaled  = scaler.transform(inference_row)
    probs     = model.predict_proba(X_scaled)[0]
    predicted = int(np.argmax(probs))

    outcome_map = {0: f"{team_a} Win", 1: "Draw", 2: f"{team_b} Win"}
    return {
        "predicted_outcome": outcome_map[predicted],
        "confidence":        round(float(probs[predicted]), 4),
        "probabilities": {
            f"{team_a} Win": round(float(probs[0]), 4),
            "Draw":          round(float(probs[1]), 4),
            f"{team_b} Win": round(float(probs[2]), 4),
        },
    }
