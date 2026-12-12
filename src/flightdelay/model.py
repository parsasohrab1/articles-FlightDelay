"""Delay classifier training and inference."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


@dataclass
class DelayModel:
    clf: HistGradientBoostingClassifier
    feature_names: list[str]

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.clf.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)[:, 1]

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        proba = self.predict_proba(X)
        pred = (proba >= 0.5).astype(int)
        acc = float(np.mean(pred == y))
        try:
            auc = float(roc_auc_score(y, proba))
        except ValueError:
            auc = float("nan")
        return {"accuracy": acc, "roc_auc": auc, "positive_rate": float(np.mean(y))}


def build_model(max_iter: int = 80) -> DelayModel:
    clf = HistGradientBoostingClassifier(max_iter=max_iter, random_state=42)
    return DelayModel(clf=clf, feature_names=[])