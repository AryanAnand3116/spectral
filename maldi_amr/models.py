"""Model zoo with one interface: ``fit(X, y, X_val, y_val)`` and ``decision_function(X)`` -> logits.

Validation data is used only for model selection / early stopping here;
probability calibration happens afterwards in :mod:`maldi_amr.calibration`.
"""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


class LogRegClassifier:
    """L2 logistic regression on sqrt intensities; C picked on validation AUROC."""

    def __init__(self, Cs=(1e-3, 1e-2, 1e-1), seed=0):
        self.Cs, self.seed = Cs, seed

    def fit(self, X, y, X_val, y_val):
        best = -1.0
        for C in self.Cs:
            pipe = make_pipeline(
                FunctionTransformer(np.sqrt),
                StandardScaler(),
                LogisticRegression(C=C, class_weight="balanced", max_iter=3000),
            ).fit(X, y)
            auc = roc_auc_score(y_val, pipe.decision_function(X_val))
            if auc > best:
                best, self.pipe, self.C_ = auc, pipe, C
        return self

    def decision_function(self, X):
        return self.pipe.decision_function(X)


class LightGBMClassifier:
    """Gradient-boosted trees, the strongest model in the DRIAMS paper."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y, X_val, y_val):
        self.model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0,
            random_state=self.seed, verbose=-1,
        )
        # lightgbm >= 4.7 renamed eval_set to eval_X/eval_y
        if "eval_X" in inspect.signature(self.model.fit).parameters:
            eval_kw = {"eval_X": (X_val,), "eval_y": (y_val,)}
        else:
            eval_kw = {"eval_set": [(X_val, y_val)]}
        self.model.fit(X, y, eval_metric="auc", callbacks=[lgb.early_stopping(100, verbose=False)], **eval_kw)
        return self

    def decision_function(self, X):
        return self.model.predict(X, raw_score=True)


def make_model(name: str, seed: int = 0, device: str = "auto", cnn_epochs: int = 60):
    if name == "lr":
        return LogRegClassifier(seed=seed)
    if name == "lgbm":
        return LightGBMClassifier(seed=seed)
    if name == "cnn":
        from .cnn import CNNClassifier  # torch import is slow; only pay for it when needed
        return CNNClassifier(seed=seed, device=device, epochs=cnn_epochs)
    raise ValueError(f"unknown model {name!r}; choose from lr, lgbm, cnn")
