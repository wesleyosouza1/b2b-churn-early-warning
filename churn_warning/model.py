"""Train with the past and rank the customers by risk."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import build_features
from .target import MONTHS_TO_KNOW, order_matrix, will_churn

# Class weights are not used: they would find the same customers but turn a risk of
# 5% into something close to 50%.
MODELS = {
    "logistic": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=1000),
    ),
    "boosting": lambda: HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=120,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=5,
        random_state=0,
    ),
}
CHOSEN = "logistic"  # picked with `python evaluate.py --dev`


def training_months(all_months, month):
    """Past months whose outcome was already known at the end of `month`."""
    position = list(all_months).index(month)
    return list(all_months)[5 : position - MONTHS_TO_KNOW + 1]


def training_set(monthly, month):
    """Features and labels available at the end of `month`."""
    known = monthly[monthly["month"] <= month]
    orders = order_matrix(known)
    features, labels = [], []
    for past in training_months(orders.columns, month):
        rows = build_features(known, past)
        features.append(rows)
        labels.append(will_churn(orders, past).loc[rows.index])
    return pd.concat(features), pd.concat(labels)


def predict_risk(monthly, month, model=CHOSEN):
    """Risk of churn in the three months after `month`, highest first."""
    x_train, y_train = training_set(monthly, month)
    x_now = build_features(monthly, month)
    fitted = MODELS[model]().fit(x_train, y_train)
    risk = pd.Series(fitted.predict_proba(x_now)[:, 1], index=x_now.index)
    return risk.sort_values(ascending=False, kind="stable")


def rank_by_drop(monthly, month):
    """Baseline: customers whose last three months fell the most."""
    ratio = build_features(monthly, month)["last_3_months_ratio"]
    return (-ratio).sort_values(ascending=False, kind="stable")
