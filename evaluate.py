"""Go back in time, warn about customers and check who really left.

python evaluate.py --dev   compares the models on the development months
python evaluate.py         measures the chosen model on the final months
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from churn_warning.model import CHOSEN, MODELS, predict_risk, rank_by_drop
from churn_warning.synthetic import load
from churn_warning.target import order_matrix, will_churn

# The outcomes of the development months are known before the final months begin.
DEV_MONTHS = pd.period_range("2023-03", "2023-08", freq="M").astype(str)
FINAL_MONTHS = pd.period_range("2024-02", "2024-07", freq="M").astype(str)
CAPACITY = 30  # customers the sales team can call each month
RESULTS_FILE = Path(__file__).parent / "results.json"


def backtest(monthly, months, rank):
    """One row per customer and month: score, position in the list and outcome."""
    orders = order_matrix(monthly)
    rows = []
    for month in months:
        scores = rank(monthly, month)
        rows.append(
            pd.DataFrame(
                {
                    "customer": scores.index,
                    "month": month,
                    "score": scores.to_numpy(),
                    "position": np.arange(1, len(scores) + 1),
                    "churned": will_churn(orders, month).loc[scores.index].to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def customers_warned(monthly, table):
    """How many customers that left were in at least one list before leaving."""
    left = table[table["churned"]]
    warned = left[left["position"] <= CAPACITY]
    return int(warned["customer"].nunique()), int(left["customer"].nunique())


def measure(monthly, table, is_probability):
    called = table[table["position"] <= CAPACITY]
    warned, left = customers_warned(monthly, table)
    result = {
        "precision": round(float(called["churned"].mean()), 4),
        "recall": round(float(called["churned"].sum() / table["churned"].sum()), 4),
        "customers_warned": warned,
        "customers_left": left,
        # Ranking metrics use the score, never the yes/no answer.
        "roc_auc": round(float(roc_auc_score(table["churned"], table["score"])), 4),
        "pr_auc": round(
            float(average_precision_score(table["churned"], table["score"])), 4
        ),
    }
    if is_probability:
        result["average_risk"] = round(float(table["score"].mean()), 4)
        result["brier"] = round(
            float(brier_score_loss(table["churned"], table["score"])), 4
        )
    return result


def precision_difference(ours, baseline, repeats=2000):
    """95% interval for the precision gain, resampling whole customers."""

    def by_customer(table):
        called = table[table["position"] <= CAPACITY]
        return called.groupby("customer")["churned"].agg(["sum", "count"])

    joined = by_customer(ours).join(by_customer(baseline), how="outer", rsuffix="_b")
    everyone = ours["customer"].unique()
    values = joined.reindex(everyone).fillna(0).to_numpy(dtype=float)
    draws = np.random.default_rng(0).integers(len(values), size=(repeats, len(values)))
    totals = values[draws].sum(axis=1)
    gain = totals[:, 0] / totals[:, 1] - totals[:, 2] / totals[:, 3]
    return [round(float(x), 4) for x in np.percentile(gain, [2.5, 97.5])]


def evaluate(months, models=(CHOSEN,)):
    monthly = load()
    tables = {"biggest_drop": backtest(monthly, months, rank_by_drop)}
    for name in models:
        tables[name] = backtest(
            monthly, months, lambda data, month, m=name: predict_risk(data, month, m)
        )
    base = tables["biggest_drop"]
    result = {
        "months": [months[0], months[-1]],
        "customers_per_month": round(len(base) / len(months)),
        "churn_rate": round(float(base["churned"].mean()), 4),
        "calls_per_month": CAPACITY,
    }
    for name, table in tables.items():
        result[name] = measure(monthly, table, name in MODELS)
        if name in MODELS:
            result[name]["precision_gain_95"] = precision_difference(table, base)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    if parser.parse_args().dev:
        print(json.dumps(evaluate(DEV_MONTHS, tuple(MODELS)), indent=2))
    else:
        final = evaluate(FINAL_MONTHS)
        RESULTS_FILE.write_text(json.dumps(final, indent=2) + "\n")
        print(json.dumps(final, indent=2))
