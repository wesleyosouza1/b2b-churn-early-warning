"""Definitions checked by hand, and numbers in the README."""

import json
from pathlib import Path

import pandas as pd
import pytest

from churn_warning.features import build_features
from churn_warning.synthetic import generate, load
from churn_warning.target import churn_starts, will_churn

ROOT = Path(__file__).resolve().parent.parent
MONTHS = [f"2024-{number:02d}" for number in range(1, 11)]


def orders_of(*rows):
    names = [f"C{i}" for i in range(len(rows))]
    return pd.DataFrame(rows, index=names, columns=MONTHS, dtype=float)


def test_churn_needs_three_empty_months():
    orders = orders_of(
        [9, 9, 9, 9, 0, 0, 0, 0, 0, 0],  # leaves in May
        [9, 9, 9, 9, 0, 0, 9, 9, 9, 9],  # only a pause
    )
    starts = churn_starts(orders)
    assert starts.loc["C0"].to_numpy().nonzero()[0].tolist() == [4]
    assert not starts.loc["C1"].any()


def test_the_warning_covers_the_next_three_months():
    orders = orders_of([9, 9, 9, 9, 0, 0, 0, 0, 0, 0])
    answers = [bool(will_churn(orders, month).iloc[0]) for month in MONTHS[:5]]
    assert answers == [False, True, True, True, False]


def test_months_before_joining_are_not_empty_months():
    monthly = pd.DataFrame(
        {
            "customer": ["OLD"] * 10 + ["NEW"] * 7,
            "month": MONTHS + MONTHS[3:],
            "orders": 10,
            "complaints": 0,
            "late_days": 0,
            "response_days": 3.0,
        }
    )
    features = build_features(monthly, "2024-10")
    assert features.loc["NEW", "empty_months"] == 0
    assert features.loc["NEW", "usual_orders"] == pytest.approx(10)
    assert features.loc["NEW", "last_3_months_ratio"] == pytest.approx(1)


def test_saved_data_is_what_the_generator_creates():
    pd.testing.assert_frame_equal(load(), generate(), check_dtype=False)


def test_readme_shows_the_saved_results():
    results = json.loads((ROOT / "results.json").read_text())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("biggest_drop", "logistic"):
        row = results[name]
        assert f"{row['precision']:.1%} | {row['recall']:.1%}" in readme
        assert f"{row['pr_auc']:.3f}" in readme
    assert f"{results['churn_rate']:.1%}" in readme
