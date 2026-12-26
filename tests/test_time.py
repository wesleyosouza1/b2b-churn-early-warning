"""Nothing from the future may reach the model, and the warning must be about it."""

import pandas as pd
import pytest

from churn_warning.features import build_features
from churn_warning.model import predict_risk, training_months
from churn_warning.synthetic import load
from churn_warning.target import MONTHS_TO_KNOW, order_matrix, will_churn

MONTH = "2024-04"


@pytest.fixture(scope="module")
def monthly():
    return load()


def test_changing_the_future_does_not_change_the_risk(monthly):
    changed = monthly.copy()
    future = changed["month"] > MONTH
    changed.loc[future, "orders"] = 0
    changed.loc[future, "complaints"] = 99
    pd.testing.assert_series_equal(
        predict_risk(monthly, MONTH), predict_risk(changed, MONTH)
    )


def test_the_latest_month_changes_the_risk(monthly):
    # If the last known month were ignored, the warning would be one month late.
    customer = predict_risk(monthly, MONTH).index[-1]
    changed = monthly.copy()
    row = (changed["customer"] == customer) & (changed["month"] == MONTH)
    changed.loc[row, "orders"] = 1
    before = build_features(monthly, MONTH).loc[customer]
    after = build_features(changed, MONTH).loc[customer]
    assert after["last_month_ratio"] < before["last_month_ratio"]
    assert (
        predict_risk(changed, MONTH)[customer] > predict_risk(monthly, MONTH)[customer]
    )


def test_training_only_uses_outcomes_that_were_already_known(monthly):
    months = list(order_matrix(monthly).columns)
    last = training_months(months, MONTH)[-1]
    assert months.index(last) + MONTHS_TO_KNOW == months.index(MONTH)


def test_an_unknown_outcome_raises_an_error(monthly):
    with pytest.raises(ValueError):
        will_churn(order_matrix(monthly), "2024-12")
