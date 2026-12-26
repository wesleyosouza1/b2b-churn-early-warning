"""Describe each customer at the end of a month, using only what was known then."""

import numpy as np
import pandas as pd

MIN_MONTHS = 6  # shorter histories are too short to see a change


def build_features(monthly, month):
    """One row per customer that bought in `month` and has enough history."""
    known = monthly[monthly["month"] <= month]
    last_12 = sorted(known["month"].unique())[-12:]
    known = known[known["month"].isin(last_12)]

    def table(column):
        return known.pivot(index="customer", columns="month", values=column)

    # Months before the customer joined stay as NaN. Filling them with zero would
    # make a new customer look like one that had stopped buying.
    orders = table("orders").reindex(columns=last_12)
    recent, before = orders.iloc[:, -3:], orders.iloc[:, :-3]
    usual = before.mean(axis=1)
    position = np.arange(6) - 2.5

    features = pd.DataFrame(
        {
            "usual_orders": usual,
            "last_month_ratio": orders.iloc[:, -1] / usual,
            "last_3_months_ratio": recent.mean(axis=1) / usual,
            "trend_6_months": orders.iloc[:, -6:].mul(position).sum(axis=1)
            / (17.5 * usual),
            "variation": before.std(axis=1) / usual,
            "empty_months": (orders == 0).sum(axis=1),
            "months_known": orders.notna().sum(axis=1),
            "complaints_3_months": table("complaints").iloc[:, -3:].sum(axis=1),
            "late_days_3_months": table("late_days").iloc[:, -3:].mean(axis=1),
            "response_days_3_months": table("response_days").iloc[:, -3:].mean(axis=1),
        }
    )
    active = (orders.iloc[:, -1] > 0) & (features["months_known"] >= MIN_MONTHS)
    return features[active & (usual > 0)]
