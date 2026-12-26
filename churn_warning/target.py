"""Define churn and say when it can be known.

A customer churns in the first month of three in a row without orders. One or two
empty months can be a holiday or a pause, so they do not count.
"""

import numpy as np
import pandas as pd

EMPTY_MONTHS = 3  # months in a row without orders
WARNING_MONTHS = 3  # how far ahead the warning looks
# The label of a month is only complete after the warning window ends and the last
# possible churn is confirmed.
MONTHS_TO_KNOW = WARNING_MONTHS + EMPTY_MONTHS - 1


def order_matrix(monthly):
    """Customers in rows, months in columns. NaN means "not a customer yet"."""
    return monthly.pivot(index="customer", columns="month", values="orders")


def churn_starts(orders):
    """True in the first month of each run of EMPTY_MONTHS months without orders."""
    empty = (orders == 0).to_numpy()
    starts = np.zeros_like(empty)
    for month in range(1, empty.shape[1] - EMPTY_MONTHS + 1):
        run = empty[:, month : month + EMPTY_MONTHS].all(axis=1)
        starts[:, month] = run & (orders.iloc[:, month - 1] > 0).to_numpy()
    return pd.DataFrame(starts, index=orders.index, columns=orders.columns)


def will_churn(orders, month):
    """Does churn start in the WARNING_MONTHS after `month`? One value per customer."""
    position = orders.columns.get_loc(month)
    if position + MONTHS_TO_KNOW >= orders.shape[1]:
        raise ValueError(f"The outcome of {month} is not known yet")
    window = churn_starts(orders).iloc[:, position + 1 : position + 1 + WARNING_MONTHS]
    return window.any(axis=1)
