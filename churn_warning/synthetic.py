"""Create the fictional customers and monthly records used in this repository.

Run `python -m churn_warning.synthetic` to write data/monthly.csv again.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "monthly.csv"
N_CUSTOMERS = 700
MONTHS = pd.period_range("2021-07", "2024-12", freq="M").astype(str)


def generate(seed=11):
    """Return one row per customer and month, from the first month as a customer."""
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(1, N_CUSTOMERS + 1):
        customer = f"C{number:04d}"
        # Two thirds were already customers; the others join along the way.
        first = 0 if rng.random() < 0.65 else rng.integers(1, len(MONTHS) - 6)
        size = 12 + rng.lognormal(4.2, 1.0)
        service = rng.lognormal(0, 0.35)  # above 1 means worse service
        pays_late = rng.beta(1, 6)
        level, trend = 1.0, rng.normal(0, 0.006)
        state, left, drop = "normal", 0, 1.0

        for index in range(first, len(MONTHS)):
            complaints = rng.poisson(0.25 * service)
            late_days = int(rng.random() < pays_late) * rng.integers(5, 45)
            response_days = max(1.0, rng.normal(3 * service, 0.5))

            if state == "normal":
                # Bad service and late payments raise the risk, but do not decide it.
                risk = 0.004 + 0.006 * service + 0.008 * complaints
                risk += 0.0004 * late_days
                draw = rng.random()
                if draw < 0.35 * risk:
                    state = "gone"
                elif draw < risk:
                    state, left = "leaving", rng.integers(2, 6)
                    drop = rng.uniform(0.55, 0.85)
                elif draw < risk + 0.012:
                    # Looks like churn, but the customer recovers.
                    state, left = "dip", rng.integers(2, 5)
                    drop = rng.uniform(0.45, 0.8)
                elif draw < risk + 0.015:
                    state, left = "pause", rng.integers(1, 3)
            elif state in ("leaving", "dip", "pause"):
                left -= 1
                if left <= 0:
                    state = "gone" if state == "leaving" else "normal"

            level *= 1 + trend + rng.normal(0, 0.02)
            if state == "leaving":
                level *= drop
            season = 1 + 0.08 * np.sin(2 * np.pi * (index + 6) / 12)
            expected = size * level * season * rng.lognormal(0, 0.18)
            if state == "dip":
                expected *= drop
            orders = 0 if state in ("gone", "pause") else rng.poisson(expected)
            if state == "gone":
                complaints, late_days, response_days = 0, 0, np.nan
            rows.append(
                (
                    customer,
                    MONTHS[index],
                    orders,
                    complaints,
                    late_days,
                    response_days,
                )
            )
    columns = [
        "customer",
        "month",
        "orders",
        "complaints",
        "late_days",
        "response_days",
    ]
    return pd.DataFrame(rows, columns=columns).round({"response_days": 1})


def load():
    return pd.read_csv(DATA_FILE)


if __name__ == "__main__":
    table = generate()
    table.to_csv(DATA_FILE, index=False)
    print(f"{len(table):,} rows, {table['customer'].nunique()} customers")
