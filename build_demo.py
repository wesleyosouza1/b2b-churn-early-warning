"""Write demo_data.js, the pre-computed lists shown by index.html."""

import json
from pathlib import Path

from churn_warning.features import build_features
from churn_warning.model import predict_risk, rank_by_drop
from churn_warning.synthetic import load
from churn_warning.target import order_matrix, will_churn
from evaluate import FINAL_MONTHS

OUTPUT = Path(__file__).parent / "demo_data.js"


def signals(row):
    """Facts a salesperson can check. They describe the customer, not the model."""
    found = []
    change = row["last_3_months_ratio"] - 1
    if abs(change) >= 0.1:
        word = "down" if change < 0 else "up"
        found.append(f"Orders {word} {abs(change):.0%} in 3 months")
    if row["last_month_ratio"] <= 0.6:
        found.append(f"Last month at {row['last_month_ratio']:.0%} of usual")
    if row["complaints_3_months"] >= 2:
        found.append(f"{row['complaints_3_months']:.0f} complaints")
    if row["late_days_3_months"] >= 5:
        found.append("Late payments")
    return found


def main():
    monthly = load()
    orders = order_matrix(monthly)
    output = {}
    for month in FINAL_MONTHS:
        risk = predict_risk(monthly, month)
        rule = {c: i for i, c in enumerate(rank_by_drop(monthly, month).index, 1)}
        left = will_churn(orders, month)
        features = build_features(monthly, month)
        history = orders.loc[:, :month].iloc[:, -12:]
        output[month] = [
            {
                "id": customer,
                "risk": round(float(value), 3),
                "rule": rule[customer],
                "left": bool(left[customer]),
                "history": [
                    None if x != x else int(x) for x in history.loc[customer]
                ],
                "signals": signals(features.loc[customer]),
            }
            for customer, value in risk.items()
        ]
    text = json.dumps(output, separators=(",", ":"))
    OUTPUT.write_text(f"const MONTHS = {text};\n", encoding="utf-8")
    print(f"{OUTPUT.name}: {len(output)} months")


if __name__ == "__main__":
    main()
