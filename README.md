# B2B churn early warning

[![Tests](https://github.com/wesleyosouza1/b2b-churn-early-warning/actions/workflows/tests.yml/badge.svg)](https://github.com/wesleyosouza1/b2b-churn-early-warning/actions/workflows/tests.yml)

Every month, lists the business customers most likely to stop buying in the next three
months, so that the sales team can call them in time.

> **Fictional data.** This repository is a small version, built from scratch, of a
> real project. The data is invented, and the results below are **not** the
> company's.

**[Open the live demo](https://wesleyosouza1.github.io/b2b-churn-early-warning/)** | **[Read about the real project](CASE_STUDY.md)**

**[Open the interactive project map](https://wesleyosouza1.github.io/b2b-churn-early-warning/docs/)**: every file, what it does and what it connects to, with a 6-step guided tour.

![Demo](demo.png)

## Problem

In this type of business, customers rarely cancel a contract. They just send fewer
orders, until they send none. When someone notices, it is usually too late. The sales
team can only call some customers each month, so the order of the list matters.

## Solution

1. **Define churn.** Three months in a row without orders. A pause of one or two months
   does not count.
2. **Describe each customer.** Change in orders, trend, complaints, late payments and
   response time, with what was known at the end of the month.
3. **Rank by risk.** A logistic regression, retrained every month, learns only from
   outcomes that were already known.
4. **Make the list.** The 30 customers with the highest risk.

```mermaid
flowchart LR
  A[Monthly orders] --> B[Signals known today] --> D[Risk model]
  A --> C[Past churn already confirmed] --> D
  D --> E[30 customers to call]
```

## Results

The program went back to six months, from February to July 2024, and made each list with
what was known then. About 470 customers were active each month, and 3.7% of them left
in the following three months.

| Method, with 30 calls a month | Called customers that left | Leaving customers called | PR-AUC |
|---|---|---|---|
| Random calls | 3.7% | 6.4% | 0.037 |
| Biggest drop in orders | 27.8% | 48.5% | 0.306 |
| **This project** | 28.9% | 50.5% | **0.405** |

What these numbers say:

- **Both lists are far better than chance**, by almost 8 times.
- **With 30 calls, no proven gain over the simple rule.** The 95% interval for the
  difference in the first column goes from -3.2 to +5.3 percentage points.
- **The model orders the whole list better**, as PR-AUC shows, and gives a risk for each
  customer. The simple rule only gives an order.

The model was chosen on an earlier period, from March to August 2023, whose outcomes
were known before the final months began. Gradient boosting was also tested and was not
better. The final months were measured once. The full output is in
[`results.json`](results.json).

## The months that matter

A churn project can look good and still be useless, if it uses information that nobody
had at the time. Two rules avoid that here:

- **A label takes five months to be known:** three for the warning and two more to
  confirm the last possible churn. Training stops before that gap.
- **The latest month is always used.** Ignoring it would make the warning one month
  late.

**Proof:** `tests/test_time.py` changes the future and checks that no risk changes. It
also changes the latest month and checks that the risk does.

## How to run

```bash
pip install -r requirements.txt
python evaluate.py          # results above
python evaluate.py --dev    # comparison used to choose the model
python -m pytest
python build_demo.py        # refreshes the data of the demo
python scripts/build_map.py # refreshes the map after code changes
```

| Path | Contents |
|---|---|
| `churn_warning/target.py` | definition of churn and when it is known |
| `churn_warning/features.py` | signals of each customer |
| `churn_warning/model.py` | risk model and the simple rule |
| `churn_warning/synthetic.py` | creates the fictional data |
| `data/monthly.csv` | 700 customers over 42 months, all fictional |
| `evaluate.py` | goes back in time and measures the lists |
| `tests/` | no leakage, definitions done by hand, numbers match the README |
| `index.html`, `demo_data.js` | demo with lists calculated in advance |
| `docs/` and `scripts/` | interactive map and the script that builds it from the code |

## Limitations

- **Seven in ten calls go to customers that were not leaving in that window.** Some were
  only early: C0616 was on the list of April 2024 and left in August, one month after
  the window.
- **Sudden exits are not seen.** C0344 bought as usual until May 2024 and stopped in
  June. It was near the end of the list.
- **High risks are underestimated.** Among customers with a risk from 20% to 50%, 64%
  left. Read a high number as a minimum.
- **It does not measure retention.** The project says who may leave, not whether a call
  makes them stay. That needs a test with a group that is not called.
- **The data is simpler than reality.** Most fictional customers decline before leaving,
  which also helps the simple rule.

## Author

**Wesley Oliveira de Souza**, Data Scientist.

I rebuilt the models of the real project, which already had an earlier version, and led
their migration to a new platform. The [case study](CASE_STUDY.md) covers the
architecture and results.
