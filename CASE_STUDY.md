# The real project

This page describes the project that inspired this repository. Names of people,
companies, systems and contacts were left out on purpose. The results in the README
belong to the fictional version, not to this project.

## Context

A diagnostics company processes samples for partner laboratories. When a partner starts
sending them somewhere else, there is no cancellation: the samples just stop coming. The
project tells the sales team, every month, which partners are at risk. An
earlier version already existed. I rebuilt the models and led the migration to a new
platform. The project is in use.

## Architecture

The pipeline runs once a month on a cloud data platform. The models are packaged as a
single unit and stored in a model registry.

```mermaid
flowchart LR
  A[Monthly history by partner] --> B[History of 3 and 12 months]
  B --> C[Model 1: may send zero samples]
  C --> D[Model 2: churn]
  B --> D
  D --> E[Monthly list] --> F[Sales team]
```

- **Data:** volume of samples, revenue, supplies, response time, quality problems and
  payments.
- **Model 1:** CatBoost, estimates the chance of a month without samples.
- **Model 2:** calibrated gradient boosting, which receives the answer of the first
  model as one more signal.

## Decisions that mattered

- **Two models in sequence.** A month without samples is common and is not always churn.
  The first model covers the first question and helps the second.
- **Only partners with at least six months of history.** Before that there is no normal
  level to compare with.
- **One package for everything.** Preparation and both models are registered together,
  so production cannot mix versions of the parts.

## The hard part

The project moved from one cloud platform to another, and the result had to stay the
same. The original models had been saved with an old version of the library, and the new
platform had a newer one, which could not run them directly.

| Problem | What was done |
|---|---|
| Old model did not run on the new library | Adapted the model when loading it |
| Saved files pointed to modules that no longer existed | Mapped old names to new ones |
| No easy way to know whether something had changed | Compared both platforms, month by month |

The comparison looked at which partners were in each list, how many they were and the
risk given to them.

## Result

On data kept apart from training, the retrained models had these results:

| Model | Precision | Recall |
|---|---|---|
| Month without samples | 10% | nearly 100% |
| Churn | 41% | 84% |

The first model alone warns about too many partners to be useful as a list. Its value is
in helping the second one.

These numbers have two limits. The test data was drawn at random from the same months as
the training data, so they are probably better than what happens in a new month. And they
show who was found, not how many partners stayed because of it.

## What this repository does differently

- It tests month by month, always in the future, instead of drawing test data at random.
- It measures the list the sales team can actually call.
- It uses a single, simpler model and compares it with a simple rule.
- It runs on a laptop, without a cloud platform or a model registry.
