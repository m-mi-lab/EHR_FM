# Refilled windows: analysis plan

Written 2026-11-24, while the refilled inputs were still being built. No refilled prediction existed and none was looked at.

## Why

The sweeps cut each model's window to its last L tokens before removing content, and never refill it. Heavy removal
therefore leaves a short window. Its emptiness is informative: on complete records, the never-removed tokens in a
512-token window predict mortality with AUROC 0.75.

Every primary test at 90 % removed may carry part of this cue. `refill_run.py` removes the same share of content
(A1, random) from the whole history, then fills the window with the most recent remaining tokens, as a real record
with gaps would look.

## Data

The paired sample: the same 8,000 admissions per task, the same 2,000 patient resamples, the 14 models, and the count
model. There is one removal draw per task and fraction, shared by all models. The complete-record predictions are the
existing ones, because refilling changes nothing at 0 % (`refill_run.py` checks this token for token).

## Quantities, at 90 % removed (and 50 % for the curves)

Each quantity is computed exactly as in `stats_report.py`, with refilled inputs instead of cut ones:
1. the mean AUROC loss of the models;
2. the mean lead of the models over the count model;
3. the heterogeneity of the loss between models (Wald);
4. the Mistral minus other models difference in loss;
5. the risk estimates after recalibration on complete records (log E/O change);
6. the sensitivity change of the 10 % alert, using the thresholds and recalibration maps already fitted on complete records.

For each quantity, refilled minus cut is also reported, with its patient-bootstrap 95 % interval.

## Rule for the report, fixed now

- **A claim at 90 % removed stands** if its refilled estimate has the same sign as the cut estimate and its 95 % CI excludes zero. Otherwise it is reported as depending on the window design.
- **Magnitude.** Where refilled and cut estimates differ (their difference has a CI excluding zero), the report gives the refilled value as the realistic one and states the cut value as an upper or lower bound.
- **Status of these analyses.** They are a sensitivity analysis of a design artifact. They are reported as such, never as new primary tests, and the primary family is not changed.
