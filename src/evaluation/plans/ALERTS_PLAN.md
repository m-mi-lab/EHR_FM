# Risk estimates and alerts on incomplete records: analysis plan

Written 2026-11-24, before any calibration or alert statistic was computed on thinned records. Seen before writing: the
scale of the complete-record predictions of five models (weighted mean predicted risk on complete records: mortality
6.6 to 11.6 % against 2.3 % observed; length of stay 34 to 41 % against 22.5 %; readmission 37 to 42 % against 21.1 %),
and that fine-tuning weights the positive class by (1 - prevalence) / prevalence (ICLR/code/src/finetune.py:61-62).

## Question

When the record is incomplete, can a site still trust the model's risk estimates and its alerts?

## Hypothesis

A site validates a model on complete records: it recalibrates the risk estimates and sets an alert threshold there.
With content removed, the recalibrated risk estimates drift and the alert, at the validated threshold, catches a
different share of the events. Expected direction: a thinned record looks healthier, so the predicted risk falls, the
alert fires less often and misses more events. All tests are two-sided.

## Data

Paired sample (paired_run.py): 8,000 held-out admissions per task with per-admission predictions of the 14 models and
the count model under random removal of content (A1) at 0, 50 and 90 %. Mortality keeps all 985 deaths, so every
rate is weighted to the held-out cohort with the subset weights w (survivors 5.94, deaths 1; constant for the other
two tasks).

## Procedure, per model and task

1. Five folds by patient. For each fold, fitted on the complete records of the other four folds:
   - recalibration: weighted logistic regression of the outcome on the logit of the score (intercept and slope);
   - alert threshold: the score above which 10 % of admissions fall (weighted).
   Both are applied to the fold's predictions at 0, 50 and 90 % removed.
2. Risk estimates. E/O: expected events (sum of the recalibrated risks) over observed events. Calibration slope:
   weighted logistic regression of the outcome on the logit of the recalibrated risk.
3. Alerts at the validated threshold: alert rate, sensitivity (share of events alerted) and positive predictive value.
4. Re-set threshold: the score above which 10 % of the other folds' thinned records fall. It needs scores only, no
   outcomes, so a site can set it. Sensitivity at the re-set threshold splits the lost sensitivity into the part that
   re-setting recovers and the part lost with discrimination.

## Inference

Patients are resampled, 2,000 times: the paired sample's resamples (rq3_common.cluster_boot_idx). The recalibration
maps and thresholds are held fixed in the resamples. Estimates are means over the 14 models.

Primary. These tests join the report's primary family, and Holm's correction runs over all primary tests. Per task:
- P1: log(E/O at 90 % removed) - log(E/O on the complete record) differs from 0.
- P2: sensitivity at the validated threshold, 90 % removed minus the complete record, differs from 0.

Equivalence, in their own Holm family. They are used only to call a primary result that is not significant
"unchanged". The margins are an E/O ratio within 0.9 to 1.1, and sensitivity within 0.05.

Exploratory, with uncorrected P:
- the same at 50 % removed;
- alert rate, positive predictive value and calibration slope;
- the re-set threshold and the split of the lost sensitivity;
- alert budgets of 5 % and 20 %;
- E/O of the raw scores on complete records;
- the count model;
- per-model results.

## Limits known in advance

- **Removal design.** It is the same as in the rest of the report: the window is cut before removal and not refilled.
- **Fitting.** Recalibration and thresholds are fitted by cross-fitting within the sample, not on a separate
  validation cohort.
