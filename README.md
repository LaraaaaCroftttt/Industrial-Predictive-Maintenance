# Industrial Predictive Maintenance | Python & Machine Learning

A reproducible, educational machine failure screening project using fictional manufacturing sensor snapshots. The dataset represents 16 machines across four machine types, with 240 days of labeled history (3,840 observations) and a later set of 16 unlabeled snapshots. The illustrative target is whether a simulated failure occurs in the next 24 hours.

## Interactive Power BI Dashboards

### Machine Risk Overview

![Machine Risk Overview](Machine-Risk-Dashboard.png)

### Machine Learning Performance

![Machine Learning Performance](ML-Performance-Dashboard.png)

## Machine Learning Evaluation

### ROC and Precision-Recall Curves

![Model Evaluation](outputs/Model-Evaluation.png)

### Confusion Matrix

![Confusion Matrix](outputs/Confusion-Matrix.png)

## Power BI Report

The included Power BI report provides interactive machine screening and model performance visualizations.

To refresh the report on another computer, regenerate the CSV outputs and update the Power BI data source paths to your local project folder.

## Workflow

1. Generate synthetic observations and probabilistic failure outcomes.
2. Split historical observations chronologically into training (60%), validation (20%) and test (20%) periods.
3. Fit preprocessing and Logistic Regression / Random Forest on the training period only.
4. Choose the model with the highest validation average precision (AP). Select each model's example screening threshold on validation by maximizing F2, which weights recall more heavily than precision.
5. Evaluate both models on the untouched test period and score the later unlabeled snapshots using the selected model.
6. Export reports, model evaluation plots and CSV data for Power BI.

## Run locally

Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe generate_data.py
    .\.venv\Scripts\python.exe train_models.py
    .\.venv\Scripts\python.exe -m unittest -v

## Evaluation

The simulated history contains 261 failures (6.8%). On the chronological holdout (768 snapshots; 52 failures), an example run produced:

| Model | ROC-AUC | Average precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.694 | 0.165 | 0.131 | 0.538 | 0.211 |
| Random Forest | 0.721 | 0.135 | 0.107 | 0.750 | 0.188 |

Logistic Regression was selected before examining the test period, because it achieved higher validation AP (0.217 versus 0.165). Its validation-selected threshold was 0.10. On the test period it identified 28 of 52 simulated failures while issuing 185 false-positive flags. The example latest snapshot flagged five of 16 machines. Exact results can vary slightly across software versions.

The test-set failure prevalence is 6.8%, the approximate no-skill AP reference. Both models show some ranking signal, but their low precision and missed events demonstrate why a screening tool must be evaluated carefully rather than trusted as an operational decision system. Reported accuracy by itself would be misleading on this imbalanced dataset.

## Input and output files

- generate_data.py — deterministic synthetic history and unlabeled snapshot generator
- train_models.py — preprocessing, classification, validation, evaluation and exports
- test_pipeline.py — five automated dataset, temporal split, feature and output checks
- sensor_data.csv — historical observations with simulated next-day outcomes
- current_snapshot.csv — later observations without future outcomes
- outputs/model_metrics.csv — model comparison and confusion matrix counts
- outputs/test_predictions.csv — selected-model scores and observed simulated outcomes in the test period
- outputs/machine_risk.csv — latest machine screening results
- outputs/Model-Evaluation.png — ROC and precision–recall curves
- outputs/Confusion-Matrix.png — test confusion matrix for the selected model
- outputs/analysis_report.txt — human-readable results

## Feature and metric notes

Predictors include machine type, temperature, vibration, rotational speed, motor current, ambient temperature, operating hours, hours since maintenance and load. Machine ID, observation date, future outcome and latent simulation variables are excluded from predictors. The recorded date separates the chronological periods. Outcome labels are simulated after observations are generated; maintenance and failures alter subsequent simulated condition.

ROC-AUC measures discrimination across thresholds; AP summarizes precision–recall performance. Precision is the fraction of review flags that correspond to simulated failures; recall is the fraction of simulated failures flagged. The model's estimated probability is shown as an uncalibrated screening score. The chosen threshold is illustrative, not a maintenance intervention recommendation.

## Limitations

This project is an educational example using synthetic data, not real telemetry or a validated predictive maintenance system. The model was tested on later observations from the same fictional machines; it was not validated on unseen real assets or sites. Outputs are not suitable for maintenance, shutdown, safety or asset-control decisions. Real deployment would require independent real-world data, domain validation, calibration, monitoring, and qualified human review.
