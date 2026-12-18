# Supervised Prediction Comparison — Week 03

## Purpose and limitations
Compare simple supervised predictors using reproducible teaching data. Wine classification predicts a category (cultivar 0, 1 or 2), whereas regression predicts a numeric delivery time in minutes. Wine is not a delivery-lateness dataset. The fictional delivery data are deliberately nonlinear, contain only 20 rows and cannot establish real-world delivery performance. The small held-out sets and one fixed split limit generalization.

## Data provenance and features
- Wine: built-in `sklearn.datasets.load_wine`, 178 rows, 13 chemical measurements (alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, color intensity, hue, OD280/OD315 and proline). Target: cultivar class.
- Delivery: self-created 20-row CSV in `data/`, distance 1–20 km; target minutes generated as 12 + 1.8 × distance + 0.12 × distance² plus fixed noise between -2 and 2 minutes.

## Setup and execution
Use Python 3.11 or newer (with compatible wheels for the pinned dependencies). From this folder:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python walkthrough/sample_walkthrough.py > outputs/walkthrough_output.txt
python baseline.py > outputs/baseline_output.txt
python supervised_prediction.py > outputs/actual_output.txt
```
The final script also writes `outputs/test_report.csv`. Run baseline before final because both write the test report. Successful execution prints metrics and predictions and reports 14 passing checks.

## Methods
Fixed seed 42, 75% development and 25% held-out. Four shared development folds per task; stratification for classification. Scaling is fitted inside each classification pipeline to prevent leakage. Compare logistic regression, KNN and SVM using accuracy. Compare dummy mean, linear and polynomial regression using mean absolute error (MAE). Select by development scores only, then fit on all development rows and evaluate the selected model on held-out rows. Baseline and final runs are separate reproducible demonstrations; no parameter choice uses held-out scores.

## Actual results
| Classifier | Validation accuracy |
|---|---:|
| Logistic regression | 0.9701 |
| KNN k=5 | 0.9552 |
| SVM | 0.9926 |
| KNN k=3 | 0.9552 |

SVM selected: held-out accuracy 0.9778 (44/45). Row 130 was class 2 but predicted as class 1. Reducing k from 5 to 3 gave no improvement.

| Regressor | Validation MAE (minutes) |
|---|---:|
| Dummy | 20.9492 |
| Linear | 2.9678 |
| Polynomial degree 2 | 1.1859 |
| Polynomial degree 3 | 1.3682 |

Degree 2 selected: held-out MAE 1.7902 minutes. The nonlinear data favor degree 2; degree 3 increases validation error. Largest held-out absolute error: row 17, actual 85.28, predicted 82.7384 minutes.

## Testing and evidence
14/14 checks passed in the final run. Empty inputs correctly raise ValueError; a single row produces one prediction. Repeating normal predictions after the boundary case gives identical results. All candidates use the same development folds. See outputs for full results and CSV test report. The test report records observed rather than assumed results.

## Walkthrough status
Sheet 3 was not supplied. The walkthrough folder contains an independently created illustrative example, not an exact reproduction. Replace it with the supplied Sheet 3 code and inputs and regenerate its output before submission if exact reproduction is required.

## References
- https://scikit-learn.org/stable/supervised_learning.html
- https://scikit-learn.org/stable/auto_examples/index.html
- https://github.com/scikit-learn/scikit-learn
- https://docs.python.org/3/tutorial/
