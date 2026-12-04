# Freight Rate Prediction Challenge

Predicts the posted rate of a freight load from its lane, distance, equipment, weight, date and
market signals. See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions and
[`reports/Freight_Rate_Report.docx`](reports/Freight_Rate_Report.docx) for the full write-up.

## Results

Validation is time-based: train on everything before a cutoff, test on the next two months
(the final set is the two months after the development data).

| | MAPE* | MAE* | MAE (all rows) |
|---|---|---|---|
| Holdout: train Jan-Aug, test Sep-Oct | 1.31% | $29 | $85 |
| Mean of 4 rolling folds | 2.57% | | $111 |
| Baseline ($/mile by equipment x distance), 4-fold mean | 8.38% | | $212 |

\* excluding the ~1.4% of test loads whose labels are corrupted (rates 3-6x off), which no model can predict.

## Run it

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/eda.py          # data-quality summary + figures      (~10 s)
python scripts/train.py        # backtests, comparisons, final model  (~3 min)
python scripts/predict.py      # validation_predictions.csv + December rows
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`score.py` validates both files and writes `scorer_results/candidate_december.png`.

## Layout

```
data/                       input files (december_chart_inputs.csv gets predicted_rate filled in)
src/freight_rate/
  config.py                 paths and constants
  data.py                   loading and cleaning (weight sign/cap/missing, market_index imputation)
  features.py               feature engineering
  modeling.py               label-error filter, FreightRateModel, time splits, metrics
scripts/
  eda.py                    data-quality summary -> reports/figures/
  train.py                  validation + final fit -> artifacts/metrics.json, artifacts/model.pkl
  predict.py                final-set and December predictions
artifacts/                  metrics.json (every validation number in the report)
reports/                    report, figures, Loom talking points
scorer_results/             candidate_december.png from score.py
validation_predictions.csv  submission file: load_id,predicted_rate
```

## Approach in brief

- **Cleaning**: negative weights made positive, missing weight left to LightGBM with a flag,
  weight cap flagged, missing `market_index` filled with the same day's mean, and 677 label
  errors (rates 3-6x off) removed from training with an out-of-fold residual filter.
- **Model**: log(rate) = linear offset (time trend ~7.6%/year + market_index elasticity ~0.15)
  + LightGBM on distance, geometry, equipment, weight, market signals and days to quarter end.
  The offset lets the model extrapolate the trend into Nov-Dec, which trees cannot do on their own.
- **New cities**: 8 cities in the final set never appear in training, so the model uses
  coordinates instead of city names; a held-out-city test shows 1.54% vs 1.34% MAPE.
