# Freight rate prediction

Predicts `posted_rate` for the 12,000 loads in `data/validation.csv` (November–December 2025) from labelled loads covering January–October 2025.

## Run

Python 3.11 or newer (developed on 3.13).

```bash
python -m pip install -r requirements.txt
python train_predict.py     # writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python validate.py          # forward-in-time validation, writes results/validation.csv
python make_report.py       # writes report.pdf
python -m pytest -q
```

Run them in this order: the report uses the outputs of `score.py` and `validate.py`.

## Approach

- **Split:** three forward folds. Each trains on the past and tests on the next two months. Each is repeated with eight cities held out, because validation has eight unseen cities.
- **Model:** a penalised linear model on log(rate), with trend, quarter-end ramp, location surface, and shrunken city and lane effects.
- **`quote_signal` is excluded.** It tracks rate per mile almost perfectly within a month, but its sign flips between months and it carries no signal in November–December.
- **Result:** 1.1–1.2% median error on future months. See `report.pdf`.

## Files

| Path | Purpose |
|---|---|
| `freight_rate/data.py` | Loading and cleaning |
| `freight_rate/model.py` | The model |
| `validate.py` | Splits, baselines and comparison |
| `train_predict.py` | Final training and prediction |
| `make_report.py` | Report |
| `score.py` | Provided scorer, unchanged |
