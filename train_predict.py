"""Train on all development data and write both prediction files."""
from __future__ import annotations

import pandas as pd

from freight_rate.data import DATA, city_coordinates, clean, daily_market_index, load
from freight_rate.model import StructuredRateModel


def december_inputs(december, coordinates):
    """Add what the chart file lacks: coordinates, and market_index via the daily mean."""
    out = december.drop(columns="predicted_rate").assign(market_index=float("nan"))
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = out[side].map(coordinates["lat"])
        out[f"{side}_lon"] = out[side].map(coordinates["lon"])
    return out


def main():
    train, target = load("train_test.csv"), load("validation.csv")
    # validation.csv features (no labels) supply the November-December market level.
    index = daily_market_index(train, target)
    fill = train["weight"].abs().median()
    model = StructuredRateModel().fit(clean(train, index, fill), train["posted_rate"])
    print(f"Trained on {model.inlier.sum():,} loads; "
          f"ignored {(~model.inlier).sum():,} with corrupted rates")

    target["predicted_rate"] = model.predict(clean(target, index, fill)).round(2)
    template = pd.read_csv(DATA / "validation_predictions_template.csv")[["load_id"]]
    result = template.merge(target[["load_id", "predicted_rate"]], on="load_id",
                            how="left", validate="one_to_one")
    result.to_csv("validation_predictions.csv", index=False)

    path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(path)
    features = december_inputs(december.assign(date=pd.to_datetime(december["date"])),
                               city_coordinates(train, target))
    december["predicted_rate"] = model.predict(clean(features, index, fill)).round(2)
    december.to_csv(path, index=False)
    print(f"Wrote validation_predictions.csv ({len(result):,} rows) and {path.name}")


if __name__ == "__main__":
    main()
