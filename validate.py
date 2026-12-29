"""Forward-in-time validation. Writes results/validation.csv and prints the tables."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from freight_rate.data import clean, daily_market_index, load
from freight_rate.model import StructuredRateModel

# (name, last training day, first test day, last test day). Every test window is two
# months. The first two are months 2-3 of a quarter, exactly like Nov-Dec.
FOLDS = [
    ("May-Jun", "2025-04-30", "2025-05-01", "2025-06-30"),
    ("Aug-Sep", "2025-07-31", "2025-08-01", "2025-09-30"),
    ("Sep-Oct", "2025-08-31", "2025-09-01", "2025-10-31"),
]
N_UNSEEN_CITIES = 8  # validation.csv has eight cities absent from training


def scores(actual, predicted) -> dict:
    """Metrics on all rows. Corrupted labels are kept, so only median_APE is robust to them."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = np.abs(actual - predicted)
    pct = 100 * error / actual
    return {"MAE": error.mean(), "RMSE": np.sqrt((error**2).mean()),
            "median_APE": np.median(pct), "MAPE": pct.mean(), "n": len(actual)}


def tree_frame(df, quote):
    cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight",
            "market_index", "days_to_quarter_end"] + (["quote_signal"] if quote else [])
    X = df[cols].copy()
    X["flatbed"], X["reefer"] = df.equipment.eq("Flatbed"), df.equipment.eq("Reefer")
    X["day"], X["dow"] = df.date.dt.dayofyear, df.date.dt.dayofweek
    return X.astype(float)


def tree_predict(train, test, quote):
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.08,
                                          max_leaf_nodes=31, random_state=0)
    # Model rate per mile, which removes most of the distance dependence.
    model.fit(tree_frame(train, quote), np.log(train.posted_rate / train.distance))
    return np.exp(model.predict(tree_frame(test, quote))) * test.distance.to_numpy()


def baseline_predict(train, test):
    """Median rate per mile by equipment and distance band."""
    edges = [0, 150, 250, 400, 600, 900, 1300, 2000, np.inf]
    band = lambda d: pd.cut(d.distance, edges, labels=False)
    table = (train.posted_rate / train.distance).groupby([train.equipment, band(train)]).median()
    keys = pd.MultiIndex.from_arrays([test.equipment, band(test)])
    return table.reindex(keys).to_numpy() * test.distance.to_numpy()


def structured_predict(train, test, **kw):
    return StructuredRateModel(**kw).fit(train, train.posted_rate).predict(test)


MODELS = {
    "baseline": baseline_predict,
    "trees + quote_signal": lambda a, b: tree_predict(a, b, True),
    "trees": lambda a, b: tree_predict(a, b, False),
    "structured": structured_predict,
    "structured, no lanes": lambda a, b: structured_predict(a, b, lane_shrinkage=1e9),
    "structured, no trimming": lambda a, b: structured_predict(a, b, trim=False),
}


def prepare(train, test):
    fill = train.weight.abs().median()
    index = daily_market_index(train, test)
    return clean(train, index, fill), clean(test, index, fill)


def make_split(name):
    df = load("train_test.csv")
    if name == "Random 80/20":
        mask = np.random.default_rng(0).random(len(df)) < 0.8
        return prepare(df[mask], df[~mask])
    unseen = name.startswith("Unseen cities ")
    _, end, start, stop = next(f for f in FOLDS if f[0] == name.removeprefix("Unseen cities "))
    train, test = df[df.date <= end], df[df.date.between(start, stop)]
    if unseen:
        cities = np.random.default_rng(1).choice(sorted(df.pickup.unique()), N_UNSEEN_CITIES, False)
        touches = lambda d: d.pickup.isin(cities) | d.delivery.isin(cities)
        train, test = train[~touches(train)], test[touches(test)]
    return prepare(train, test)


def run(job):
    split, model = job
    train, test = make_split(split)
    prediction = MODELS[model](train, test)
    return {"split": split, "model": model, **scores(test.posted_rate, prediction)}


def main():
    names = [f[0] for f in FOLDS]
    splits = names + ["Unseen cities " + n for n in names] + ["Random 80/20"]
    jobs = [(s, m) for s in splits for m in MODELS]
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(run, jobs))
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/validation.csv", index=False, float_format="%.4f")
    for metric in ("median_APE", "MAPE", "MAE", "RMSE"):
        print(f"\n{metric}")
        print(table.pivot(index="model", columns="split", values=metric)
              .loc[list(MODELS), splits].round(2).to_string())


if __name__ == "__main__":
    main()
