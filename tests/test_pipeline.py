import numpy as np
import pandas as pd
import pytest

from freight_rate.data import clean, daily_market_index, load
from freight_rate.model import StructuredRateModel


@pytest.fixture(scope="module")
def fitted():
    train, target = load("train_test.csv"), load("validation.csv")
    index = daily_market_index(train, target)
    model = StructuredRateModel().fit(clean(train, index, 31_000), train["posted_rate"])
    return model, target, index


def test_cleaning_repairs_inputs_without_dropping_rows(fitted):
    _, target, index = fitted
    out = clean(target, index, 31_000)
    assert len(out) == len(target)
    assert (out["weight"] > 0).all() and out["market_index"].notna().all()
    assert out.loc[out["date"] == "2025-12-31", "days_to_quarter_end"].eq(0).all()


def test_quote_signal_is_never_used(fitted):
    model, target, index = fitted
    changed = target.assign(quote_signal=99.0)
    np.testing.assert_array_equal(model.predict(clean(target, index, 31_000)),
                                  model.predict(clean(changed, index, 31_000)))


def test_unseen_cities_get_sensible_rates(fitted):
    model, target, index = fitted
    new = target[~target["pickup"].isin(model.cities) | ~target["delivery"].isin(model.cities)]
    assert len(new) > 1_000
    per_mile = model.predict(clean(new, index, 31_000)) / new["distance"]
    assert per_mile.between(1.3, 4.5).all()


def test_corrupted_labels_do_not_move_predictions(fitted):
    model, target, index = fitted
    train = load("train_test.csv")
    rate = train["posted_rate"].copy()
    bad = np.random.default_rng(0).choice(len(rate), 300, replace=False)
    rate.iloc[bad] *= 4
    other = StructuredRateModel().fit(clean(train, index, 31_000), rate)
    X = clean(target, index, 31_000)
    assert np.abs(other.predict(X) / model.predict(X) - 1).mean() < 0.005


def test_submission_matches_template():
    out = pd.read_csv("validation_predictions.csv")
    template = pd.read_csv("data/validation_predictions_template.csv")
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert out["load_id"].equals(template["load_id"])
    assert (out["predicted_rate"] > 0).all()
