"""Loading, cleaning and feature preparation shared by training and inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per calendar day (an input feature, never the target)."""
    rows = pd.concat([f[["date", "market_index"]] for f in frames])
    return rows.groupby("date")["market_index"].mean()


def clean(df: pd.DataFrame, daily_index: pd.Series, weight_fill: float) -> pd.DataFrame:
    """Fix input-quality problems. No row is dropped, so it is safe at inference.

    * negative weights are sign errors: their magnitudes behave like normal weights
    * missing weights take the training median
    * missing market_index takes the average seen on other loads that day
    """
    out = df.copy()
    out["weight"] = out["weight"].abs().fillna(weight_fill)
    out["market_index"] = out["market_index"].fillna(out["date"].map(daily_index))
    if out["market_index"].isna().any():
        raise ValueError("market_index is unavailable for some dates")
    quarter_end = out["date"].dt.to_period("Q").dt.end_time.dt.normalize()
    out["days_to_quarter_end"] = (quarter_end - out["date"]).dt.days
    return out


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = [
        f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for f in frames
        for side in ("pickup", "delivery")
    ]
    return pd.concat(parts).drop_duplicates("city").set_index("city")
