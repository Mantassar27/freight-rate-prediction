"""Structured log-rate model.

log(rate) = f(distance) + g(weight) + equipment + market index + trend
          + quarter-end ramp (by equipment) + smooth location surface
          + city effects + lane effects

A penalised linear model is used because the target period lies in the future:
the trend and the quarter-end ramp must extrapolate, which tree ensembles cannot do.
City and lane effects are shrunk, so an unseen city falls back to the smooth
location surface and an unseen lane falls back to zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2025-01-01")
OUTLIER_LOG_RESIDUAL = 0.5  # normal loads scatter by ~0.02; corrupted labels sit beyond 0.8
RAMP_DAYS = 31


class StructuredRateModel:
    def __init__(self, city_penalty=5.0, surface_penalty=1.0, lane_shrinkage=3.0, trim=True):
        self.city_penalty = city_penalty
        self.surface_penalty = surface_penalty
        self.lane_shrinkage = lane_shrinkage
        self.trim = trim

    # ---- features -----------------------------------------------------------
    def _surface(self, lat, lon):
        points = np.column_stack([lat, lon]) / [5.0, 12.0]
        squared = ((points[:, None, :] - self.knots[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-squared / 2)

    def _design(self, df):
        d = np.log(df["distance"].to_numpy(float) / 1000)
        w = (df["weight"].to_numpy(float) - 30_000) / 10_000
        flat = df["equipment"].eq("Flatbed").to_numpy(float)
        reef = df["equipment"].eq("Reefer").to_numpy(float)
        year = (df["date"] - EPOCH).dt.days.to_numpy(float) / 365
        ramp = np.clip(1 - df["days_to_quarter_end"].to_numpy(float) / RAMP_DAYS, 0, None)
        core = np.column_stack([
            np.ones(len(df)), d, d**2, d**3, w, w**2, w**3, flat, reef,
            df["market_index"].to_numpy(float) - 1, year, ramp, ramp * flat, ramp * reef,
        ])
        # Pickup and delivery effects are nearly identical, so they share parameters.
        surface = self._surface(df["pickup_lat"], df["pickup_lon"]) + self._surface(
            df["delivery_lat"], df["delivery_lon"])
        city = np.zeros((len(df), len(self.cities)))
        rows = np.arange(len(df))
        for side in ("pickup", "delivery"):
            code = self.cities.get_indexer(df[side])
            known = code >= 0
            city[rows[known], code[known]] += 1
        return np.column_stack([core, surface, city])

    # ---- fit / predict ------------------------------------------------------
    def fit(self, df: pd.DataFrame, rate) -> "StructuredRateModel":
        y = np.log(np.asarray(rate, float))
        self.cities = pd.Index(sorted(set(df["pickup"]) | set(df["delivery"])))
        lat, lon = np.meshgrid(np.linspace(26, 44, 5), np.linspace(-121, -70, 7))
        self.knots = np.column_stack([lat.ravel(), lon.ravel()]) / [5.0, 12.0]
        X = self._design(df)
        n_surface, n_city = len(self.knots), len(self.cities)
        n_core = X.shape[1] - n_surface - n_city
        penalty = np.r_[np.full(n_core, 1e-6), np.full(n_surface, self.surface_penalty),
                        np.full(n_city, self.city_penalty)]
        keep = np.ones(len(y), bool)
        for _ in range(6):
            A = X[keep]
            self.coef = np.linalg.solve(A.T @ A + np.diag(penalty), A.T @ y[keep])
            residual = y - X @ self.coef
            updated = np.abs(residual) < OUTLIER_LOG_RESIDUAL if self.trim else keep
            if (updated == keep).all():
                break
            keep = updated
        self.inlier = keep
        lanes = pd.Series(residual[keep]).groupby(self._lane(df)[keep]).agg(["sum", "size"])
        self.lane_effect = lanes["sum"] / (lanes["size"] + self.lane_shrinkage)
        return self

    @staticmethod
    def _lane(df):
        return (df["pickup"] + ">" + df["delivery"]).to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        lane = pd.Series(self._lane(df)).map(self.lane_effect).fillna(0).to_numpy()
        return np.exp(self._design(df) @ self.coef + lane)
