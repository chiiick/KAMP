"""비교용 AI 모델: 지난주 전력 대비 잔차를 학습하는 LightGBM (예측거리 1~24시간 공용).

입력 특징은 모두 예측 원점 또는 그 이전 관측과 미래에 이미 알려진 달력 정보다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

SEED = 42
HORIZON = 24
SAME_HOUR = ["power", "production", "temperature", "workers"]
FEATURES = [
    "horizon_hours", "target_hour", "target_weekday", "target_weekend",
    "target_hour_sin", "target_hour_cos", "target_weekday_sin", "target_weekday_cos",
    "prev_week_power", "prev_day_power", "prev_week_production", "prev_day_production",
    "origin_power", "origin_production", "origin_workers", "recent_week_residual12",
    "week_gap_now", "week_gap_mean6", "week_gap_mean24", "week_gap_std12",
    "prod_gap_now", "prod_gap_mean12", "power_mean6", "prod_active12",
    "power_rolling_mean24", "power_rolling_std24", "origin_power_change", "origin_production_change",
]


def origin_history(grid: pd.DataFrame) -> pd.DataFrame:
    """각 시각을 원점으로 했을 때 알 수 있는 과거 요약값 (모든 창은 과거 방향)."""
    power, production = grid["power"], grid["production"]
    h = pd.DataFrame(index=grid.index)
    h["origin_power"], h["origin_production"], h["origin_workers"] = power, production, grid["workers"]
    h["origin_power_change"] = power - power.shift(1)
    h["origin_production_change"] = production - production.shift(1)
    h["power_rolling_mean24"] = power.rolling(24, min_periods=6).mean()
    h["power_rolling_std24"] = power.rolling(24, min_periods=6).std()
    h["power_mean6"] = power.rolling(6, min_periods=3).mean()
    week_gap = power - power.shift(168)
    prod_gap = production - production.shift(168)
    h["recent_week_residual12"] = week_gap.rolling(12, min_periods=4).mean()
    h["week_gap_now"] = week_gap
    h["week_gap_mean6"] = week_gap.rolling(6, min_periods=3).mean()
    h["week_gap_mean24"] = week_gap.rolling(24, min_periods=6).mean()
    h["week_gap_std12"] = week_gap.rolling(12, min_periods=4).std()
    h["prod_gap_now"] = prod_gap
    h["prod_gap_mean12"] = prod_gap.rolling(12, min_periods=4).mean()
    h["prod_active12"] = production.gt(0).astype(float).rolling(12, min_periods=4).mean()
    return h


def feature_frame(grid: pd.DataFrame, history: pd.DataFrame, origins: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    targets = origins + pd.Timedelta(hours=horizon)
    f = history.reindex(origins).reset_index(drop=True)
    f["horizon_hours"] = horizon
    f["target_hour"], f["target_weekday"] = targets.hour, targets.dayofweek
    f["target_weekend"] = (targets.dayofweek >= 5).astype(int)
    f["target_hour_sin"] = np.sin(2 * np.pi * targets.hour / 24)
    f["target_hour_cos"] = np.cos(2 * np.pi * targets.hour / 24)
    f["target_weekday_sin"] = np.sin(2 * np.pi * targets.dayofweek / 7)
    f["target_weekday_cos"] = np.cos(2 * np.pi * targets.dayofweek / 7)
    for label, back in (("prev_day", 24), ("prev_week", 168)):
        reference = targets - pd.Timedelta(hours=back)
        if (reference > origins).any():
            raise AssertionError("미래 관측이 특징에 포함되었습니다")
        for col in SAME_HOUR:
            f[f"{label}_{col}"] = grid[col].reindex(reference).to_numpy()
    return f


def training_set(grid: pd.DataFrame, history: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, np.ndarray]:
    """정답 시각이 cutoff 이하인 모든 (원점, 1~24시간) 행."""
    first = grid.index.min() + pd.Timedelta(days=7)
    origins = grid.index[(grid.index >= first) & (grid.index <= cutoff) & grid["power"].notna()]
    xs, ys = [], []
    for horizon in range(1, HORIZON + 1):
        targets = origins + pd.Timedelta(hours=horizon)
        y = grid["power"].reindex(targets).to_numpy()
        keep = np.isfinite(y) & (targets <= cutoff)
        xs.append(feature_frame(grid, history, origins[keep], horizon))
        ys.append(y[keep])
    return pd.concat(xs, ignore_index=True), np.concatenate(ys)


class ResidualLightGBM:
    def __init__(self, cutoff: pd.Timestamp):
        self.cutoff = pd.Timestamp(cutoff)
        self.model = LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.04,
                                   num_leaves=31, max_depth=5, min_child_samples=100, reg_lambda=20,
                                   random_state=SEED, n_jobs=2, verbosity=-1)

    def fit(self, grid: pd.DataFrame) -> "ResidualLightGBM":
        fit_grid = grid.loc[:self.cutoff]
        self.history = origin_history(fit_grid)
        X, y = training_set(fit_grid, self.history, self.cutoff)
        usable = X["prev_week_power"].notna().to_numpy()
        self.median = float(np.median(y))
        self.model.fit(X.loc[usable, FEATURES], y[usable] - X.loc[usable, "prev_week_power"].to_numpy())
        self.training_rows = int(usable.sum())
        return self

    def predict(self, grid: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
        origin = pd.Timestamp(origin)
        if origin < self.cutoff:
            raise ValueError("학습 종료 이전 원점은 예측하지 않습니다")
        observed = grid.loc[:origin]
        if pd.isna(observed['power'].get(origin)):
            raise ValueError(f"예측 원점 {origin}에 전력 관측이 없습니다")
        # fit 뒤에 들어온 새 관측을 반영한다. fit 당시 캐시에는 이 원점이 없을 수 있다.
        current_history = origin_history(observed)
        X = pd.concat([feature_frame(observed, current_history, pd.DatetimeIndex([origin]), h)
                       for h in range(1, HORIZON + 1)], ignore_index=True)
        base = X["prev_week_power"].fillna(X["prev_day_power"]).fillna(X["power_rolling_mean24"]).fillna(self.median)
        residual = np.where(X["prev_week_power"].notna(), self.model.predict(X[FEATURES]), 0.0)
        return np.maximum(base.to_numpy() + residual, 0.0)
