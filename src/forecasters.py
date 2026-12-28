"""다음날 24시간 전력 예측기.

모든 함수는 예측 원점(origin)까지 관측된 값만 읽는다. ``cutoff``는 부하 기준값
같은 고정 파라미터를 추정하는 학습 종료 시각이며 원점보다 늦을 수 없다.

최종모델 = 상태 투영식 → 안정 가동일 지난주 패턴 25% 반영 → 최근 실제 오차 보정
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 24
WEEK_WEIGHT = 0.25          # 안정 가동일에 지난주 곡선을 섞는 비율
LOW_RATIO = 0.3             # 정상 대비 부하 비율이 이보다 낮으면 '지속 저부하'
RESIDUAL_DECAY_HOURS = 12   # 원점 잔차가 예측거리에 따라 줄어드는 시간상수
ERROR_WEIGHT, ERROR_CLIP = 0.5, 8.0
ERROR_HOURS = slice(8, 20)  # 최근 오차 보정은 08~19시에만 적용


def target_hours(origin: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(origin) + pd.Timedelta(hours=1), periods=HORIZON, freq="h")


def fit_load_levels(train_power: pd.Series) -> dict:
    """학습 전력의 10~60백분위 구간에서 가장 큰 값 간격으로 대기/가동 부하를 나눈다."""
    values = np.sort(train_power.dropna().unique())
    if not len(values):
        raise ValueError("학습 전력 관측이 없습니다")
    lower, upper = float(train_power.quantile(.10)), float(train_power.quantile(.60))
    gaps = np.diff(values)
    eligible = (values[:-1] >= lower) & (values[:-1] <= upper)
    if eligible.any() and np.max(gaps[eligible]) > 0:
        locations = np.flatnonzero(eligible)
        chosen = int(locations[np.argmax(gaps[eligible])])
        threshold = float((values[chosen] + values[chosen + 1]) / 2)
        method = "largest_observed_gap_between_train_q10_q60"
    else:
        threshold = float(train_power.quantile(.25))
        method = "train_q25_fallback"
    idle = float(train_power.loc[train_power.le(threshold)].median())
    return {"low_threshold": threshold, "idle_reference": idle, "method": method}


def weekly_template(power: pd.Series, stamps: pd.DatetimeIndex, origins: pd.DatetimeIndex) -> pd.Series:
    """같은 요일·시각의 2~8주 전 전력 중앙값 (모두 원점 이전 관측)."""
    columns = []
    for weeks in range(2, 9):
        reference = stamps - pd.Timedelta(weeks=weeks)
        if (reference > origins).any():
            raise AssertionError("주간 템플릿에 미래 관측이 들어갔습니다")
        columns.append(pd.Series(power.reindex(reference).to_numpy()))
    return pd.concat(columns, axis=1).median(axis=1)


def _check(origin: pd.Timestamp, cutoff: pd.Timestamp, grid: pd.DataFrame) -> None:
    if cutoff > origin:
        raise ValueError("학습 종료 시각이 예측 원점보다 늦습니다")
    if pd.isna(grid["power"].get(origin)):
        raise ValueError(f"예측 원점 {origin}에 전력 관측이 없습니다")


# ---------------------------------------------------------------- 비교 모델
def weekly_baseline(grid: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    """베이스라인: 목표 시각의 1주 전 전력, 없으면 1일 전, 그래도 없으면 원점 전력."""
    origin = pd.Timestamp(origin)
    power = grid.loc[:origin, "power"]
    target = target_hours(origin)
    week = pd.Series(power.reindex(target - pd.Timedelta(days=7)).to_numpy())
    day = pd.Series(power.reindex(target - pd.Timedelta(days=1)).to_numpy())
    return week.fillna(day).fillna(power.loc[origin]).to_numpy(dtype=float)


def projected_power_state(grid: pd.DataFrame, origin: pd.Timestamp, cutoff: pd.Timestamp) -> np.ndarray:
    """수학적 상태 투영식.

    목표 시각의 정상 기대 전력(2~8주 전 동시각 중앙값)을 기준으로,
    - 원점이 지속 저부하(대기 경계 이하이고 정상 대비 부하 비율 < 0.3)이면
      대기전력 + 정상 초과부하 × 최근 부하 비율(EWM 반감기 1시간)
    - 그 외에는 정상 기대값 + 원점 잔차 × exp(-예측거리/12)
    """
    origin, cutoff = pd.Timestamp(origin), pd.Timestamp(cutoff)
    _check(origin, cutoff, grid)
    power = grid.loc[:origin, "power"]
    levels = fit_load_levels(power.loc[:cutoff])
    idle, threshold = levels["idle_reference"], levels["low_threshold"]

    normal = weekly_template(power, power.index, power.index)
    normal.index = power.index
    normal = normal.fillna(power.shift(168))
    informative = normal.gt(threshold) & power.notna()
    ratio = ((power - idle).clip(lower=0) / (normal - idle).clip(lower=0).where(informative)).clip(0, 3)

    target = target_hours(origin)
    expected = weekly_template(power, target, pd.DatetimeIndex([origin] * HORIZON))
    expected = expected.fillna(pd.Series(power.reindex(target - pd.Timedelta(days=7)).to_numpy()))
    expected = expected.fillna(pd.Series(power.reindex(target - pd.Timedelta(days=1)).to_numpy()))
    expected = expected.to_numpy(dtype=float)

    current_ratio = ratio.ffill().get(origin)
    if power.loc[origin] <= threshold and pd.notna(current_ratio) and current_ratio < LOW_RATIO:
        smoothed = ratio.ewm(halflife=1, adjust=False, ignore_na=True, min_periods=1).mean().ffill().get(origin)
        return idle + np.maximum(expected - idle, 0) * (smoothed if pd.notna(smoothed) else 1.0)
    residual = power.loc[origin] - normal.get(origin)
    decay = np.exp(-np.arange(1, HORIZON + 1) / RESIDUAL_DECAY_HOURS)
    return np.maximum(expected + (residual if pd.notna(residual) else 0.0) * decay, 0)


# ---------------------------------------------------------------- 최종모델 보정 단계
def _complete_active_day(grid: pd.DataFrame, day: pd.Timestamp, origin: pd.Timestamp) -> bool:
    records = grid.loc[day:min(origin, day + pd.Timedelta(hours=23)), ["power", "production"]]
    return len(records) == 24 and records.notna().all().all() and records.production.sum() > 0


def stable_week(grid: pd.DataFrame, origin: pd.Timestamp, values: np.ndarray) -> tuple[np.ndarray, bool]:
    """전날과 1주 전 같은 요일이 모두 생산한 날이면 지난주 곡선을 25% 섞는다."""
    origin = pd.Timestamp(origin)
    values = np.asarray(values, dtype=float)
    if origin.hour != 23:
        return values.copy(), False
    target_day = origin.normalize() + pd.Timedelta(days=1)
    for day in (target_day - pd.Timedelta(days=1), target_day - pd.Timedelta(days=7)):
        if not _complete_active_day(grid, day, origin):
            return values.copy(), False
    weekly = grid["power"].reindex(target_hours(origin) - pd.Timedelta(days=7)).to_numpy(dtype=float)
    return values + WEEK_WEIGHT * (weekly - values), True


def _stable_projection(grid, origin, cutoff):
    return stable_week(grid, origin, projected_power_state(grid, origin, cutoff))[0]


def recent_error(grid: pd.DataFrame, origin: pd.Timestamp, cutoff: pd.Timestamp,
                 values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """연속 가동 중인 화~금 목표일에 최근 3개 평일의 실제 예측오차 중앙값×0.5(±8)를 08~19시에 더한다.

    과거 예측은 그 날짜의 원점·학습종료 시각으로 다시 계산하므로 목표일 관측은 쓰지 않는다.
    학습 이력이 5개월 미만이면 적용하지 않는다.
    """
    origin, cutoff = pd.Timestamp(origin), pd.Timestamp(cutoff)
    values = np.asarray(values, dtype=float)
    target_day = origin.normalize() + pd.Timedelta(days=1)
    mature = grid.index.min().normalize() + pd.DateOffset(months=5) - pd.Timedelta(hours=1)
    if (origin.hour != 23 or cutoff < mature or target_day.dayofweek not in (1, 2, 3, 4)
            or not _complete_active_day(grid, target_day - pd.Timedelta(days=1), origin)):
        return values.copy(), []
    references = []
    for day in pd.date_range(target_day - pd.Timedelta(days=7), target_day - pd.Timedelta(days=1), freq="D"):
        prior_origin = day - pd.Timedelta(hours=1)
        prior_cutoff = min(cutoff, prior_origin)
        if (day.dayofweek > 4 or prior_cutoff < mature or not _complete_active_day(grid, day, origin)
                or pd.isna(grid["power"].get(prior_origin))):
            continue
        predicted = _stable_projection(grid, prior_origin, prior_cutoff)
        actual = grid.loc[day:day + pd.Timedelta(hours=23), "power"].to_numpy(dtype=float)
        if np.isfinite(predicted).all():
            references.append((day, actual - predicted))
    if len(references) < 3:
        return values.copy(), []
    selected = references[-3:]
    correction = np.clip(ERROR_WEIGHT * np.median([e for _, e in selected], axis=0), -ERROR_CLIP, ERROR_CLIP)
    result = values.copy()
    result[ERROR_HOURS] += correction[ERROR_HOURS]
    return result, [str(day.date()) for day, _ in selected]


def final_forecast(grid: pd.DataFrame, origin: pd.Timestamp, cutoff: pd.Timestamp) -> tuple[np.ndarray, dict]:
    """최종모델. 반환: (24시간 예측, 적용된 단계 정보)."""
    values = projected_power_state(grid, origin, cutoff)
    values, used_week = stable_week(grid, origin, values)
    values, references = recent_error(grid, origin, cutoff, values)
    return values, {"stable_week_applied": used_week, "recent_error_reference_dates": references}


def restart_profile(grid: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray | None:
    """3일 이상 완전 휴지 후 월요일이면, 과거 가동 월요일 곡선의 중앙값(조건부 시나리오).

    공장이 실제로 재가동할지는 CSV로 알 수 없으므로 기본 예측에는 쓰지 않고 참고 시나리오로만 제시한다.
    """
    origin = pd.Timestamp(origin)
    target_day = origin.normalize() + pd.Timedelta(days=1)
    if origin.hour != 23 or target_day.dayofweek != 0:
        return None
    observed = grid.loc[:origin, ["power", "production"]]
    daily = observed.groupby(observed.index.normalize()).agg(
        power_count=("power", "count"), production_count=("production", "count"),
        production_sum=("production", "sum"))
    complete = daily.power_count.eq(24) & daily.production_count.eq(24)
    for back in (1, 2, 3):
        prior = target_day - pd.Timedelta(days=back)
        if prior not in daily.index or not complete.loc[prior] or daily.at[prior, "production_sum"] != 0:
            return None
    mondays = daily.loc[complete & daily.production_sum.gt(0) & (daily.index < target_day)
                        & (daily.index.dayofweek == 0)].tail(8).index
    if len(mondays) < 3:
        return None
    return np.median([observed.loc[d:d + pd.Timedelta(hours=23), "power"].to_numpy(dtype=float)
                      for d in mondays], axis=0)
