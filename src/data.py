"""원자료 적재, 시간 격자 구성, 데이터 진단."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "okm_augumented_2021.csv"

RENAME = {
    "날짜": "date", "시간": "hour", "15분": "q15", "30분": "q30", "45분": "q45", "60분": "q60",
    "평균": "power", "생산량": "production", "기온": "temperature", "풍속": "wind", "습도": "humidity",
    "강수량": "rain", "전기요금(계절)": "tariff", "day": "day_code", "d": "day_of_month_code",
    "m": "month_code", "공장인원": "workers", "인건비": "labor_cost",
}
QUARTERS = ["q15", "q30", "q45", "q60"]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_grid(path: Path = DEFAULT_DATA) -> tuple[pd.DataFrame, dict]:
    """CSV를 1시간 간격 시계열로 만든다.

    시간 값이 0~23 정수가 아닌 행(7월 13·15일 48행)은 제외하고, 같은 시각이
    중복되면 첫 행을 쓴다. 비어 있는 시각은 결측으로 남겨 임의로 채우지 않는다.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig")
    missing = sorted(set(RENAME) - set(raw.columns))
    if missing:
        raise ValueError(f"필수 열 누락: {missing}")
    raw = raw.rename(columns=RENAME)
    original_nulls = raw.isna().sum().astype(int).to_dict()
    for col in RENAME.values():
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    dates = pd.to_datetime(raw["date"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    hours_ok = raw["hour"].between(0, 23) & raw["hour"].mod(1).eq(0)
    valid_mask = dates.notna() & hours_ok
    invalid = raw.loc[~valid_mask, ["date", "hour"]]
    valid = raw.loc[valid_mask].copy()
    valid["timestamp"] = dates.loc[valid_mask] + pd.to_timedelta(valid["hour"], unit="h")
    duplicate_timestamps = int(valid["timestamp"].duplicated().sum())
    valid = valid.sort_values("timestamp").drop_duplicates("timestamp", keep="first")
    index = pd.date_range(valid["timestamp"].min(), valid["timestamp"].max(), freq="h", name="timestamp")
    grid = valid.set_index("timestamp").reindex(index)
    grid["quarter_peak"] = grid[QUARTERS].max(axis=1)

    quarter_gap = (valid["power"] - valid[QUARTERS].mean(axis=1)).abs()
    power = grid["power"].dropna()
    q1, q3 = power.quantile([.25, .75])
    diagnostics = {
        "source_file": Path(path).name,
        "source_sha256": sha256(path),
        "rows_raw": len(raw),
        "columns_raw": len(raw.columns),
        "rows_valid_time": len(valid),
        "period": [str(index.min()), str(index.max())],
        "invalid_time_rows": len(invalid),
        "invalid_time_rows_by_date": {str(k): int(v) for k, v in invalid["date"].value_counts().sort_index().items()},
        "invalid_time_hour_values": sorted(float(v) for v in invalid["hour"].dropna().unique())[:20],
        "duplicate_full_rows": int(raw.duplicated().sum()),
        "duplicate_valid_timestamps": duplicate_timestamps,
        "missing_hour_slots_after_cleaning": int(grid["power"].isna().sum()),
        "missing_values_raw": original_nulls,
        "production_zero_fraction": float(valid["production"].eq(0).mean()),
        "power_mean_vs_quarter_mean_max_abs_gap": float(quarter_gap.max()),
        "power_iqr_outlier_hours_above_q3_plus_1_5iqr": int(power.gt(q3 + 1.5 * (q3 - q1)).sum()),
        "calendar_code_match_rate": {
            "day(=weekday+1)": float((valid["day_code"] == valid["timestamp"].dt.dayofweek + 1).mean()),
            "d(=day of month)": float((valid["day_of_month_code"] == valid["timestamp"].dt.day).mean()),
            "m(=month)": float((valid["month_code"] == valid["timestamp"].dt.month).mean()),
        },
    }
    return grid, diagnostics


def column_profile(grid: pd.DataFrame) -> pd.DataFrame:
    """변수별 결측·분포 요약."""
    rows = []
    for col in [c for c in RENAME.values() if c not in ("date", "hour")]:
        s = grid[col]
        rows.append(dict(variable=col, missing_hours=int(s.isna().sum()), mean=s.mean(), std=s.std(),
                         min=s.min(), q50=s.median(), q95=s.quantile(.95), max=s.max(),
                         zero_fraction=float(s.eq(0).mean())))
    return pd.DataFrame(rows)


def daily_frame(grid: pd.DataFrame) -> pd.DataFrame:
    """일별 관측 수·생산 합계·최대전력 (사후 분석용)."""
    g = grid[["power", "production"]].groupby(grid.index.normalize())
    return pd.DataFrame({
        "hours": g["power"].count(),
        "production_sum": g["production"].sum(min_count=1),
        "production_hours": g["production"].apply(lambda s: int(s.gt(0).sum())),
        "power_max": g["power"].max(),
    })
