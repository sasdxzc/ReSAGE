from typing import List

import numpy as np
import pandas as pd


class TimeFeature:
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        raise NotImplementedError


class SecondOfMinute(TimeFeature):
    def __call__(self, index):
        return index.second / 59.0 - 0.5


class MinuteOfHour(TimeFeature):
    def __call__(self, index):
        return index.minute / 59.0 - 0.5


class HourOfDay(TimeFeature):
    def __call__(self, index):
        return index.hour / 23.0 - 0.5


class DayOfWeek(TimeFeature):
    def __call__(self, index):
        return index.dayofweek / 6.0 - 0.5


class DayOfMonth(TimeFeature):
    def __call__(self, index):
        return (index.day - 1) / 30.0 - 0.5


class DayOfYear(TimeFeature):
    def __call__(self, index):
        return (index.dayofyear - 1) / 365.0 - 0.5


class MonthOfYear(TimeFeature):
    def __call__(self, index):
        return (index.month - 1) / 11.0 - 0.5


class WeekOfYear(TimeFeature):
    def __call__(self, index):
        week = index.isocalendar().week.astype(np.float64)
        return (week - 1) / 52.0 - 0.5


def time_features_from_frequency_str(freq_str: str) -> List[TimeFeature]:
    offset = pd.tseries.frequencies.to_offset(freq_str)
    feature_map = {
        pd.offsets.YearEnd: [],
        pd.offsets.QuarterEnd: [MonthOfYear],
        pd.offsets.MonthEnd: [MonthOfYear],
        pd.offsets.Week: [DayOfMonth, WeekOfYear],
        pd.offsets.Day: [DayOfWeek, DayOfMonth, DayOfYear],
        pd.offsets.BusinessDay: [DayOfWeek, DayOfMonth, DayOfYear],
        pd.offsets.Hour: [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
        pd.offsets.Minute: [
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
        pd.offsets.Second: [
            SecondOfMinute,
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
    }
    for offset_type, feature_classes in feature_map.items():
        if isinstance(offset, offset_type):
            return [feature_class() for feature_class in feature_classes]
    raise RuntimeError("Unsupported frequency: {}".format(freq_str))


def time_features(dates, freq="h"):
    index = pd.DatetimeIndex(dates)
    features = time_features_from_frequency_str(freq)
    return np.vstack([feature(index) for feature in features])
