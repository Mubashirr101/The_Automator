# Row filters: keep the rows that match conditions on columns.
#
# A filter is a dict (JSON-safe apart from dates):
#   {"column": c, "kind": "range", "low": 10, "high": 200}        numbers
#   {"column": c, "kind": "dates", "start": date, "end": date}    dates
#   {"column": c, "kind": "values", "values": [...]}              categories
#   {"column": c, "kind": "contains", "text": "abc"}              free text
# Filters on different columns are combined with AND.
import datetime as dt
import hashlib

import numpy as np
import pandas as pd

EMPTY = "(empty)"  # stands for a missing value in a "values" filter
MAX_CHOICES = 500  # text columns with more distinct values get a "contains" filter
FEW_NUMBERS = 12  # numeric columns with this few distinct values are filtered like categories


def _text_dates(series):
    """Whether a text column holds dates (e.g. "2024-03-01 10:15")."""
    from modules.forecaster import _looks_like_dates

    return series.dtype == object and _looks_like_dates(series)


def as_dates(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", format="mixed")


def kind_of(series):
    """Which filter suits a column."""
    if pd.api.types.is_bool_dtype(series):
        return "values"
    if pd.api.types.is_datetime64_any_dtype(series) or _text_dates(series):
        return "dates"
    if pd.api.types.is_numeric_dtype(series):
        return "values" if series.nunique() <= FEW_NUMBERS else "range"
    return "values" if series.nunique() <= MAX_CHOICES else "contains"


def choices(series):
    """The values a "values" filter offers, most common first (EMPTY last)."""
    counts = series.value_counts(dropna=True)
    values = [v.item() if hasattr(v, "item") else v for v in counts.index[:MAX_CHOICES]]
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        values = sorted(values)
    if series.isna().any():
        values.append(EMPTY)
    return values


def bounds(series):
    """(low, high) of a range or dates filter, or None when there's no range."""
    if series.dtype == object:
        series = as_dates(series)
    values = series.dropna()
    if values.empty:
        return None
    low, high = values.min(), values.max()
    if pd.api.types.is_datetime64_any_dtype(series):
        low, high = low.date(), high.date()
    elif pd.api.types.is_integer_dtype(series):
        low, high = int(low), int(high)
    else:
        low, high = float(low), float(high)
    return None if low == high else (low, high)


def _mask(df, spec):
    s = df[spec["column"]]
    kind = spec["kind"]
    if kind == "range":
        return s.between(spec["low"], spec["high"])
    if kind == "dates":
        s = as_dates(s)
        start = pd.Timestamp(spec["start"])
        end = pd.Timestamp(spec["end"]) + pd.Timedelta(days=1)  # the end day is included
        if getattr(s.dt, "tz", None) is not None:
            start, end = start.tz_localize(s.dt.tz), end.tz_localize(s.dt.tz)
        return (s >= start) & (s < end)
    if kind == "values":
        values = list(spec["values"])
        mask = s.isin([v for v in values if v != EMPTY])
        if EMPTY in values:
            mask |= s.isna()
        return mask
    if kind == "contains":
        return s.astype("string").str.contains(spec["text"], case=False, regex=False, na=False).astype(bool)
    raise ValueError(f"unknown filter kind {kind!r}")


def active(spec):
    """False for a filter that keeps everything (nothing chosen yet)."""
    if spec["kind"] == "values":
        return bool(spec.get("values"))
    if spec["kind"] == "contains":
        return bool(str(spec.get("text", "")).strip())
    return True


def apply(df, specs):
    """The rows of df that match every filter (on columns df has)."""
    mask = np.ones(len(df), dtype=bool)
    for spec in specs:
        if spec["column"] in df.columns and active(spec):
            mask &= _mask(df, spec).to_numpy(dtype=bool)
    if mask.all():
        return df
    return df[mask].reset_index(drop=True)


def _fmt(value):
    if isinstance(value, float):
        return f"{value:,.4g}"
    if isinstance(value, (dt.date, pd.Timestamp)):
        return value.strftime("%Y-%m-%d")
    return str(value)


def describe(spec):
    """A filter in words, e.g. "Region is North or South"."""
    col, kind = spec["column"], spec["kind"]
    if kind == "range":
        return f"{col} from {_fmt(spec['low'])} to {_fmt(spec['high'])}"
    if kind == "dates":
        return f"{col} from {_fmt(spec['start'])} to {_fmt(spec['end'])}"
    if kind == "values":
        values = [_fmt(v) for v in spec["values"]]
        shown = ", ".join(values[:3]) + (f" and {len(values) - 3} more" if len(values) > 3 else "")
        return f"{col} is {shown}" if len(values) > 1 else f"{col} is {values[0]}"
    return f'{col} contains "{spec["text"]}"'


def signature(specs):
    """A short string that changes when the filters change (for caching)."""
    if not specs:
        return ""
    text = repr([sorted((k, repr(v)) for k, v in spec.items()) for spec in specs])
    return hashlib.sha1(text.encode()).hexdigest()[:16]
