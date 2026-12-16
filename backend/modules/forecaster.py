# Forecasting: add up (or average) a column per day / week / month / ...,
# then predict the next periods.
#
# Several simple methods are tried on the most recent periods (held back),
# and the one that predicted them best is used:
#   last value, seasonal last value (same period last week / year),
#   average of recent periods, a straight trend line, and exponential
#   smoothing (Holt-Winters: level + damped trend + seasonality).
# The range around the forecast comes from the size of the errors on the
# held-back periods, so it widens the further ahead it looks.
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PERIODS = {"Day": "D", "Week": "W-MON", "Month": "MS", "Quarter": "QS", "Year": "YS"}
SEASON = {"Day": 7, "Week": 52, "Month": 12, "Quarter": 4, "Year": None}
SEASON_NAME = {"Day": "weekly", "Week": "yearly", "Month": "yearly", "Quarter": "yearly"}
DEFAULT_HORIZON = {"Day": 30, "Week": 12, "Month": 12, "Quarter": 8, "Year": 5}
MAX_HORIZON = {"Day": 365, "Week": 104, "Month": 60, "Quarter": 20, "Year": 10}
MIN_PERIODS = 8
MAX_PERIODS = 5000  # longer histories keep the most recent periods
ROW_COUNT = "Number of rows"
Z80 = 1.2816  # 80% range of a normal distribution
YEAR_WORDS = re.compile(r"(^|[^a-z])(year|yr|fy)([^a-z]|$)")


AMOUNT_WORDS = re.compile(r"(?<![a-z])(sales|revenue|amount|total|units|quantity|qty|cost|profit|spend|income|volume|"
                          r"passengers|orders|visits|views|clicks|count|value|price|fare|demand)(?:s|ing)?(?![a-z])")
LEVEL_WORDS = re.compile(r"(?<![a-z])(price|rate|temp|age|score|ratio|percent|pct|avg|average|mean|expectancy|index|level|"
                         r"rating|speed|close|open|high|low)(?![a-z])")


def default_value(df, numeric):
    """The column a forecast most likely wants (an amount), or ROW_COUNT."""
    for col in numeric:
        if AMOUNT_WORDS.search(str(col).lower()):
            return col
    return ROW_COUNT


def default_how(col):
    """Average for levels (prices, rates, temperatures), else Sum."""
    return "Average" if col != ROW_COUNT and LEVEL_WORDS.search(str(col).lower()) else "Sum"


class ForecastError(ValueError):
    pass


@dataclass
class Forecast:
    history: pd.Series  # value per period (DatetimeIndex)
    forecast: pd.DataFrame  # Date, Forecast, Low, High
    method: str
    period: str
    errors: pd.DataFrame  # Method, Average error, Error % (on the held-back periods), best first
    test: pd.DataFrame  # Date, Actual, Predicted: the best method on the held-back periods
    value_name: str
    notes: list = field(default_factory=list)
    nonnegative: bool = True


# ── Columns ──────────────────────────────────────────────────────────────────
def _looks_like_dates(values):
    sample = values.dropna().astype(str).head(200)
    if len(sample) < 5 or not sample.str.contains(r"\d").all():
        return False
    if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2}|\d{4}-\d{2}").mean() > 0.9:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9


def _is_year(df, col):
    s = df[col]
    if not pd.api.types.is_integer_dtype(s) or not YEAR_WORDS.search(str(col).lower()):
        return False
    values = s.dropna()
    return len(values) > 0 and values.between(1800, 2200).all() and values.nunique() >= 3


def date_columns(df):
    """Columns that hold dates: datetimes, text that reads as dates, or years."""
    out = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            out.append(col)
        elif s.dtype == object and _looks_like_dates(s):
            out.append(col)
        elif _is_year(df, col):
            out.append(col)
    return out


def as_dates(df, col):
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
    if pd.api.types.is_integer_dtype(s):
        return pd.to_datetime(s.astype("Int64").astype(str).where(s.notna()), format="%Y", errors="coerce")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def _usual_range(dates):
    """The dates without stray far-off ones (typos such as 1900 or 2099): the
    middle 99% when the full range is over three times as long."""
    dates = dates.dropna()
    if len(dates) < 50:
        return dates, 0
    low, high = dates.quantile(0.005), dates.quantile(0.995)
    if (dates.max() - dates.min()) <= 3 * (high - low):
        return dates, 0
    inside = dates.between(low, high)
    return dates[inside], int((~inside).sum())


PERIOD_DAYS = {"Day": 1, "Week": 7, "Month": 30.4, "Quarter": 91.3, "Year": 365.25}


def periods_for(dates):
    """The periods that suit these dates: not shorter than the usual gap
    between them (yearly data can't be split into months)."""
    unique = pd.Series(_usual_range(dates)[0].unique()).sort_values()
    if len(unique) < 2:
        return list(PERIODS)
    step = unique.diff().median() / pd.Timedelta(days=1)
    return [p for p, days in PERIOD_DAYS.items() if days >= 0.8 * step] or ["Year"]


def suggest_period(dates):
    """The period with a readable number of points and at least MIN_PERIODS of them."""
    allowed = periods_for(dates)
    dates, _ = _usual_range(dates)
    if dates.empty:
        return "Month"
    days = (dates.max() - dates.min()).days
    for period, span in (("Day", 120), ("Week", 2 * 365), ("Month", 40 * 365), ("Quarter", 100 * 365)):
        if days <= span and period in allowed:
            return period
    return allowed[0] if allowed[0] != "Day" or days <= 120 else "Year"


# ── Series ───────────────────────────────────────────────────────────────────
def series(df, date_col, value_col=ROW_COUNT, how="Sum", period="Month"):
    """The value per period, and notes about what was dropped."""
    dates = as_dates(df, date_col)
    allowed = periods_for(dates)
    if period not in allowed:
        raise ForecastError(f"the dates are further apart than a {period.lower()}: choose "
                            f"{' or '.join(p.lower() for p in allowed)}.")
    keep = dates.notna()
    notes = []
    if (~keep).sum():
        notes.append(f"{int((~keep).sum()):,} rows without a readable date were left out.")
    if value_col == ROW_COUNT:
        values = pd.Series(1.0, index=df.index)
        how = "Sum"
    else:
        values = pd.to_numeric(df[value_col], errors="coerce")
    usual, stray = _usual_range(dates[keep])
    if stray:
        keep &= dates.index.isin(usual.index)
        notes.append(f"{stray:,} rows with dates far from the rest (from {dates[~dates.index.isin(usual.index)].min():%Y} "
                     f"or {dates[~dates.index.isin(usual.index)].max():%Y}) were left out.")
    frame = pd.DataFrame({"date": dates[keep], "value": values[keep]})
    if frame.empty:
        raise ForecastError("no rows have a date.")
    grouped = frame.set_index("date")["value"].resample(PERIODS[period], label="left", closed="left")
    counts = grouped.count() if value_col != ROW_COUNT else grouped.size()
    if how == "Sum":
        out = grouped.sum(min_count=0)
        out = out.where(counts > 0, 0.0) if value_col == ROW_COUNT else out
    else:
        out = grouped.mean()
    # a first or last period the dates only partly cover (e.g. this month, not over yet)
    if how == "Sum" and len(out) > MIN_PERIODS + 2:
        first, last = _partly_covered(frame["date"], out.index, period)
        if last:
            out = out.iloc[:-1]
            notes.append(f"The last {period.lower()} isn't fully in the data (probably not over yet), so it was left out.")
        if first:
            out = out.iloc[1:]
            notes.append(f"The first {period.lower()} is only partly in the data, so it was left out.")
    if how != "Sum" and out.isna().any():
        out = out.interpolate(limit_direction="both")
    out = out.fillna(0.0).astype(float)
    if len(out) > MAX_PERIODS:
        out = out.iloc[-MAX_PERIODS:]
        notes.append(f"Only the latest {MAX_PERIODS:,} periods were used.")
    return out, notes


def _partly_covered(dates, starts, period):
    """(first, last): whether the dates cover less than 80% of the first or
    last period. Data with a step as long as the period (a date per month for
    months, years for years) always covers its periods."""
    unique = pd.Series(dates.unique()).sort_values()
    step = unique.diff().median() if len(unique) > 1 else pd.Timedelta(days=1)
    offset = pd.tseries.frequencies.to_offset(PERIODS[period])
    length = (starts[-1] + offset) - starts[-1]
    if step >= 0.9 * length:
        return False, False
    last = (unique.iloc[-1] + step - starts[-1]) / length < 0.8
    first_end = starts[0] + offset
    first = (first_end - unique.iloc[0]) / ((first_end - starts[0]) or length) < 0.8
    return bool(first), bool(last)


# ── Methods ──────────────────────────────────────────────────────────────────
def _naive(y, h, m):
    return np.repeat(y[-1], h)


def _seasonal_naive(y, h, m):
    last = y[-m:]
    return np.array([last[i % m] for i in range(h)])


def _mean(y, h, m):
    window = y[-min(len(y), m or 6, 12):]
    return np.repeat(window.mean(), h)


def _trend(y, h, m):
    window = y[-min(len(y), 4 * (m or 6)):]
    t = np.arange(len(window))
    slope, intercept = np.polyfit(t, window, 1)
    return intercept + slope * np.arange(len(window), len(window) + h)


def _smoothing(y, h, m):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    seasonal = "add" if m and len(y) >= 2 * m + 2 else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=seasonal,
                                     seasonal_periods=m if seasonal else None,
                                     initialization_method="estimated").fit()
    out = np.asarray(model.forecast(h), dtype=float)
    if not np.isfinite(out).all():
        raise ForecastError("smoothing failed")
    return out


def methods(period, n):
    """The methods that suit a series of n periods: name -> function."""
    m = SEASON[period]
    found = {"Last value": _naive, "Recent average": _mean, "Trend line": _trend}
    if m and n >= m + MIN_PERIODS // 2:
        found[f"Same {_season_unit(period)} last {'week' if period == 'Day' else 'year'}"] = _seasonal_naive
    found["Exponential smoothing"] = _smoothing
    return found


def _season_unit(period):
    return {"Day": "day", "Week": "week", "Month": "month", "Quarter": "quarter"}[period]


# ── Forecast ─────────────────────────────────────────────────────────────────
def forecast(history, period, horizon, value_name=""):
    """Try the methods on the last periods, then forecast `horizon` periods with the best."""
    y = history.to_numpy(dtype=float)
    n = len(y)
    if n < MIN_PERIODS:
        raise ForecastError(f"need at least {MIN_PERIODS} {period.lower()}s of data; there are {n}. "
                            "Try a shorter period.")
    m = SEASON[period]
    test_n = int(min(max(horizon, 1), max(2, n // 4), m or 12))
    train, test = y[:-test_n], y[-test_n:]
    rows, predictions = [], {}
    for name, fn in methods(period, n).items():
        if fn is _seasonal_naive and len(train) < m:
            continue
        try:
            pred = fn(train, test_n, m)
        except Exception:
            continue
        mae = float(np.mean(np.abs(pred - test)))
        scale = float(np.mean(np.abs(test))) or np.nan
        rows.append({"Method": name, "Average error": mae, "Error %": mae / scale * 100 if scale else np.nan,
                     "rmse": float(np.sqrt(np.mean((pred - test) ** 2)))})
        predictions[name] = pred
    if not rows:
        raise ForecastError("no method could be fitted to this data.")
    errors = pd.DataFrame(rows).sort_values("Average error", kind="stable").reset_index(drop=True)
    best = errors.iloc[0]
    fn = methods(period, n)[best["Method"]]
    try:
        future = fn(y, horizon, m)
    except Exception:
        best = errors.iloc[1] if len(errors) > 1 else best
        future = methods(period, n)[best["Method"]](y, horizon, m)
    step = pd.tseries.frequencies.to_offset(PERIODS[period])
    dates = pd.date_range(history.index[-1] + step, periods=horizon, freq=PERIODS[period])
    # the range: the held-back errors, growing with the distance ahead
    sigma = max(float(best["rmse"]), 1e-12)
    mean_step = (test_n + 1) / 2
    spread = Z80 * sigma * np.sqrt(np.arange(1, horizon + 1) / mean_step)
    nonnegative = bool((y >= 0).all())
    low, high = future - spread, future + spread
    if nonnegative:
        future, low = np.maximum(future, 0), np.maximum(low, 0)
    table = pd.DataFrame({"Date": dates, "Forecast": future, "Low": low, "High": high})
    test_frame = pd.DataFrame({"Date": history.index[-test_n:], "Actual": test,
                               "Predicted": predictions[best["Method"]]})
    return Forecast(history=history, forecast=table, method=str(best["Method"]), period=period,
                    errors=errors.drop(columns="rmse"), test=test_frame, value_name=value_name,
                    nonnegative=nonnegative)


# ── Words ────────────────────────────────────────────────────────────────────
def _fmt(value):
    a = abs(value)
    if a >= 1e9:
        return f"{value / 1e9:,.2f} billion"
    if a >= 1e6:
        return f"{value / 1e6:,.2f} million"
    if a >= 100:
        return f"{value:,.0f}"
    return f"{value:,.3g}"


def summary(result, how="Sum"):
    """A few sentences about the forecast, in plain English."""
    unit = result.period.lower()
    h = len(result.forecast)
    name = result.value_name
    future = result.forecast["Forecast"]
    recent = result.history.iloc[-h:] if len(result.history) >= h else result.history
    plural = f"{h} {unit}s" if h != 1 else f"{unit}"
    if how == "Sum":
        text = (f"**{name}** is expected to total about **{_fmt(future.sum())}** over the next {plural} "
                f"(about {_fmt(future.mean())} per {unit})")
    else:
        text = f"**{name}** is expected to average about **{_fmt(future.mean())}** per {unit} over the next {plural}"
    base = recent.mean()
    if base and np.isfinite(base):
        change = (future.mean() - base) / abs(base) * 100
        if abs(change) < 2:
            text += f", about the same as the last {plural}."
        else:
            text += f", {abs(change):.0f}% {'more' if change > 0 else 'less'} than the last {plural}."
    else:
        text += "."
    errors = result.errors
    best = errors.iloc[0]
    sentence = (f" Method: **{result.method.lower()}**, chosen because it predicted the last "
                f"{len(result.test)} {unit}{'s' * (len(result.test) != 1)} best")
    if pd.notna(best["Error %"]):
        sentence += (" (almost exactly right" if best["Error %"] < 0.5 else
                     f" (off by {best['Error %']:.0f}% on average")
        naive = errors[errors["Method"] == "Last value"]
        if result.method != "Last value" and len(naive) and naive.iloc[0]["Average error"] > 0:
            gain = 1 - best["Average error"] / naive.iloc[0]["Average error"]
            if gain > 0.05:
                sentence += f", {gain:.0%} better than repeating the last value"
        sentence += ")"
    text += sentence + "."
    if pd.notna(best["Error %"]) and best["Error %"] > 40:
        text += " This series is hard to predict, so treat the forecast as a rough guide."
    first = result.forecast.iloc[0]
    text += (f" The shaded range shows where 8 in 10 values should fall: next {unit} between "
             f"{_fmt(first['Low'])} and {_fmt(first['High'])}.")
    return text
