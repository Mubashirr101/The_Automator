"""Plain-English findings about a table.

find(df) returns Insight objects, most interesting first: strong
relationships between numbers, categories whose numbers differ a lot,
trends over time, skewed or concentrated columns. Every finding comes from
a standard statistic (correlation, effect size, a fitted trend), which is
shown next to it, so the wording can be checked against the numbers.
"""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_ROWS = 200_000  # larger tables are sampled
MAX_NUMERIC = 30
MAX_CATEGORIES = 20  # categorical columns with more values aren't compared
MIN_GROUP = 5  # rows a category needs to be compared
STRONG_R = 0.5
MODERATE_R = 0.3
MIN_ETA2 = 0.06  # "medium" effect size: the category explains 6%+ of the variation
MAX_PER_KIND = 3


@dataclass
class Insight:
    kind: str  # relationship, group_difference, trend, skew, concentration, dominance, missing
    text: str  # Markdown, one or two sentences
    statistic: str  # the number behind it, e.g. "Pearson r = 0.62"
    strength: float  # for ranking: higher is more interesting
    columns: tuple = ()


# ── Helpers ──────────────────────────────────────────────────────────────────
def _fmt(value):
    """A number as people write it: 1,234 · 12.5 · 0.042."""
    if value is None or not np.isfinite(value):
        return "–"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 100:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:,.1f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def _name(col):
    return f"**{col}**"


def _is_id(series, col):
    name = str(col).lower()
    if name == "id" or re.search(r"(^|[_\s])id$", name):
        return True
    return series.nunique() == len(series) > 20 and (pd.api.types.is_integer_dtype(series) or series.dtype == object)


# coordinates and codes: numbers, but not quantities worth describing
NOT_QUANTITIES = {"lat", "latitude", "lon", "lng", "long", "longitude", "zip", "zipcode", "postcode",
                  "postal", "phone", "code"}


def _numeric_columns(df):
    cols = [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique() > 2 and not _is_id(df[c], c)
            and not set(re.split(r"[^a-z0-9]+", str(c).lower())) & NOT_QUANTITIES]
    # the most complete columns first
    return sorted(cols, key=lambda c: df[c].isna().mean())[:MAX_NUMERIC]


def _category_columns(df):
    """Text, yes/no and category columns with a few values (numbers are compared by correlation)."""
    out = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s) or _is_id(s, c):
            continue
        is_text = s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(s)
        if is_text and 2 <= s.nunique() <= MAX_CATEGORIES:
            out.append(c)
    return out


def _date_columns(df):
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].nunique() > 3]


def _percent(value):
    return f"{value:.0%}" if abs(value) >= 0.1 else f"{value:.1%}"


# ── Findings ─────────────────────────────────────────────────────────────────
def relationships(df, numeric):
    if len(numeric) < 2:
        return []
    corr = df[numeric].corr(method="pearson", min_periods=20)
    found = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1:]:
            r = corr.loc[a, b]
            if not np.isfinite(r) or abs(r) < MODERATE_R or abs(r) > 0.995:
                continue  # weak, or one is (almost) a copy of the other
            strength = "strong" if abs(r) >= STRONG_R else "moderate"
            text = (f"{_name(b)} tends to be {'higher' if r > 0 else 'lower'} when {_name(a)} is higher "
                    f"(a {strength} {'positive' if r > 0 else 'negative'} link).")
            found.append(Insight("relationship", text, f"Pearson r = {r:.2f}", abs(r), (a, b)))
    return sorted(found, key=lambda i: -i.strength)[:MAX_PER_KIND]


def group_differences(df, categories, numeric):
    found = []
    for cat in categories:
        groups = df[cat].astype("object").where(df[cat].notna())
        counts = groups.value_counts()
        keep = counts.index[counts >= MIN_GROUP]
        if len(keep) < 2:
            continue
        for num in numeric:
            if df[num].nunique() <= 10:
                continue  # a code or a count with few values: not an amount to average
            data = pd.DataFrame({"g": groups, "v": df[num]}).dropna()
            data = data[data["g"].isin(keep)]
            if len(data) < 20 or data["v"].std() == 0:
                continue
            means = data.groupby("g")["v"].mean()
            overall = data["v"].mean()
            between = (data.groupby("g")["v"].count() * (means - overall) ** 2).sum()
            total = ((data["v"] - overall) ** 2).sum()
            eta2 = between / total if total else 0
            if eta2 < MIN_ETA2 or eta2 > 0.98:
                continue  # weak, or the two columns say the same thing
            hi, lo = means.idxmax(), means.idxmin()
            rel = ""
            if overall > 0 and means[hi] > 0 and means[hi] / overall - 1 >= 0.05:
                rel = f", {(means[hi] / overall - 1):.0%} above the overall average of {_fmt(overall)}"
            text = (f"{_name(num)} depends a lot on {_name(cat)}: it's highest for **{hi}** (average "
                    f"{_fmt(means[hi])}{rel}) and lowest for **{lo}** (average {_fmt(means[lo])}).")
            found.append(Insight("group_difference", text,
                                 f"η² = {eta2:.2f} ({cat} explains {eta2:.0%} of the variation in {num})",
                                 min(eta2 * 2, 1.0), (cat, num)))
    return sorted(found, key=lambda i: -i.strength)[:MAX_PER_KIND]


def trends(df, dates, numeric):
    found = []
    for date_col in dates[:2]:
        when = df[date_col]
        span_days = (when.max() - when.min()).days
        if not span_days or span_days < 14:
            continue
        freq, label = ("MS", "month") if span_days > 120 else (("W", "week") if span_days > 28 else ("D", "day"))
        periods = df.set_index(date_col).sort_index()
        # the first and last periods are usually partial: leave them out
        count = periods.resample(freq).size().iloc[1:-1]
        if len(count) >= 6:
            first, last = count.iloc[:max(1, len(count) // 4)].mean(), count.iloc[-max(1, len(count) // 4):].mean()
            if first > 0 and abs(last / first - 1) >= 0.25:
                change = last / first - 1
                text = (f"Rows per {label} of {_name(date_col)} {'grew' if change > 0 else 'fell'} by "
                        f"{abs(change):.0%}: about {_fmt(first)} per {label} at the start, {_fmt(last)} at the end.")
                found.append(Insight("trend", text, f"first vs last quarter of the {label}s", min(abs(change), 0.5),
                                     (date_col,)))
        for num in numeric[:10]:
            series = periods[num].resample(freq).mean().iloc[1:-1].dropna()
            if len(series) < 6:
                continue
            x = np.arange(len(series))
            slope, intercept = np.polyfit(x, series.to_numpy(dtype=float), 1)
            fitted = intercept + slope * x
            resid = series.to_numpy(dtype=float) - fitted
            ss_tot = ((series - series.mean()) ** 2).sum()
            r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot else 0
            start, end = fitted[0], fitted[-1]
            if r2 < 0.5 or start == 0 or abs(end / start - 1) < 0.1:
                continue
            change = end / start - 1
            peak = series.idxmax()
            text = (f"{_name(num)} has a clear {'upward' if change > 0 else 'downward'} trend over time: the "
                    f"{label}ly average went from about {_fmt(start)} to {_fmt(end)} "
                    f"({'+' if change > 0 else ''}{change:.0%}). The highest {label} was "
                    f"{peak.strftime('%b %Y' if label == 'month' else '%d %b %Y')}.")
            found.append(Insight("trend", text, f"straight-line trend, R² = {r2:.2f}", min(r2, 1.0), (date_col, num)))
    return sorted(found, key=lambda i: -i.strength)[:MAX_PER_KIND]


def shapes(df, numeric):
    found = []
    for num in numeric:
        values = df[num].dropna()
        if len(values) < 30:
            continue
        skew = values.skew()
        mean, median = values.mean(), values.median()
        if abs(skew) >= 1.5 and median != 0 and abs(mean / median - 1) >= 0.1:
            side = "high" if skew > 0 else "low"
            text = (f"{_name(num)} is lopsided: most values are near the median of {_fmt(median)}, but a few "
                    f"very {side} values pull the average to {_fmt(mean)}. The median is the better "
                    "\"typical\" value here.")
            found.append(Insight("skew", text, f"skewness = {skew:.1f}", min(abs(skew) / 5, 0.6), (num,)))
    return sorted(found, key=lambda i: -i.strength)[:MAX_PER_KIND]


def concentrations(df, categories):
    found = []
    for cat in categories:
        counts = df[cat].value_counts(normalize=True)
        if len(counts) < 2:
            continue
        top = counts.iloc[0]
        if top >= 0.75:
            others = "the other value has the rest" if len(counts) == 2 else f"the other {len(counts) - 1} values share the rest"
            text = f"{_name(cat)} is mostly **{counts.index[0]}** ({_percent(top)} of rows); {others}."
            found.append(Insight("dominance", text, f"{_percent(top)} in one value", top * 0.5, (cat,)))
        elif len(counts) >= 6:
            top3 = counts.iloc[:3].sum()
            if top3 >= 0.6:
                names = ", ".join(f"**{v}**" for v in counts.index[:3])
                text = (f"Three of the {len(counts)} values of {_name(cat)} ({names}) make up "
                        f"{_percent(top3)} of rows.")
                found.append(Insight("concentration", text, f"top 3 = {_percent(top3)}", top3 * 0.5, (cat,)))
    return sorted(found, key=lambda i: -i.strength)[:MAX_PER_KIND]


def missing(df):
    share = df.isna().mean()
    gaps = share[share > 0].sort_values(ascending=False)
    if gaps.empty:
        return []
    cols = ", ".join(f"{_name(c)} ({_percent(v)})" for c, v in gaps.head(3).items())
    text = (f"{len(gaps)} column{'s' * (len(gaps) > 1)} {'have' if len(gaps) > 1 else 'has'} missing values, "
            f"most in {cols}. Fill them in from the sidebar, or the rows with gaps are left out of some results.")
    return [Insight("missing", text, f"{df.isna().any(axis=1).mean():.0%} of rows have a gap", 0.2, tuple(gaps.index[:3]))]


def find(df):
    """The findings for df, most interesting first."""
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0)
    if len(df) < 10:
        return []
    numeric = _numeric_columns(df)
    categories = _category_columns(df)
    dates = _date_columns(df)
    found = (relationships(df, numeric) + group_differences(df, categories, numeric) + trends(df, dates, numeric)
             + shapes(df, numeric) + concentrations(df, categories))
    found = sorted(found, key=lambda i: -i.strength)
    return found + missing(df)


def as_markdown(found):
    return "\n".join(f"- {i.text} _({i.statistic})_" for i in found)
