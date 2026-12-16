# Pivot tables: group rows by one or more columns and summarise values,
# optionally split across the distinct values of another column.
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

AGGREGATIONS = {  # label -> pandas aggregation
    "Sum": "sum",
    "Average": "mean",
    "Median": "median",
    "Min": "min",
    "Max": "max",
    "Count": "count",
    "Distinct count": "nunique",
}
NUMERIC_ONLY = {"Sum", "Average", "Median"}
ROW_COUNT = "Number of rows"  # the value that counts rows (no value column needed)
PERIODS = {"Day": "D", "Week": "W", "Month": "M", "Quarter": "Q", "Year": "Y"}
SHOW = ("Values", "% of total", "% of row")
MAX_GROUPS = 5000  # larger results are cut, keeping the biggest groups
MAX_SPLIT = 30  # most distinct values of the split column shown as columns
MISSING = "(empty)"


class PivotError(ValueError):
    pass


@dataclass
class Pivot:
    table: pd.DataFrame  # the grouping columns, then one column per value (or split value)
    rows: list
    values: list  # the value columns of `table`
    split: object = None
    cut: int = 0  # groups left out (beyond MAX_GROUPS or MAX_SPLIT)
    notes: list = field(default_factory=list)
    by_time: bool = False  # the first grouping column is a date period


def suggest_period(series):
    """A period that gives a readable number of groups for a date column."""
    values = series.dropna()
    if values.empty:
        return "Month"
    days = (values.max() - values.min()).days
    if days <= 62:
        return "Day"
    if days <= 366:
        return "Week"
    if days <= 3 * 366:
        return "Month"
    if days <= 10 * 366:
        return "Quarter"
    return "Year"


def _keys(df, rows, period):
    """The grouping columns, with dates rounded to the period."""
    keys = {}
    for col in rows:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s) and period:
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_localize(None)
            s = s.dt.to_period(PERIODS[period]).dt.start_time
        elif not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            s = s.astype(object).where(s.notna(), MISSING)
        keys[col] = s
    return pd.DataFrame(keys, index=df.index)


def build(df, rows, values, aggregation="Sum", split=None, period=None, show="Values", totals=True):
    """Group df by `rows` and summarise `values` (column names, or ROW_COUNT).

    split: a column whose distinct values become columns (one value only).
    period: how to round date grouping columns (a PERIODS key).
    show: "Values", "% of total" or "% of row" (row shares need a split)."""
    rows = list(rows)
    values = list(values) or [ROW_COUNT]
    if not rows:
        raise PivotError("choose at least one column to group by.")
    if aggregation not in AGGREGATIONS:
        raise PivotError(f"unknown summary {aggregation!r}.")
    if split is not None and split in rows:
        raise PivotError("the split column is also a grouping column.")
    if split is not None and len(values) > 1:
        raise PivotError("with a split column, choose one value.")
    for col in values:
        if col == ROW_COUNT:
            continue
        if aggregation in NUMERIC_ONLY and not pd.api.types.is_numeric_dtype(df[col]):
            raise PivotError(f"{col} isn't numeric: use Count, Distinct count, Min or Max for it.")
    keys = _keys(df, rows + ([split] if split is not None else []), period)
    data = keys.copy()
    names = []
    for col in values:
        name = ROW_COUNT if col == ROW_COUNT else f"{aggregation} of {col}"
        data[name] = 1 if col == ROW_COUNT else df[col]
        names.append((col, name))
    group_cols = rows + ([split] if split is not None else [])
    grouped = data.groupby(group_cols, dropna=False, sort=True, observed=True)
    agg = {name: ("size" if col == ROW_COUNT else AGGREGATIONS[aggregation]) for col, name in names}
    result = grouped.agg(**{name: (name, how) for name, how in agg.items()}) if agg else grouped.size()
    by_time = pd.api.types.is_datetime64_any_dtype(keys[rows[0]])
    notes, cut = [], 0

    if split is not None:
        value_name = names[0][1]
        wide = result[value_name].unstack(split)
        if wide.shape[1] > MAX_SPLIT:
            order = result[value_name].groupby(level=split).sum().abs().sort_values(ascending=False)
            keep = order.index[:MAX_SPLIT]
            cut += wide.shape[1] - MAX_SPLIT
            wide = wide[[c for c in wide.columns if c in set(keep)]]
            notes.append(f"Only the {MAX_SPLIT} largest values of {split} are shown as columns.")
        wide.columns = [str(c) for c in wide.columns]
        if aggregation in ("Sum", "Count", "Distinct count") or value_name == ROW_COUNT:
            wide = wide.fillna(0)
        table = wide
        value_cols = list(wide.columns)
    else:
        table = result if isinstance(result, pd.DataFrame) else result.to_frame(ROW_COUNT)
        value_cols = [name for _, name in names]

    if len(table) > MAX_GROUPS:
        size = table[value_cols].abs().sum(axis=1)
        keep = size.sort_values(ascending=False).index[:MAX_GROUPS]
        cut += len(table) - MAX_GROUPS
        table = table.loc[table.index.isin(keep)]
        notes.append(f"Only the {MAX_GROUPS:,} largest groups are shown.")
    if not by_time:  # categories: biggest first; dates stay in time order
        table = table.reindex(table[value_cols[0]].sort_values(ascending=False, kind="stable").index)

    additive = aggregation in ("Sum", "Count") or (len(values) == 1 and values[0] == ROW_COUNT)
    sums = table[value_cols].sum()
    if show == "% of total":
        total_row = pd.Series(100.0, index=value_cols)
    elif show == "% of row":
        total_row = sums / (sums.sum() or np.nan) * 100
    else:
        total_row = sums
    if show == "% of total":
        if not additive:
            raise PivotError("shares of the total need Sum, Count or Number of rows.")
        table = table[value_cols] / table[value_cols].sum().replace(0, np.nan) * 100
    elif show == "% of row":
        if split is None or not additive:
            raise PivotError("shares of the row need a split column and Sum, Count or Number of rows.")
        table = table[value_cols].div(table[value_cols].sum(axis=1).replace(0, np.nan), axis=0) * 100

    table = table.reset_index()
    if split is not None:
        table.columns = [*rows, *value_cols]
    for col in rows:  # empty numbers grouped together: label them
        if table[col].isna().any():
            table[col] = table[col].astype(object).where(table[col].notna(), MISSING)
    if totals and len(table) > 1 and (additive or show != "Values"):
        total = {col: "Total" if i == 0 else "" for i, col in enumerate(rows)}
        for col in rows[1 if by_time else 0:]:  # text, so the "Total" label fits in the column
            table[col] = table[col].astype(str)
        if by_time:
            table[rows[0]] = _date_labels(table[rows[0]], period)
        for col in value_cols:
            total[col] = total_row[col]
        table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    elif by_time:
        table[rows[0]] = _date_labels(table[rows[0]], period)
    return Pivot(table=table, rows=rows, values=value_cols, split=split, cut=cut, notes=notes, by_time=by_time)


def _date_labels(dates, period):
    if period == "Quarter":
        return dates.dt.year.astype(str) + " Q" + dates.dt.quarter.astype(str)
    return dates.dt.strftime({"Year": "%Y", "Month": "%Y-%m"}.get(period, "%Y-%m-%d"))


def without_total(pivot):
    """The table without its Total row (for charts)."""
    table = pivot.table
    if len(table) and str(table.iloc[-1][pivot.rows[0]]) == "Total":
        return table.iloc[:-1]
    return table
