"""Data quality report: problems in a table, explained, with one-click fixes.

check(df) finds the problems; each Issue says what's wrong, how many cells
or rows it affects, shows a few examples, and (when the fix is safe to do
automatically) names a fix. apply(df, fix, column) applies one fix and
returns a new DataFrame; fixes are plain data (fix name, column), so a list
of them can be replayed on the original data, e.g. to undo one.
"""
import re
from dataclasses import dataclass, field

import pandas as pd

# text that means "no value"
PLACEHOLDERS = {
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "?", "missing", "not available",
    "#n/a", "#value!", "#ref!", "#div/0!", "undefined",
}
# words in a column name that say its values can't be negative
NON_NEGATIVE_WORDS = {
    "price", "cost", "age", "quantity", "qty", "count", "units", "amount", "salary", "income", "weight",
    "height", "length", "distance", "duration", "area", "size", "population", "bedrooms", "bathrooms",
    "rooms", "accommodates", "reviews", "views", "visits", "fare", "revenue", "sales",
}
PERCENT_WORDS = {"percent", "percentage", "pct", "rate"}
MOSTLY_ONE_VALUE = 0.95  # a column this dominated by one value tells you little
MOSTLY_EMPTY = 0.5
MIN_ROWS_CONSTANT = 5  # with fewer known values, one value repeated isn't a sign of a useless column
MAX_EXAMPLES = 4
SAMPLE_ROWS = 200_000  # text checks look at a sample of this many rows

NUMBER_TEXT = re.compile(r"^\s*[-+]?[$€£¥₹]?\s*[-+]?(\d{1,3}(,\d{3})+|\d+)?(\.\d+)?\s*%?\s*$")
SEVERITY_ORDER = {"fix": 0, "check": 1, "info": 2}


@dataclass
class Issue:
    kind: str  # what was found, e.g. "numbers_as_text"
    severity: str  # "fix": should be fixed; "check": worth a look; "info": good to know
    title: str
    detail: str
    column: object = None  # None: the whole table
    count: int = 0  # cells, rows or columns affected
    examples: list = field(default_factory=list)
    fix: str = None  # name of the automatic fix (see FIXES), if there is one
    fix_label: str = None


# ── Helpers ──────────────────────────────────────────────────────────────────
def _words(name):
    return set(re.split(r"[^a-z0-9]+", str(name).lower())) - {""}


def _text_values(series):
    """The non-missing values of a column that are strings."""
    values = series.dropna()
    return values[values.map(lambda v: isinstance(v, str))]


def _is_text(series):
    return series.dtype == object or pd.api.types.is_string_dtype(series)


def _to_number(values):
    cleaned = values.astype(str).str.replace(r"[\s$€£¥₹,%]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _examples(values):
    out = []
    for value in values:
        shown = repr(value) if isinstance(value, str) else str(value)
        if shown not in out:
            out.append(shown)
        if len(out) == MAX_EXAMPLES:
            break
    return out


def _looks_like_dates(values):
    sample = values.astype(str).head(200)
    if len(sample) < 5 or not sample.str.contains(r"\d").all():
        return False
    if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2}").mean() > 0.9:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9


def _plural(n, word):
    return f"{n:,} {word}{'s' * (n != 1)}"


# ── Checks ───────────────────────────────────────────────────────────────────
def check(df):
    """The problems found in df, most important first."""
    issues = []
    sample = df if len(df) <= SAMPLE_ROWS else df.sample(SAMPLE_ROWS, random_state=0)
    scale = len(df) / max(len(sample), 1)  # counts from the sample, scaled to the whole table
    n_rows = len(df)
    if n_rows == 0:
        return issues

    for col in df.columns:
        s = df[col]
        ss = sample[col]
        n_missing = int(s.isna().sum())
        known = s.dropna()

        if n_missing == n_rows:
            issues.append(Issue("empty_column", "fix", f"{col} is empty", "Every value is missing, so the column "
                                "can't be used.", col, 1, [], "drop_column", "Remove the column"))
            continue

        if _is_text(s):
            texts = _text_values(ss)
            if len(texts):
                stripped = texts.str.strip()

                # placeholders such as "N/A" or "-" that mean "no value"
                placeholder = stripped.str.lower().isin(PLACEHOLDERS)
                n_placeholder = int(placeholder.sum() * scale)
                if placeholder.any() and placeholder.mean() < 0.9:
                    issues.append(Issue(
                        "placeholders", "fix", f"{col} uses text for missing values",
                        f"{_plural(n_placeholder, 'cell')} hold text like {', '.join(_examples(texts[placeholder]))}, "
                        "which means \"no value\". Marked as missing, they're counted and filled like other gaps, "
                        "and stop the column being read as text.",
                        col, n_placeholder, _examples(texts[placeholder]), "placeholders_to_missing",
                        "Mark them as missing"))
                real = texts[~placeholder]
                real_stripped = stripped[~placeholder]

                # numbers stored as text: "1,200", "$35", "12%"
                if len(real) and real.str.match(NUMBER_TEXT).mean() > 0.95 and _to_number(real).notna().mean() > 0.95:
                    has_format = real.str.contains(r"[$€£¥₹,%]").any()
                    issues.append(Issue(
                        "numbers_as_text", "fix", f"{col} holds numbers stored as text",
                        f"Values like {', '.join(_examples(real))} are text, so they can't be averaged, charted "
                        "or used as numbers by models." + (" Currency signs, thousands separators and % are "
                                                          "removed." if has_format else ""),
                        col, int(len(real) * scale), _examples(real), "to_number", "Convert to numbers"))
                elif len(real) >= 5 and _looks_like_dates(real):
                    issues.append(Issue(
                        "dates_as_text", "fix", f"{col} holds dates stored as text",
                        f"Values like {', '.join(_examples(real))} are text, so they can't be sorted by time, "
                        "used in time charts, or split into year and month by models.",
                        col, int(len(real) * scale), _examples(real), "to_date", "Convert to dates"))
                else:
                    # stray spaces: "Seattle " and "Seattle" count as different values
                    spaced = real != real_stripped
                    if spaced.any():
                        n = int(spaced.sum() * scale)
                        issues.append(Issue(
                            "whitespace", "fix", f"{col} has extra spaces",
                            f"{_plural(n, 'value')} start or end with spaces (e.g. "
                            f"{', '.join(_examples(real[spaced]))}), so the same value can be counted as two.",
                            col, n, _examples(real[spaced]), "trim", "Remove the extra spaces"))

                    # the same value spelled with different capitals or spaces
                    norm = real_stripped.str.casefold().str.replace(r"\s+", " ", regex=True)
                    variants = real_stripped.groupby(norm).agg(lambda v: v.nunique())
                    clashing = variants[variants > 1]
                    if len(clashing) and real_stripped.nunique() <= max(50, 0.5 * len(real_stripped)):
                        groups = real_stripped[norm.isin(clashing.index)]
                        n = int(len(groups) * scale)
                        example_sets = [
                            " / ".join(repr(v) for v in groups[norm.loc[groups.index] == key].value_counts().index[:3])
                            for key in clashing.index[:2]
                        ]
                        issues.append(Issue(
                            "case_variants", "fix", f"{col} spells some values in different ways",
                            f"{_plural(len(clashing), 'value')} appear with different capitals or spacing "
                            f"({'; '.join(example_sets)}), so they're counted separately. Merging keeps each "
                            "value's most common spelling.",
                            col, n, example_sets, "merge_variants", "Merge the spellings"))

        if n_missing / n_rows > MOSTLY_EMPTY:
            issues.append(Issue(
                "mostly_empty", "check", f"{col} is mostly empty",
                f"{n_missing / n_rows:.0%} of its values are missing. Filling that many in is guesswork; "
                "consider removing the column.",
                col, n_missing, [], "drop_column", "Remove the column"))

        n_unique = int(known.nunique())
        if n_unique == 1 and len(known) >= MIN_ROWS_CONSTANT:
            issues.append(Issue(
                "constant", "fix", f"{col} has only one value",
                f"Every value is {_examples(known.head(1))[0]}, so it says nothing about the rows.",
                col, 1, _examples(known.head(1)), "drop_column", "Remove the column"))
        elif n_unique > 1 and len(known) >= 20:
            top_share = known.value_counts(normalize=True).iloc[0]
            if top_share >= MOSTLY_ONE_VALUE:
                issues.append(Issue(
                    "mostly_one_value", "info", f"{col} is almost always the same",
                    f"{top_share:.0%} of rows are {_examples(known.value_counts().index[:1])[0]}: the column "
                    "barely varies, so charts and models learn little from it.",
                    col, int(len(known) * top_share)))

        # impossible values: negatives where the name says they can't be
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            words = _words(col)
            negative = known < 0
            if words & NON_NEGATIVE_WORDS and negative.any() and negative.mean() < 0.2:
                n = int(negative.sum())
                issues.append(Issue(
                    "negative", "check", f"{col} has negative values",
                    f"{_plural(n, 'value')} are below zero (e.g. {', '.join(_examples(known[negative]))}), which "
                    f"a {', '.join(sorted(words & NON_NEGATIVE_WORDS))} can't be. They may be typing errors, "
                    "or refunds and corrections.",
                    col, n, _examples(known[negative]), "negative_to_missing", "Mark them as missing"))
            if "age" in words:
                old = known > 120
                if old.any():
                    issues.append(Issue(
                        "impossible_age", "check", f"{col} has ages over 120",
                        f"{_plural(int(old.sum()), 'value')} (e.g. {', '.join(_examples(known[old]))}) are "
                        "older than anyone has lived.",
                        col, int(old.sum()), _examples(known[old]), "over_120_to_missing", "Mark them as missing"))
            if words & PERCENT_WORDS and known.between(0, 1).mean() < 0.9:
                outside = ~known.between(0, 100)
                if outside.any():
                    issues.append(Issue(
                        "impossible_percent", "check", f"{col} has percentages outside 0-100",
                        f"{_plural(int(outside.sum()), 'value')} (e.g. {', '.join(_examples(known[outside]))}) "
                        "are below 0% or above 100%.",
                        col, int(outside.sum()), _examples(known[outside])))

            # far outliers: beyond 3 IQRs (much stricter than a box plot's 1.5)
            if n_unique > 10:
                q1, q3 = known.quantile([0.25, 0.75])
                spread = q3 - q1
                if spread > 0:
                    far = (known < q1 - 3 * spread) | (known > q3 + 3 * spread)
                    if far.any() and far.mean() < 0.05:
                        issues.append(Issue(
                            "far_outliers", "info", f"{col} has some extreme values",
                            f"{_plural(int(far.sum()), 'value')} (e.g. {', '.join(_examples(known[far].loc[(known[far] - known.median()).abs().sort_values(ascending=False).index]))}) "
                            "are far from the rest. They may be real or errors; see the Outliers tab.",
                            col, int(far.sum()), _examples(known[far])))

        # IDs: unique per row, so not useful for statistics or models
        is_dates = pd.api.types.is_datetime64_any_dtype(s) or any(
            i.kind == "dates_as_text" and i.column == col for i in issues)
        if not is_dates and n_unique == len(known) == n_rows and n_rows > 20 and (
            pd.api.types.is_integer_dtype(s) or _is_text(s) or "id" in _words(col)
        ):
            issues.append(Issue(
                "id_column", "info", f"{col} looks like an ID",
                "Every row has a different value. That's right for an ID, but it isn't used in statistics "
                "or models.",
                col, n_rows))

    # whole-table checks
    duplicates = int(df.duplicated().sum())
    if duplicates:
        issues.append(Issue(
            "duplicate_rows", "fix", "Some rows appear more than once",
            f"{_plural(duplicates, 'row')} are exact copies of another row, so they're counted twice in "
            "statistics and charts. Removing them keeps the first copy.",
            None, duplicates, [], "drop_duplicates", "Remove the copies"))
    names = [str(c).strip().casefold() for c in df.columns]
    repeated = sorted({str(c) for c, n in zip(df.columns, names) if names.count(n) > 1})
    if repeated:
        issues.append(Issue(
            "similar_names", "info", "Some column names differ only in capitals or spaces",
            f"{', '.join(repeated)}: easy to mix up.", None, len(repeated)))
    return sorted(issues, key=lambda i: SEVERITY_ORDER[i.severity])


# ── Fixes ────────────────────────────────────────────────────────────────────
def _placeholders_to_missing(s):
    """Placeholders become missing; if what's left is all numbers, the column becomes numbers."""
    out = s.mask(s.map(lambda v: isinstance(v, str) and v.strip().lower() in PLACEHOLDERS))
    known = out.dropna()
    if len(known) and known.map(lambda v: isinstance(v, (int, float)) or (isinstance(v, str) and bool(NUMBER_TEXT.match(v)))).all():
        return _to_number_fix(out)
    return out


def _to_number_fix(s):
    out = s.mask(s.map(lambda v: isinstance(v, str) and v.strip().lower() in PLACEHOLDERS))
    numbers = _to_number(out)
    numbers = numbers.where(out.notna())
    if numbers.dropna().map(float.is_integer).all():
        return numbers.astype("Int64") if numbers.isna().any() else numbers.astype("int64")
    return numbers


def _to_date(s):
    out = s.mask(s.map(lambda v: isinstance(v, str) and v.strip().lower() in PLACEHOLDERS))
    return pd.to_datetime(out, errors="coerce", format="mixed")


def _trim(s):
    return s.map(lambda v: v.strip() if isinstance(v, str) else v)


def _merge_variants(s):
    texts = _text_values(s).str.strip()
    norm = texts.str.casefold().str.replace(r"\s+", " ", regex=True)
    best = texts.groupby(norm).agg(lambda v: v.value_counts().index[0])
    replaced = norm.map(best)
    out = s.copy()
    out.loc[replaced.index] = replaced
    return out


FIXES = {
    "placeholders_to_missing": lambda df, col: df.assign(**{col: _placeholders_to_missing(df[col])}),
    "to_number": lambda df, col: df.assign(**{col: _to_number_fix(df[col])}),
    "to_date": lambda df, col: df.assign(**{col: _to_date(df[col])}),
    "trim": lambda df, col: df.assign(**{col: _trim(df[col])}),
    "merge_variants": lambda df, col: df.assign(**{col: _merge_variants(df[col])}),
    "negative_to_missing": lambda df, col: df.assign(**{col: df[col].mask(df[col] < 0)}),
    "over_120_to_missing": lambda df, col: df.assign(**{col: df[col].mask(df[col] > 120)}),
    "drop_column": lambda df, col: df.drop(columns=[col]),
    "drop_duplicates": lambda df, col: df.drop_duplicates().reset_index(drop=True),
}


def apply(df, fix, column=None):
    """A new DataFrame with one fix applied. Raises KeyError for a column
    that isn't there (e.g. removed by an earlier fix)."""
    if column is not None and column not in df.columns:
        raise KeyError(column)
    if column is not None and not isinstance(column, str):
        # assign() needs string keys: rebuild the column in place instead
        fixed = FIXES[fix](df.rename(columns={column: "\0col"}), "\0col")
        return fixed.rename(columns={"\0col": column})
    return FIXES[fix](df, column)


def replay(df, fixes):
    """Apply a list of (fix, column) in order, skipping ones that no longer apply."""
    applied = []
    for fix, column in fixes:
        try:
            fixed = apply(df, fix, column)
        except (KeyError, ValueError, TypeError):
            continue
        if fixed.shape[0] == 0 or fixed.shape[1] == 0:
            continue  # never empty the table
        df = fixed
        applied.append((fix, column))
    return df, applied


def fixable(issues):
    return [i for i in issues if i.fix and i.severity == "fix"]


def summary(issues):
    counts = {s: sum(i.severity == s for i in issues) for s in SEVERITY_ORDER}
    return counts
