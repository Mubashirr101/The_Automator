# The Automator: Streamlit app
#
# Layout
#   sidebar  : load data (a file, a link, an API, a database, pasted cells or
#              the sample data), clean it, choose which
#              version of the data (original / cleaned) the tabs analyse
#   tabs     : Overview | Insights | Statistics | Visualize | Pivot | Outliers | Model |
#              Forecast | Dashboard
#
# Streamlit reruns this script on every interaction, so the data lives in
# st.session_state and the expensive steps (reading, cleaning, statistics,
# charts) are cached.
import hashlib
import io
import os
import pathlib
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
from modules.EDA import clean, descriptive_stats
from modules.outlierdetector import KNN_METRICS, METHODS as OUTLIER_METHODS, OutlierDetector
from modules import apiclient, databases, filters, forecaster, insights, project, quality, sources


class LazyModule:
    """Stands in for a module and imports it the first time it is used.

    The charting (matplotlib, seaborn, plotly) and modelling (scikit-learn)
    libraries take seconds to import on a cold server, and the landing page
    needs neither: importing them lazily lets the first page show sooner.
    prewarm() then imports them in the background."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        import importlib

        return getattr(importlib.import_module(self._name), attr)


modeltrainer = LazyModule("modules.modeltrainer")
_dataviz = LazyModule("modules.DataViz")


def vizualize(theme):
    return _dataviz.vizualize(theme)


# ── Configuration: statistics ────────────────────────────────────────────────
# For each statistic: the descriptive_stats method that computes it, a short
# description, and which result columns each metric option shows.
STAT_TYPES = {
    "Central Tendency": {
        "func": "central_tendency",
        "help": "The typical value of each column: mean, median and most frequent value (mode).",
        "metrics": {"Mean": ["Mean"], "Median": ["Median"], "Mode": ["Mode"]},
    },
    "Variability": {
        "func": "variability",
        "help": "How spread out each numeric column is.",
        "metrics": {
            name: [name]
            for name in (
                "Range",
                "Variance",
                "Standard Deviation",
                "Inter Quartile Range",
                "Mean Absolute Deviation",
                "Coefficient of Variation",
            )
        },
    },
    "Data Distribution": {
        "func": "distribution",
        "help": "The shape of each numeric column: skewness (asymmetry), kurtosis "
        "(how heavy the tails are, relative to a normal distribution), quantiles and deciles.",
        "metrics": {
            "Skewness": ["Skewness"],
            "Kurtosis": ["Kurtosis"],
            "Positive/Negative Skewness": ["Positive/Negative Skewness"],
            "Heavy/Light Tail": ["Heavy/Light Tail"],
            "Quantiles": descriptive_stats.QUANTILE_COLUMNS,
            "Deciles": descriptive_stats.DECILE_COLUMNS,
        },
    },
    "Shape & Spread": {
        "func": "shapeNspread",
        "help": "The classic summary of each numeric column: count, mean, standard "
        "deviation and the five-number summary (min, quartiles, max).",
        "metrics": {
            "Min/Max": ["min", "max"],
            "Five-Number Summary": ["min", "25%", "50%", "75%", "max"],
        },
    },
    "Multivariate Relationships": {
        "func": "relationships_mvar",
        "help": "How columns move together: correlation and covariance for each pair of "
        "numeric columns, and crosstabs for pairs of categorical columns.",
        "metrics": {
            "Correlation Coefficient": ["Pearson", "Spearman", "Kendall"],
            "Covariance": ["Covariance"],
            "Crosstab": [],
        },
    },
    "Frequency Analysis": {
        "func": "freq_analysis",
        "help": "How often each value occurs in each column, as counts, percentages "
        "and running totals.",
        "metrics": {
            "Counts": ["Count"],
            "Proportions": ["Proportion (%)"],
            "Cumulative Frequency": ["Cumulative Count"],
        },
    },
    "Dataset Description": {
        "func": "dataset_desc",
        "help": "The data type, missing values, distinct values and repeated values of each column.",
        "metrics": {
            "Datatypes": ["Datatype"],
            "Missing Values": ["Missing Values"],
            "Unique Values": ["Unique Values"],
            "Duplicate Values": ["Duplicate Values"],
        },
    },
}
# statistics that only cover numeric columns
NUMERIC_ONLY_TYPES = {"Variability", "Data Distribution", "Shape & Spread"}


# ── Configuration: charts ────────────────────────────────────────────────────
# category -> chart -> (vizualize method, column inputs, description).
# Each input is (label, kind), where kind is "numeric", "categorical", "any"
# or "numeric_multi" (several numeric columns). The method is called as
# method(df, *chosen_columns).
VIZ_CHARTS = {
    "Overview": {
        "Histogram": ("histo", [("Column", "numeric")], "How the values of a numeric column are distributed."),
        "Box Plot": ("boxplt", [("Column", "numeric")], "Median, quartiles and extreme values of a numeric column."),
        "Bar Chart": ("barchrt", [("Column", "categorical")], "How often each category occurs (top 20)."),
        "Pie Chart": ("piechrt", [("Column", "categorical")], "Each category's share of the rows (top 10)."),
    },
    "Distribution": {
        "Density Plot": ("densityplots", [("Column", "numeric")], "A smoothed histogram of a numeric column."),
        "Violin Plot": ("violinplots", [("Column", "numeric")], "The density of a numeric column, drawn as a mirrored shape."),
    },
    "Missing Data": {
        "Missing Values per Column": ("barplots_na", [], "How many values are missing in each column."),
        "Missingness Matrix": ("missingness_matrix", [], "Where the missing values are, row by row (white = missing)."),
        "Missing Data Correlation": ("heatmaps_na", [], "Whether values tend to be missing in the same rows across columns."),
    },
    "Relationships": {
        "Scatter Plot": ("scatterplt", [("X", "numeric"), ("Y", "numeric")], "Each row as a point: how two numeric columns relate."),
        "Bubble Chart": (
            "bubblechrts",
            [("X", "numeric"), ("Y", "numeric"), ("Bubble size", "numeric")],
            "A scatter plot where a third numeric column sets the bubble size. Interactive.",
        ),
        "Pair Plot": ("pairplots", [("Columns", "numeric_multi")], "Scatter plots of every pair of the chosen columns, with histograms."),
    },
    "Categorical": {
        "Count Plot": ("cnt_plts", [("Column", "categorical")], "Number of rows in each category (top 20)."),
        "Mean by Category": (
            "barplts_cat",
            [("Category", "categorical"), ("Value", "numeric")],
            "The average of a numeric column for each category.",
        ),
        "Stacked Bar Chart": (
            "stacked_brplts",
            [("Category", "categorical"), ("Split by", "categorical")],
            "How the rows of each category split across a second category.",
        ),
    },
    "Multivariate": {
        "Correlation Heatmap": ("heatmaps_mul", [], "Pearson correlation between every pair of numeric columns."),
        "Facet Grid": (
            "facetgrids",
            [("Facet by", "categorical"), ("X", "numeric"), ("Y", "numeric")],
            "One scatter plot per category, to compare a relationship across groups.",
        ),
        "3D Scatter": (
            "plots_3d",
            [("X", "numeric"), ("Y", "numeric"), ("Z", "numeric")],
            "Three numeric columns in 3D. Interactive: drag to rotate.",
        ),
    },
    "Time Series": {
        "Line Chart": ("line_chrts", [("Time / X", "any"), ("Value", "numeric")], "A numeric column over time (or any ordered column)."),
        "Area Chart": ("area_chrts", [("Time / X", "any"), ("Value", "numeric")], "A line chart with the area below it filled."),
        "Heatmap": (
            "heatmps_ts",
            [("Rows", "any"), ("Columns", "any"), ("Value", "numeric")],
            "The average of a numeric column for each combination of two columns, e.g. year × month.",
        ),
        "Lag Plot": ("lag_plots", [("Column", "numeric")], "Each value against the next one: patterns suggest the order matters."),
    },
    "Outliers": {
        "Box Plot": ("outlier_boxplots", [("Column", "numeric")], "Points beyond the whiskers are potential outliers."),
        "Scatter with ±2σ Thresholds": (
            "outlier_scatterplots",
            [("Column", "numeric")],
            "Values more than 2 standard deviations from the mean lie outside the red lines.",
        ),
        "Z-Score Histogram": ("outlier_zscore_viz", [("Column", "numeric")], "How many standard deviations each value is from the mean."),
        "IQR Bounds": ("outlier_iqrplots", [("Column", "numeric")], "Values outside 1.5 × the interquartile range of the quartiles."),
    },
}
# numeric columns with at most this many distinct values also count as categorical
MAX_CATEGORICAL_NUMERIC_VALUES = 20
# rows shown in the data preview
PREVIEW_ROWS = 1000


# ── Data loading, cleaning and cached computations ───────────────────────────
@st.cache_data(show_spinner="Reading CSV...", max_entries=8)
def load_csv(file_bytes):
    """CSV text (also used for CSV responses from APIs): see sources.read_delimited."""
    return sources.read_delimited(file_bytes)


@st.cache_data(show_spinner="Reading the file...", max_entries=8)
def read_file(file_key, name, options, _content):
    """(DataFrame, note) for a file. Cached on file_key (unique per upload or
    download) and the reading options, so the bytes aren't hashed on every rerun."""
    return sources.read(name, _content, dict(options))


@st.cache_data(show_spinner=False, max_entries=8)
def file_info(file_key, name, _content):
    return sources.inspect(name, _content)


@st.cache_data(show_spinner=False, max_entries=16)
def header_options(file_key, sheet, _content):
    return sources.header_choices(_content, sheet)


@st.cache_data(show_spinner=False, max_entries=8)
def zip_member(file_key, member, _content):
    return sources.zip_read(_content, member)


# Cleaned data is also saved to disk, so filling the same file with the same
# settings again is instant, even after a server restart or a re-upload.
CLEAN_CACHE_DIR = pathlib.Path(
    os.environ.get("AUTOMATOR_CACHE_DIR", pathlib.Path.home() / ".cache" / "the_automator")
) / "cleaned"
CLEAN_CACHE_MAX_FILES = 20  # oldest results are deleted beyond this
CLEANING_VERSION = 2  # bump when a change to the cleaning code changes its results

CLEAN_METHODS = {
    "Smart fill": "smart",
    "Quick fill": "quick",
}


def data_fingerprint(df):
    # identifies a dataset by its contents (an upload's file id changes per upload)
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    digest.update(repr([(str(c), str(t)) for c, t in df.dtypes.items()]).encode())
    return digest.hexdigest()


@st.cache_data(show_spinner=False, max_entries=8)
def clean_data(fingerprint, method, columns, _df):
    key = hashlib.sha256(repr((CLEANING_VERSION, fingerprint, method, columns)).encode()).hexdigest()
    path = CLEAN_CACHE_DIR / f"{key}.pkl"
    try:
        cleaned = pd.read_pickle(path)  # our own file, written below
        path.touch()  # mark as recently used
        return cleaned
    except Exception:
        pass
    cleaned = clean(_df.copy(), method, list(columns))
    try:
        CLEAN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        cleaned.to_pickle(tmp)
        tmp.replace(path)  # atomic: no half-written files
        old = sorted(CLEAN_CACHE_DIR.glob("*.pkl"), key=lambda p: p.stat().st_mtime)
        for stale in old[:-CLEAN_CACHE_MAX_FILES]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass  # the disk cache is optional (e.g. read-only disk)
    return cleaned


def looks_like_free_text(df, col):
    # long text such as names or reviews: too many distinct values to predict
    s = df[col]
    if s.dtype != object:
        return False
    known = s.dropna()
    return known.nunique() > 200 or (len(known) > 50 and known.nunique() > 0.5 * len(known))


def sample_dataset(n=500):
    """A small made-up sales dataset (with some missing values) to try the app."""
    rng = np.random.default_rng(42)
    units = rng.poisson(4, n) + 1
    unit_price = rng.lognormal(3, 0.6, n).round(2)
    discount = rng.choice([0, 0.05, 0.1, 0.2], n, p=[0.55, 0.2, 0.15, 0.1])
    df = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "region": rng.choice(["North", "South", "East", "West"], n, p=[0.35, 0.25, 0.25, 0.15]),
            "category": rng.choice(["Electronics", "Clothing", "Home", "Toys"], n),
            "units": units,
            "unit_price": unit_price,
            "discount": discount,
            "revenue": (units * unit_price * (1 - discount)).round(2),
            "rating": rng.integers(1, 6, n).astype(float),
            "delivery_days": rng.gamma(2, 2, n).round(1),
        }
    )
    for col, share in [("rating", 0.08), ("delivery_days", 0.05), ("region", 0.03)]:
        df.loc[rng.random(n) < share, col] = np.nan
    return df


# The cached functions below take a `token` that identifies the data (file +
# original/cleaned); the DataFrame itself is passed as `_df`, which Streamlit
# doesn't hash, so large datasets aren't re-hashed on every rerun.
@st.cache_data(show_spinner="Computing statistics...", max_entries=64)
def compute_stats(token, func_name, _df):
    return getattr(descriptive_stats(), func_name)(_df)


@st.cache_data(show_spinner=False, max_entries=16)
def column_summary(token, _df):
    def kind(col):
        if pd.api.types.is_bool_dtype(col):
            return "True/False"
        if pd.api.types.is_numeric_dtype(col):
            return "Number"
        if pd.api.types.is_datetime64_any_dtype(col):
            return "Date/time"
        return "Text"

    summary = pd.DataFrame(
        {
            "Type": [kind(_df[c]) for c in _df.columns],
            "Missing (%)": (_df.isna().mean() * 100).round(1).to_numpy(),
            "Unique values": _df.nunique().to_numpy(),
            "Example": [
                str(_df[c].dropna().iloc[0]) if _df[c].notna().any() else "" for c in _df.columns
            ],
        },
        index=pd.Index(_df.columns, name="Column"),
    )
    totals = {
        "missing_cells": int(_df.isna().sum().sum()),
        "duplicate_rows": int(_df.duplicated().sum()),
    }
    return summary, totals


@st.cache_data(show_spinner="Drawing chart...", max_entries=48)
def render_chart(token, func_name, columns, theme, _df):
    """Returns ("image", png bytes), ("plotly", figure) or ("error", message).

    Matplotlib charts are images, so they're drawn in the colours of the
    current light/dark theme (cached separately for each)."""
    import matplotlib.pyplot as plt

    numeric = _df.select_dtypes(include="number")
    if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
        # infinite values can't be drawn: treat them as missing
        _df = _df.copy()
        _df[numeric.columns] = numeric.replace([np.inf, -np.inf], np.nan)
    viz = vizualize(theme)
    with viz.themed():
        try:
            fig = getattr(viz, func_name)(_df, *columns)
        except Exception as e:  # shown as a message instead of crashing the app
            return "error", str(e) or type(e).__name__
        if hasattr(fig, "savefig"):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            return "image", buf.getvalue()
    return "plotly", fig


@st.cache_data(show_spinner="Detecting outliers...", max_entries=32)
def detect_outliers(token, method, columns, params, _df):
    """Returns ("ok", OutlierResult) or ("error", message)."""
    try:
        return "ok", OutlierDetector(_df).detect(method, columns, **dict(params))
    except Exception as e:  # shown as a message instead of crashing the app
        return "error", str(e) or type(e).__name__


@st.cache_data(show_spinner="Looking at the columns...", max_entries=32)
def feature_plan(token, target, _df):
    """How each column would be used to predict the target, and the detected task."""
    return modeltrainer.plan_features(_df, target), modeltrainer.detect_task(_df[target])


THEME_CHOICES = {"Light": "Light", "Dark": "Dark", "System": "Auto"}
# Clicks the theme in Streamlit's own menu (⋮ at the top right), which switches
# the theme without reloading the page and remembers it in this browser.
THEME_SCRIPT = """<script>
(() => {
  const want = %s, q = (s) => document.querySelector(s);
  const pick = () => q('[data-testid="stMainMenuItem-theme-' + want + '"]');
  const button = q('[data-testid="stMainMenuButton"]');
  if (!button) return;
  const hide = document.createElement("style");  // no flash of the menu
  hide.textContent = '[data-testid="stMainMenuPopover"]{opacity:0 !important}';
  document.head.appendChild(hide);
  if (!pick()) button.click();
  let tries = 0;
  const timer = setInterval(() => {
    const item = pick();
    if (item || ++tries > 40) {
      clearInterval(timer);
      if (item && item.getAttribute("aria-checked") !== "true") item.click();
      if (q('[data-testid="stMainMenuPopover"]')) button.click();  // close the menu
      setTimeout(() => hide.remove(), 300);
    }
  }, 25);
})();
</script>"""
# The app only learns the theme when it runs, so charts drawn as images would
# keep the old theme's colours. Whenever the theme changes (this switch, the ⋮
# menu, or the device's setting under Auto), click the hidden "theme_redraw"
# button to run the app again.
THEME_WATCH_SCRIPT = """<script>
(() => {
  if (window.automatorThemeWatch) return;
  window.automatorThemeWatch = true;
  const background = () => {
    const app = document.querySelector(".stApp");
    return app ? getComputedStyle(app).backgroundColor : "";
  };
  let last = background();
  setInterval(() => {
    const now = background();
    if (now && last && now !== last) {
      const redraw = document.querySelector(".st-key-theme_redraw button");
      if (redraw) redraw.click();
    }
    last = now || last;
  }, 400);
})();
</script>"""


def apply_theme():
    if st.session_state.theme_choice is None:  # clicking the chosen one again
        st.session_state.theme_choice = st.session_state.get("theme_last", "Light")
        return
    st.session_state.theme_last = st.session_state.theme_choice
    st.session_state.theme_apply = True


def theme_changed():
    # a change made in the ⋮ menu: show it in the switch too (Auto stays Auto)
    if st.session_state.get("theme_choice") != "System":
        st.session_state.theme_choice = st.session_state.theme_last = (
            "Dark" if current_theme() == "dark" else "Light")


def theme_switch():
    """Light / Dark / Auto (follow the device). Shown in the sidebar; the same
    choice is also in the ⋮ menu at the top right."""
    if "theme_choice" not in st.session_state:  # show the theme in use
        st.session_state.theme_choice = "Dark" if current_theme() == "dark" else "Light"
    choice = st.segmented_control("Theme", list(THEME_CHOICES), key="theme_choice", format_func=THEME_CHOICES.get,
                                  on_change=apply_theme, label_visibility="collapsed", width="stretch",
                                  help="Auto follows your device's light or dark setting.")
    with st.container(key="theme_redraw"):  # hidden (layout_css)
        st.button("Redraw", key="theme_redraw_button", on_click=theme_changed)
        st.html(THEME_WATCH_SCRIPT, unsafe_allow_javascript=True)
        if st.session_state.pop("theme_apply", False) and choice:
            import json

            st.html(THEME_SCRIPT % json.dumps(choice), unsafe_allow_javascript=True)


def current_theme():
    # "light" or "dark": the theme the user's browser shows (Settings menu,
    # or their system setting by default)
    return "dark" if st.context.theme.type == "dark" else "light"


def column_options(df, kind):
    if kind in ("numeric", "numeric_multi"):
        return df.select_dtypes(include="number").columns.tolist()
    if kind == "categorical":
        return [
            col
            for col in df.columns
            if not pd.api.types.is_numeric_dtype(df[col])
            or df[col].nunique() <= MAX_CATEGORICAL_NUMERIC_VALUES
        ]
    return df.columns.tolist()


def looks_like_id(df, col):
    # identifier columns (e.g. "id", "host_id", or unique integers) make poor
    # default chart columns
    name = str(col).lower()
    if name == "id" or name.endswith(("_id", " id")):
        return True
    series = df[col]
    return pd.api.types.is_integer_dtype(series) and series.is_unique and len(series) > 50


TIME_WORDS = ("date", "time", "year", "month", "day", "week", "period")


def good_default(df, col, kind, label):
    # whether a column makes a sensible default for this kind of chart input
    if looks_like_id(df, col):
        return False
    if kind == "categorical":
        # few enough categories to read
        return 2 <= df[col].nunique() <= MAX_CATEGORICAL_NUMERIC_VALUES
    if kind == "any" and label.startswith("Time"):
        return any(word in str(col).lower() for word in TIME_WORDS)
    if kind == "any":
        # heatmap axes: a handful of distinct values
        return 2 <= df[col].nunique() <= 30
    return True


def default_index(df, options, position, kind="numeric", label=""):
    # the `position`-th good option (so X, Y, Z get different columns),
    # falling back to non-ID columns, then to any column
    for test in (
        lambda c: good_default(df, c, kind, label),
        lambda c: not looks_like_id(df, c),
        lambda c: True,
    ):
        preferred = [i for i, col in enumerate(options) if test(col)]
        if preferred:
            return preferred[position % len(preferred)]
    return None


def rounded(table, digits=4):
    # round float columns for display (values stay numeric, so sorting works)
    floats = table.select_dtypes(include="float").columns
    return table.round({c: digits for c in floats}) if len(floats) else table


def download_csv(table, name, key, index=True, label="Download CSV", container=st):
    # The CSV is only written when the button is clicked (download buttons
    # are re-created on every rerun, and writing a large table is slow).
    container.download_button(
        label,
        lambda: table.to_csv(index=index).encode("utf-8"),
        file_name=f"{name}.csv",
        mime="text/csv",
        icon=":material/download:",
        key=key,
    )


# ── Layout for every screen size ─────────────────────────────────────────────
# st.columns keeps its columns side by side until the window is under 640px,
# then stacks every column, so on tablets and narrow windows columns get
# squeezed, and on phones even small cards (key figures) take a row each.
# grid() and split() instead wrap according to the space actually available
# (CSS grid / flex-wrap on a keyed container), whatever the device.
GRID_WIDTHS = (100, 140, 160, 180, 200, 220, 240, 260, 340, 380)


def grid(count, min_width, key, **kwargs):
    """`count` equal columns, each at least min_width px wide (one of
    GRID_WIDTHS): as many per row as fit, the rest wrap onto more rows."""
    assert min_width in GRID_WIDTHS, min_width
    with st.container(key=f"grid{min_width}_{key}"):
        return st.columns(count, **kwargs)


def split(key):
    """Settings on the left, results on the right; on narrow screens
    (under ~850px of room) the settings go above the results."""
    with st.container(key=f"split_{key}"):
        return st.columns([1, 2.6], gap="large")


def layout_css():
    rules = []
    for width in GRID_WIDTHS:
        rules.append(
            f'[class*="st-key-grid{width}_"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]'
            f"{{display:grid !important;grid-template-columns:repeat(auto-fit,minmax(min({width}px,100%),1fr))}}"
        )
    return "\n".join(rules) + """
[class*="st-key-grid"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]{
  width:auto !important;min-width:0 !important;flex:none !important}
[class*="st-key-split_"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]{flex-wrap:wrap !important}
[class*="st-key-split_"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child{
  flex:1 1 260px !important;min-width:min(260px,100%) !important;width:auto !important}
[class*="st-key-split_"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child{
  flex:2.6 1 540px !important;min-width:min(540px,100%) !important;width:auto !important}
/* less empty space above the title; no endless lines on very wide screens */
[data-testid="stMainBlockContainer"]{padding-top:3.5rem;max-width:1720px}
.st-key-landing_actions{max-width:560px}
.st-key-theme_redraw{display:none}
@media (max-width:640px){
  [data-testid="stMainBlockContainer"]{padding:3.25rem 1rem 4rem}
  [data-testid="stMainBlockContainer"] h1{font-size:2rem}
}
"""


def inject_layout_css():
    # a style-only st.html takes no space on the page
    st.html(f"<style>{layout_css()}</style>")


# ── Session state ────────────────────────────────────────────────────────────
DATA_KEYS = ("file_id", "file_name", "raw_df", "cleaned_df", "dataset", "clean_info")
# data quality fixes: the data before them, the fixes applied (fix, column),
# and a counter that changes the data's cache token
FIX_KEYS = ("raw_base", "quality_fixes", "data_version")


def set_dataset(file_id, name, df):
    # choices made for the previous dataset (its columns) don't apply to this one
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(WIDGET_PREFIXES):
            del st.session_state[key]
    for key in FIX_KEYS:
        st.session_state.pop(key, None)
    st.session_state.file_id = file_id
    st.session_state.file_name = name
    st.session_state.raw_df = df
    st.session_state.cleaned_df = None
    st.session_state.dataset = "Original"
    prune_dashboard(df)


def clear_dataset():
    for key in DATA_KEYS + FIX_KEYS:
        st.session_state.pop(key, None)


def use_sample(on):
    if on:
        set_source({"kind": "sample"})
    else:
        clear_source()


# ── Where the data comes from ────────────────────────────────────────────────
# st.session_state.source describes data that isn't an uploaded file:
#   {"kind": "sample"} | {"kind": "paste", "text"}
#   {"kind": "api", "request"} | {"kind": "link", "url", "name", "content"}
#   {"kind": "database", "conn", "table", "sql", "limit", "saved"}
# The remote kinds (api, link, database) can be fetched again: Refresh,
# auto-refresh and Edit work the same way for all three. Their status is in
# source_meta (fetched_at, notes, ...) and source_error.
REMOTE_KINDS = {"api": ":material/api:", "link": ":material/link:", "database": ":material/database:"}
SOURCE_ERRORS = (apiclient.ApiError, sources.SourceError, databases.DbError)
AUTO_REFRESH = {"Off": 0, "Every minute": 60, "Every 5 minutes": 300, "Every 15 minutes": 900, "Every hour": 3600}
# file types the model's "predict a file" uploader reads (the first sheet / table)
PREDICT_TYPES = [t for t in sources.UPLOAD_TYPES if t not in ("db", "sqlite", "sqlite3")]


def set_source(source, meta=None):
    st.session_state.source = source
    st.session_state.source_meta = meta or {}
    st.session_state.pop("source_error", None)
    if source["kind"] not in REMOTE_KINDS:
        st.session_state.pop("source_auto_refresh", None)
    # empty the file uploader: the new source replaces the uploaded file
    st.session_state.upload_key = st.session_state.get("upload_key", 0) + 1


def clear_source():
    for key in ("source", "source_meta", "source_error"):
        st.session_state.pop(key, None)


def use_data(source, df, meta, refresh=False):
    """Make loaded data the current dataset. A refresh keeps the user's
    choices (and redoes the cleaning) when the columns are the same."""
    version = st.session_state.get("source_version", 0) + 1
    st.session_state.source_version = version
    raw = st.session_state.get("raw_df")
    same_columns = refresh and raw is not None and list(raw.columns) == list(df.columns)
    if refresh:
        st.session_state.source = source
        st.session_state.source_meta = meta
        st.session_state.pop("source_error", None)
    else:
        set_source(source, meta)
    file_id = (source["kind"], version, file_options_id(source))
    if not same_columns:
        set_dataset(file_id, describe_source(source), df)
        return
    # refresh: same columns, so the analysis choices still apply
    st.session_state.file_id = file_id
    if st.session_state.get("quality_fixes"):  # apply the same fixes to the new data
        st.session_state.raw_base = df
        df, st.session_state.quality_fixes = quality.replay(df, st.session_state.quality_fixes)
    st.session_state.raw_df = df
    info = st.session_state.get("clean_info")
    if st.session_state.get("cleaned_df") is not None and info:
        columns = tuple(c for c in info["columns"] if c in df.columns and df[c].isna().any())
        method = CLEAN_METHODS[info["method"]]
        st.session_state.cleaned_df = clean_data(data_fingerprint(df), method, columns, df) if columns else df.copy()


def describe_source(source):
    kind = source["kind"]
    if kind == "api":
        return source["request"].describe()
    if kind == "link":
        return source["name"]
    if kind == "database":
        what = source["table"] or "SQL query"
        return f"{what} · {source['conn'].describe()}"
    if kind == "paste":
        return "Pasted data"
    if kind == "project":
        return source["name"]
    return "Sample sales data"


def fetch_source(source):
    """(DataFrame, meta, source) for a remote source: fetches it (again).
    Raises one of SOURCE_ERRORS."""
    kind = source["kind"]
    if kind == "api":
        result = apiclient.fetch(source["request"], csv_reader=load_csv)
        meta = {"fetched_at": result.fetched_at, "pages": result.pages, "notes": result.notes}
        return result.df, meta, source
    if kind == "link":
        name, content, _ = sources.fetch_link(source["url"])
        source = {**source, "name": name, "content": content}
        key = ("link", hashlib.sha1(content).hexdigest())
        df, note = read_file(key, name, file_options(source), content)
        return df, {"fetched_at": time.time(), "notes": [note] if note else []}, source
    if kind == "database":
        started = time.time()
        df, truncated = databases.run_query(source["conn"], sql=source["sql"], table=source["table"],
                                            limit=source["limit"])
        notes = [f"Only the first {source['limit']:,} rows were loaded."] if truncated else []
        return df, {"fetched_at": started, "notes": notes}, source
    raise ValueError(f"{kind} data can't be fetched again")


def refresh_source():
    """Fetch the current remote source again. Returns True if the data changed."""
    source = st.session_state.get("source")
    if not source or source["kind"] not in REMOTE_KINDS:
        return False
    try:
        df, meta, source = fetch_source(source)
    except SOURCE_ERRORS as e:
        st.session_state.source_error = str(e)
        return False
    if data_fingerprint(df) == data_fingerprint(st.session_state.raw_df):
        st.session_state.source_meta.update(fetched_at=meta["fetched_at"], unchanged=True)
        st.session_state.source = source
        st.session_state.pop("source_error", None)
        return False
    use_data(source, df, meta, refresh=True)
    return True


def local_time(timestamp):
    try:
        zone = ZoneInfo(st.context.timezone) if st.context.timezone else None
    except Exception:
        zone = None
    return pd.Timestamp(timestamp, unit="s", tz="UTC").tz_convert(zone).strftime("%H:%M:%S") if zone else \
        time.strftime("%H:%M:%S", time.localtime(timestamp))


def auto_refresh(seconds):
    @st.fragment(run_every=seconds)
    def tick():
        meta = st.session_state.get("source_meta")
        # the fragment also runs with every app rerun: only fetch when it's due
        if meta and time.time() - meta.get("fetched_at", 0) >= seconds - 1 and refresh_source():
            st.rerun()  # the whole app, with the new data

    tick()


# ── File options: sheet, header row, file in a ZIP, table in a database ──────
def file_options(source):
    """The reading options chosen in the sidebar for a file (as a sorted tuple)."""
    return tuple(sorted(source.get("options", {}).items()))


def file_options_id(source):
    return file_options(source) if source["kind"] == "link" else ()


def reset_file_widgets():
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith("src_")]:
        del st.session_state[key]


def sheet_label(sheets):
    rows = {name: n for name, n, _ in sheets}
    return lambda name: "All sheets, stacked" if name == sources.ALL_SHEETS else f"{name} ({rows[name]:,} rows)"


def file_options_widgets(file_key, name, content):
    """Show the reading options a file needs; returns them as a dict."""
    try:
        info = file_info(file_key, name, content)
    except SOURCE_ERRORS as e:
        raise sources.SourceError(str(e)) from None
    options = {}
    if info.kind == "zip":
        members = [m for m, _ in info.members]
        if len(members) > 1:
            sizes = dict(info.members)
            options["member"] = st.selectbox(
                "File in the ZIP", members, index=members.index(sources.default_member(info.members)),
                key="src_member", format_func=lambda m: f"{m} ({sizes[m] / 2**20:.1f} MB)"
                if sizes[m] >= 2**20 else f"{m} ({sizes[m] / 1024:.0f} KB)",
            )
        else:
            options["member"] = members[0]
        inner_name, inner = zip_member(file_key, options["member"], content)
        inner_key = (file_key, options["member"])
        if sources.detect_kind(inner_name, inner) == "excel":
            options.update(excel_options_widgets(inner_key, inner))
        return options
    if info.kind == "excel":
        return excel_options_widgets(file_key, content)
    if info.kind == "sqlite":
        options["table"] = st.selectbox("Table", info.tables, key="src_table")
        with st.expander("Or write a query"):
            query = st.text_area("SQL query", key="src_query", height=100,
                                 placeholder=f"SELECT * FROM {info.tables[0]} WHERE ...",
                                 help="A single read-only query (SELECT or WITH). Press Ctrl+Enter to run it. "
                                 "When there is a query, it is used instead of the table.")
            options["limit"] = int(st.number_input("At most this many rows", 1, databases.MAX_ROW_LIMIT,
                                                   sources.DEFAULT_ROW_LIMIT, step=10_000, key="src_limit"))
        if query.strip():
            options["query"] = query
    return options


def excel_options_widgets(file_key, content):
    info = file_info(file_key, "file.xlsx", content)
    options = {}
    names = [name for name, _, _ in info.sheets]
    if not names:
        raise sources.SourceError("the workbook's sheets are all empty.")
    if len(names) > 1:
        options["sheet"] = st.selectbox(
            "Sheet", names + [sources.ALL_SHEETS], key="src_sheet", format_func=sheet_label(info.sheets),
            help="All sheets, stacked: one table from the sheets that share columns (for example one "
            'sheet per month), with a "sheet" column saying where each row came from.',
        )
    else:
        options["sheet"] = names[0]
    choices = dict(header_options(file_key, options["sheet"], content))
    options["header_row"] = st.selectbox(
        "Header row", list(choices), key="src_header", format_func=choices.get,
        help="The row with the column names. Rows above it (titles, notes) are skipped.",
    )
    return options


# ── Loading data from an API ─────────────────────────────────────────────────
API_EXAMPLES = {
    "Earthquakes in the past week (USGS)": {
        "url": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson",
    },
    "Hourly weather in London, last 30 days (Open-Meteo)": {
        "url": "https://api.open-meteo.com/v1/forecast?latitude=51.51&longitude=-0.13"
        "&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover"
        "&past_days=30&forecast_days=1",
    },
    "Issues of the pandas project (GitHub API)": {
        "url": "https://api.github.com/repos/pandas-dev/pandas/issues?state=all&per_page=100",
        "pagination": "link_header",
        "max_pages": 5,
    },
}
# dialog widget key -> ApiRequest field
API_FORM = {
    "api_url": "url", "api_method": "method", "api_auth": "auth", "api_auth_name": "auth_name",
    "api_secret": "secret", "api_username": "username", "api_body": "body",
    "api_records_path": "records_path", "api_pagination": "pagination", "api_page_param": "page_param",
    "api_page_start": "page_start", "api_limit_param": "limit_param", "api_page_size": "page_size",
    "api_next_path": "next_path", "api_max_pages": "max_pages",
}
API_DEFAULTS = apiclient.ApiRequest(url="")


def saved_section(name):
    """Entries saved in .streamlit/secrets.toml under [<name>.<entry>], by label."""
    try:
        section = st.secrets.get(name, {})
        return {str(cfg.get("label", entry)): {k: v for k, v in cfg.items() if k != "label"}
                for entry, cfg in section.items()}
    except Exception:  # no secrets file
        return {}


def saved_apis():
    return saved_section("apis")


def current_source(kind):
    source = st.session_state.get("source")
    return source if source and source["kind"] == kind else None


def fill_api_form(values):
    """Put a request (dict of ApiRequest fields) into the dialog's widgets."""
    for key, field_name in API_FORM.items():
        st.session_state[key] = values.get(field_name, getattr(API_DEFAULTS, field_name))
    headers = values.get("headers", ())
    if isinstance(headers, dict):
        headers = headers.items()
    st.session_state.api_headers = "\n".join(f"{name}: {value}" for name, value in headers)


def prepare_api_form():
    # opening the dialog: show the current request, if there is one
    source = current_source("api")
    fill_api_form(vars(source["request"]) if source else {})
    st.session_state.pop("api_preset", None)


def apply_preset():
    name = st.session_state.get("api_preset")
    presets = {**API_EXAMPLES, **saved_apis()}
    if name in presets:
        fill_api_form(presets[name])


def form_request():
    values = {field_name: st.session_state.get(key) for key, field_name in API_FORM.items()}
    headers = []
    for line in st.session_state.get("api_headers", "").splitlines():
        if line.strip():
            name, sep, value = line.partition(":")
            if not sep or not name.strip():
                raise apiclient.ApiError(f'header lines must look like "Name: value" (got "{line.strip()}").')
            headers.append((name.strip(), value.strip()))
    values["url"] = (values["url"] or "").strip()
    if not values["url"]:
        raise apiclient.ApiError("enter the API's URL.")
    for name in ("page_start", "page_size", "max_pages"):
        values[name] = int(values[name])
    return apiclient.ApiRequest(headers=tuple(headers), **values)


def server_fetch_caption():
    if not apiclient.private_urls_allowed():
        st.caption("Data is fetched by the app's server, from public addresses only.")


def load_remote(source):
    """Fetch a new remote source from a dialog; closes the dialog on success."""
    try:
        with st.spinner("Loading..."):
            df, meta, source = fetch_source(source)
    except SOURCE_ERRORS as e:
        st.error(f"Couldn't load the data: {e}", icon=":material/error:")
        return
    if source["kind"] == "link":
        reset_file_widgets()
    use_data(source, df, meta)
    st.rerun()  # closes the dialog


@st.dialog("Load data from an API", width="large")
def api_dialog():
    presets = {**API_EXAMPLES, **saved_apis()}
    st.selectbox(
        "Start from",
        list(presets),
        index=None,
        key="api_preset",
        on_change=apply_preset,
        placeholder="An example, or one of your saved APIs (optional)",
        help="Saved APIs come from the [apis] section of .streamlit/secrets.toml (see the README).",
    )
    st.text_input("URL", key="api_url", placeholder="https://api.example.com/v1/orders?status=paid",
                  help="The endpoint that returns the data, with any query parameters.")
    c1, c2 = st.columns([1, 2])
    method = c1.radio("Method", ["GET", "POST"], key="api_method", horizontal=True)
    auth = c2.selectbox("Authentication", list(apiclient.AUTH_TYPES), format_func=apiclient.AUTH_TYPES.get,
                        key="api_auth")
    if auth in ("header", "query"):
        st.text_input("Key name", key="api_auth_name",
                      placeholder="X-API-Key" if auth == "header" else "api_key",
                      help="The header or URL parameter the API reads the key from (see its documentation).")
    if auth == "basic":
        st.text_input("Username", key="api_username")
    if auth != "none":
        st.text_input(
            "Password" if auth == "basic" else "Token" if auth == "bearer" else "API key",
            key="api_secret",
            type="password",
            help="Sent only to this API. It stays in this browser session and is never saved or logged.",
        )
    if method == "POST":
        st.text_area("Request body (JSON)", key="api_body", height=100, placeholder='{"query": "..."}')

    with st.expander("Pagination: fetch more than one page"):
        pagination = st.selectbox("Type", list(apiclient.PAGINATION_TYPES),
                                  format_func=apiclient.PAGINATION_TYPES.get, key="api_pagination")
        p1, p2 = st.columns(2)
        if pagination == "page":
            p1.text_input("Page parameter", key="api_page_param")
            p2.number_input("First page", 0, 10, key="api_page_start")
        elif pagination == "offset":
            p1.text_input("Offset parameter", key="api_page_param")
            p2.text_input("Limit parameter", key="api_limit_param")
            p1.number_input("Rows per page", 1, 10_000, key="api_page_size")
        elif pagination == "next_url":
            p1.text_input("Where the next URL is", key="api_next_path",
                          help='Dotted path in the response, e.g. "next" or "links.next".')
        elif pagination == "cursor":
            p1.text_input("Where the cursor is", key="api_next_path",
                          help='Dotted path in the response, e.g. "next_cursor" or "meta.next".')
            p2.text_input("Cursor parameter", key="api_page_param", help='e.g. "cursor" or "after".')
        if pagination != "none":
            st.number_input("At most this many pages", 1, apiclient.MAX_PAGES, key="api_max_pages")

    with st.expander("Advanced"):
        st.text_input("Where the records are", key="api_records_path", placeholder="Found automatically",
                      help='Dotted path to the list of records in a JSON response, e.g. "data.items". '
                      "Leave empty to use the largest table-like part of the response.")
        st.text_area("Extra headers", key="api_headers", height=80, placeholder="Accept-Language: en",
                     help="One per line, as Name: value.")

    if st.button("Load data", type="primary", icon=":material/download:"):
        try:
            request = form_request()
        except apiclient.ApiError as e:
            st.error(f"Couldn't load the data: {e}", icon=":material/error:")
            return
        load_remote({"kind": "api", "request": request})
    server_fetch_caption()


# ── Loading a file from a link ───────────────────────────────────────────────
def prepare_link_form():
    source = current_source("link")
    st.session_state.link_url = source["url"] if source else ""


@st.dialog("Load a file from a link", width="large")
def link_dialog():
    st.text_input(
        "Link", key="link_url", placeholder="https://docs.google.com/spreadsheets/d/...",
        help="A Google Sheets, Google Drive, Dropbox, OneDrive or GitHub share link, or a direct "
        "link to a CSV, Excel, JSON, Parquet or ZIP file (for example on S3 or a web server).",
    )
    st.caption(
        "**Google Sheets**: share it as *Anyone with the link can view*; every tab can be chosen after "
        "loading. **Dropbox, OneDrive, Google Drive**: use the share link. **GitHub**: the file's page "
        "or its raw link."
    )
    if st.button("Load data", type="primary", icon=":material/download:"):
        url = st.session_state.link_url.strip()
        if not url:
            st.error("Couldn't load the data: enter a link.", icon=":material/error:")
            return
        if "://" not in url:
            url = "https://" + url
        load_remote({"kind": "link", "url": url, "name": "", "content": b"", "options": {}})
    server_fetch_caption()


# ── Loading from a database ──────────────────────────────────────────────────
DB_FIELDS = {  # widget key -> DbConnection field
    "db_kind": "kind", "db_host": "host", "db_port": "port", "db_database": "database",
    "db_username": "username", "db_password": "password", "db_schema": "schema",
    "db_account": "account", "db_warehouse": "warehouse", "db_role": "role", "db_project": "project",
    "db_url": "url",
}
DB_DIALOG_KEYS = ("db_tables", "db_connected", "db_credentials")


def saved_databases():
    """Connections saved in .streamlit/secrets.toml under [databases.<name>]."""
    saved = {}
    for label, cfg in saved_section("databases").items():
        cfg = dict(cfg)
        cfg["kind"] = cfg.pop("type", None) or cfg.get("kind") or ("url" if cfg.get("url") else "postgresql")
        try:
            saved[label] = databases.DbConnection(
                **{k: v for k, v in cfg.items() if k in databases.DbConnection.__dataclass_fields__})
        except TypeError:
            continue
    return saved


def db_kinds():
    kinds = list(databases.DB_TYPES)
    if not apiclient.private_urls_allowed():
        kinds.remove("sqlite")  # a file on the server: only for people running the app themselves
    return kinds


def prepare_db_form():
    for key in DB_DIALOG_KEYS + ("db_saved",):
        st.session_state.pop(key, None)
    source = current_source("database")
    conn = source["conn"] if source else databases.DbConnection(kind="postgresql")
    if source and source.get("saved"):
        st.session_state.db_saved = source["saved"]
    else:
        for key, field_name in DB_FIELDS.items():
            st.session_state[key] = getattr(conn, field_name) or ("" if field_name != "port" else 0)
        if not st.session_state.db_port:
            st.session_state.db_port = databases.DB_TYPES.get(conn.kind, {}).get("port", 0)
        st.session_state.db_use_url = bool(conn.url)
        if conn.credentials_json:
            st.session_state.db_credentials = conn.credentials_json
    if source:  # editing: reconnect, so the tables can be chosen straight away
        try:
            st.session_state.db_tables = databases.list_tables(conn)
            st.session_state.db_connected = conn
        except SOURCE_ERRORS:
            pass  # the dialog shows the details and the Connect button
    st.session_state.db_mode = "Query" if source and source["sql"] else "Table"
    st.session_state.db_sql = source["sql"] if source else ""
    st.session_state.db_limit = source["limit"] if source else sources.DEFAULT_ROW_LIMIT
    st.session_state.pop("db_pick", None)
    if source and source["table"]:
        st.session_state.db_pick = source["table"]


def db_kind_changed():
    st.session_state.db_port = databases.DB_TYPES[st.session_state.db_kind]["port"]
    db_forget_tables()


def db_forget_tables():
    st.session_state.pop("db_tables", None)
    st.session_state.pop("db_connected", None)


def form_connection():
    saved = st.session_state.get("db_saved")
    if saved:
        conn = saved_databases().get(saved)
        if conn is None:
            raise databases.DbError(f'there is no saved connection called "{saved}".')
        return conn
    values = {field_name: st.session_state.get(key, "") for key, field_name in DB_FIELDS.items()}
    if st.session_state.get("db_use_url"):
        if not values["url"].strip():
            raise databases.DbError("enter the connection URL.")
        return databases.DbConnection(kind="url", url=values["url"].strip())
    values["url"] = ""
    values["port"] = int(values["port"] or 0)
    values = {k: v.strip() if isinstance(v, str) and k != "password" else v for k, v in values.items()}
    conn = databases.DbConnection(credentials_json=st.session_state.get("db_credentials", ""), **values)
    needed = {"postgresql": ["host", "database", "username"], "mysql": ["host", "database", "username"],
              "sqlite": ["database"], "bigquery": ["project"], "snowflake": ["account", "username", "database"]}
    missing = [name for name in needed.get(conn.kind, []) if not getattr(conn, name)]
    if missing:
        raise databases.DbError("fill in: " + ", ".join(m.replace("database", "database name") for m in missing) + ".")
    return conn


def connection_fields():
    kind = st.selectbox("Database", db_kinds(), key="db_kind", on_change=db_kind_changed,
                        format_func=lambda k: databases.DB_TYPES[k]["label"])
    use_url = st.toggle("Use a connection URL", key="db_use_url", on_change=db_forget_tables,
                        help="One SQLAlchemy URL instead of the fields, e.g. "
                        "postgresql://user:password@host:5432/dbname")
    if use_url:
        st.text_input("Connection URL", key="db_url", type="password", on_change=db_forget_tables,
                      placeholder="postgresql://user:password@host:5432/dbname")
        return
    if kind in ("postgresql", "mysql"):
        c1, c2 = st.columns([3, 1])
        c1.text_input("Host", key="db_host", placeholder="db.example.com", on_change=db_forget_tables)
        c2.number_input("Port", 1, 65535, key="db_port", on_change=db_forget_tables)
        c1, c2 = st.columns(2)
        c1.text_input("Database name", key="db_database", on_change=db_forget_tables)
        c2.text_input("Schema", key="db_schema", placeholder="All schemas" if kind == "postgresql" else "",
                      on_change=db_forget_tables, help="Optional: only list this schema's tables.")
        c1.text_input("Username", key="db_username", on_change=db_forget_tables)
        c2.text_input("Password", key="db_password", type="password", on_change=db_forget_tables)
    elif kind == "sqlite":
        st.text_input("Path of the database file on the server", key="db_database", on_change=db_forget_tables,
                      placeholder="/data/shop.sqlite",
                      help="To analyse a SQLite file on your computer, upload it in the sidebar instead.")
    elif kind == "bigquery":
        c1, c2 = st.columns(2)
        c1.text_input("Project ID", key="db_project", on_change=db_forget_tables)
        c2.text_input("Dataset", key="db_database", on_change=db_forget_tables,
                      help="Optional: only list this dataset's tables.")
        key_file = st.file_uploader("Service account key (JSON)", type="json", key="db_key_file",
                                    help="Leave empty to use the server's default Google credentials.")
        if key_file is not None:
            st.session_state.db_credentials = key_file.getvalue().decode("utf-8", "replace")
        elif st.session_state.get("db_credentials"):
            st.caption("Using the key file you gave earlier.")
    elif kind == "snowflake":
        c1, c2 = st.columns(2)
        c1.text_input("Account", key="db_account", placeholder="xy12345.eu-west-1", on_change=db_forget_tables)
        c2.text_input("Warehouse", key="db_warehouse", on_change=db_forget_tables)
        c1.text_input("Database", key="db_database", on_change=db_forget_tables)
        c2.text_input("Schema", key="db_schema", on_change=db_forget_tables)
        c1.text_input("Username", key="db_username", on_change=db_forget_tables)
        c2.text_input("Password", key="db_password", type="password", on_change=db_forget_tables)
        st.text_input("Role", key="db_role", on_change=db_forget_tables, placeholder="Optional")
    if databases.DB_TYPES[kind]["package"] and kind in ("bigquery", "snowflake"):
        st.caption(f"Needs the {databases.DB_TYPES[kind]['package']} package on the server "
                   "(pip install -r requirements-warehouses.txt).")


@st.dialog("Load data from a database", width="large")
def database_dialog():
    saved = saved_databases()
    if saved:
        st.selectbox("Saved connection", list(saved), index=None, key="db_saved", on_change=db_forget_tables,
                     placeholder="Choose one, or fill in the details below",
                     help="Saved in the [databases] section of .streamlit/secrets.toml (see the README).")
    if not st.session_state.get("db_saved"):
        connection_fields()

    if st.session_state.get("db_tables") is None:
        if st.button("Connect", type="primary", icon=":material/power:"):
            try:
                with st.spinner("Connecting..."):
                    conn = form_connection()
                    st.session_state.db_tables = databases.list_tables(conn)
                st.session_state.db_connected = conn
            except SOURCE_ERRORS as e:
                st.error(f"Couldn't connect: {e}", icon=":material/error:")
                return
            st.rerun(scope="fragment")
        st.caption("Read-only: the app only runs queries that read data, and undoes anything else.")
        return

    conn = st.session_state.db_connected
    tables = st.session_state.db_tables
    st.success(f"Connected to {conn.describe()}: {len(tables):,} tables and views.", icon=":material/check_circle:")
    mode = st.segmented_control("Load", ["Table", "Query"], key="db_mode", required=True)
    table, sql = "", ""
    if mode == "Table":
        if not tables:
            st.info("No tables found: write a query instead.", icon=":material/info:")
        if st.session_state.get("db_pick") not in tables:
            st.session_state.pop("db_pick", None)
        table = st.selectbox("Table", tables, key="db_pick") or ""
    else:
        sql = st.text_area("SQL query", key="db_sql", height=140,
                           placeholder="SELECT region, SUM(amount) AS sales\nFROM orders\nGROUP BY region",
                           help="One read-only query: SELECT, WITH, SHOW, DESCRIBE or EXPLAIN.")
    limit = st.number_input("At most this many rows", 1, databases.MAX_ROW_LIMIT, step=10_000, key="db_limit",
                            help="Rows beyond this aren't loaded. Large tables are best summarised with a query.")
    with st.container(horizontal=True, vertical_alignment="center"):
        load = st.button("Load data", type="primary", icon=":material/download:", disabled=not (table or sql.strip()))
        st.button("Change connection", icon=":material/edit:", type="tertiary", on_click=db_forget_tables)
    if load:
        load_remote({"kind": "database", "conn": conn, "table": table if mode == "Table" else "",
                     "sql": sql if mode == "Query" else "", "limit": int(limit),
                     "saved": st.session_state.get("db_saved")})


# ── Pasting a table ──────────────────────────────────────────────────────────
def prepare_paste_form():
    source = current_source("paste")
    st.session_state.paste_text = source["text"] if source else ""


@st.dialog("Paste a table", width="large")
def paste_dialog():
    text = st.text_area(
        "Table", key="paste_text", height=260,
        placeholder="Copy cells from Excel, Google Sheets or a web page and paste them here.\n\n"
        "CSV text and Markdown tables work too.",
        help="The first line must be the column names.",
    )
    if st.button("Use this data", type="primary", icon=":material/check:", disabled=not text.strip()):
        try:
            df = sources.normalise(sources.read_pasted(text))
        except (sources.SourceError, ValueError) as e:
            st.error(f"Couldn't read the table: {e}", icon=":material/error:")
            return
        use_data({"kind": "paste", "text": text}, df, {})
        st.rerun()


# ── The sidebar's data section ───────────────────────────────────────────────
SOURCE_BUTTONS = {  # kind -> (label, icon, prepare, dialog)
    "link": ("Link", ":material/link:", prepare_link_form, link_dialog),
    "api": ("API", ":material/api:", prepare_api_form, api_dialog),
    "database": ("Database", ":material/database:", prepare_db_form, database_dialog),
    "paste": ("Paste", ":material/content_paste:", prepare_paste_form, paste_dialog),
}
SOURCE_HELP = {
    "link": "A Google Sheet, or a file on Google Drive, Dropbox, OneDrive, GitHub or the web.",
    "api": "Live data from a web API that returns JSON or CSV.",
    "database": "A table or query from PostgreSQL, MySQL, BigQuery or Snowflake.",
    "paste": "Cells copied from a spreadsheet or a web page.",
}


def source_buttons(key_prefix=""):
    """The Link / API / Database / Paste buttons, two per row. Opens the chosen dialog."""
    chosen = None
    kinds = list(SOURCE_BUTTONS)
    for n, row in enumerate((kinds[:2], kinds[2:])):
        for col, kind in zip(grid(2, 100, f"{key_prefix}sources_{n}"), row):
            label, icon, prepare, _ = SOURCE_BUTTONS[kind]
            if col.button(label, icon=icon, on_click=prepare, key=f"{key_prefix}open_{kind}",
                          width="stretch", help=SOURCE_HELP[kind]):
                chosen = kind
    if chosen:
        SOURCE_BUTTONS[chosen][3]()


def remote_panel(source):
    meta = st.session_state.get("source_meta", {})
    kind = source["kind"]
    with st.container(border=True):
        st.markdown(f"{REMOTE_KINDS[kind]} **{describe_source(source)}**")
        if kind == "link":
            st.caption(source["url"] if len(source["url"]) <= 60 else source["url"][:57] + "...")
            show_file_options(source)
        rows = len(st.session_state.raw_df)
        pages = f" from {meta['pages']} pages" if meta.get("pages", 1) > 1 else ""
        if meta.get("fetched_at"):
            st.caption(f"{rows:,} rows{pages} · loaded at {local_time(meta['fetched_at'])}"
                       + (" · no new data" if meta.get("unchanged") else ""))
        for note in meta.get("notes", []):
            st.caption(note)
        st.button("Refresh now", icon=":material/refresh:", on_click=refresh_source, width="stretch")
        interval = AUTO_REFRESH[st.selectbox(
            "Auto-refresh", list(AUTO_REFRESH), key="source_auto_refresh",
            help="Load the data again on a schedule while this page is open. Charts, statistics "
            "and cleaning update; your choices are kept when the columns stay the same.",
        )]
        label, _, prepare, dialog = SOURCE_BUTTONS[kind]
        c1, c2 = st.columns(2)
        if c1.button("Edit", icon=":material/edit:", on_click=prepare, type="tertiary", key="edit_source"):
            dialog()
        c2.button("Disconnect", icon=":material/link_off:", on_click=clear_source, type="tertiary")
    if st.session_state.get("source_error"):
        st.warning(f"The last refresh failed, so this is the earlier data: {st.session_state.source_error}",
                   icon=":material/warning:")
    if interval:
        auto_refresh(interval)


def show_file_options(source):
    """Sheet / header row / ZIP member widgets for a file from a link; re-reads it when they change."""
    key = ("link", hashlib.sha1(source["content"]).hexdigest())
    try:
        options = file_options_widgets(key, source["name"], source["content"])
    except SOURCE_ERRORS as e:
        st.error(f"Couldn't read the file: {e}", icon=":material/error:")
        return
    if options == source.get("options", {}) and st.session_state.get("file_id", (None,))[0] == "link":
        return
    try:
        df, note = read_file(key, source["name"], tuple(sorted(options.items())), source["content"])
    except SOURCE_ERRORS as e:
        st.error(f"Couldn't read the file with these settings: {e}", icon=":material/error:")
        return
    source = {**source, "options": options}
    meta = {**st.session_state.get("source_meta", {}), "notes": [note] if note else []}
    use_data(source, df, meta, refresh=False)
    st.rerun()


def upload_panel(upload):
    """Reading options for an uploaded file, then the data. Returns False if it can't be read."""
    if st.session_state.get("src_file") != upload.file_id:
        reset_file_widgets()  # a new file: its sheets, tables, ... are different
        st.session_state.src_file = upload.file_id
    content = upload.getvalue()
    try:
        options = file_options_widgets(upload.file_id, upload.name, content)
        file_id = (upload.file_id, tuple(sorted(options.items())))
        if st.session_state.get("file_id") != file_id:
            df, note = read_file(upload.file_id, upload.name, file_id[1], content)
            set_dataset(file_id, upload.name, df)
            st.session_state.file_note = note
    except SOURCE_ERRORS as e:
        clear_dataset()
        st.error(f"Couldn't read this file: {e}", icon=":material/error:")
        return False
    if st.session_state.get("file_note"):
        st.caption(st.session_state.file_note)
    return True


# ── Project files ────────────────────────────────────────────────────────────
# A project (.automator) holds the data (as it was before any quality fixes),
# the filled-in copy, and the user's choices: quality fixes, widget settings,
# the dashboard and the model settings. No URLs, passwords or pickled
# objects: the model is trained again when the project is opened.
PROJECT_SKIP = ("mdl_run", "mdl_last_prediction", "mdl_auto", "mdl_in_", "mdl_form", "mdl_view")


def project_state():
    ss = st.session_state
    source = ss.get("source") or {}
    widgets = {k: v for k, v in ss.items()
               if isinstance(k, str) and k.startswith(WIDGET_PREFIXES) and not k.startswith(PROJECT_SKIP)}
    run = ss.get(MODEL_RUN)
    model = None
    if run is not None and run["config"]["token"][1] == ss.dataset:
        model = {k: v for k, v in run["config"].items() if k != "token"}
    return {
        "name": ss.file_name,
        "source_kind": source.get("kind", "file"),
        "dataset": ss.dataset,
        "clean_info": ss.get("clean_info"),
        "quality_fixes": [list(f) for f in ss.get("quality_fixes", [])],
        "widgets": project.keep_safe(widgets),
        "dashboard": project.keep_safe({"items": [{k: v for k, v in item.items() if k != "id"}
                                                  for item in dash_items()]}).get("items", []),
        "dashboard_settings": project.keep_safe({k: ss[k] for k in DASH_SETTINGS if k in ss}),
        "model": project.keep_safe(model) if model else None,
    }


def project_menu():
    loaded = st.session_state.get("raw_df") is not None
    with st.popover("Project", icon=":material/folder:", width="stretch",
                    help="Save everything (data, fixes, cleaning, settings, dashboard and model "
                    "settings) in one file, and open it again later."):
        if loaded:
            state = project_state()
            base = st.session_state.get("raw_base")
            raw = st.session_state.raw_df if base is None else base
            cleaned = st.session_state.cleaned_df
            st.download_button(
                "Save project", lambda: project.to_bytes(state, raw, cleaned),
                file_name=f"{safe_name(st.session_state.file_name)}.{project.EXTENSION}",
                mime="application/zip", icon=":material/save:", type="primary", width="stretch",
                key="project_save", on_click="ignore",
                help="Models aren't saved in the file: they're trained again when it's opened.",
            )
        st.file_uploader("Open a project", type=[project.EXTENSION],
                         key=f"project_upload_{st.session_state.get('project_key', 0)}", on_change=open_project)
        error = st.session_state.pop("project_error", None)
        if error:
            st.error(error, icon=":material/error:")


def open_project():
    import hashlib

    key = f"project_upload_{st.session_state.get('project_key', 0)}"
    upload = st.session_state.get(key)
    st.session_state.project_key = st.session_state.get("project_key", 0) + 1  # empty the uploader
    if upload is None:
        return
    content = upload.getvalue()
    try:
        manifest, raw, cleaned = project.from_bytes(content)
    except project.ProjectError as e:
        st.session_state.project_error = f"Couldn't open the project: {e}"
        return
    except Exception:
        st.session_state.project_error = "Couldn't open the project: the file is damaged."
        return
    ss = st.session_state
    name = str(manifest.get("name") or upload.name)[:200]
    set_source({"kind": "project", "name": name})
    set_dataset(("project", hashlib.sha1(content).hexdigest()), name, raw)

    fixes = manifest.get("quality_fixes")
    fixes = [tuple(f) for f in fixes if isinstance(f, list) and len(f) == 2 and f[0] in quality.FIXES] \
        if isinstance(fixes, list) else []
    if fixes:
        fixed, applied = quality.replay(raw, fixes)
        if applied:
            ss.raw_base, ss.quality_fixes, ss.raw_df = raw, applied, fixed
    info = manifest.get("clean_info")
    if cleaned is not None and isinstance(info, dict) and info.get("method") in CLEAN_METHODS:
        ss.cleaned_df = cleaned
        ss.clean_info = {"method": info["method"], "columns": list(info.get("columns") or [])}
        ss.dataset = "Cleaned" if manifest.get("dataset") == "Cleaned" else "Original"

    widgets = manifest.get("widgets")
    for k, v in (widgets.items() if isinstance(widgets, dict) else ()):
        if k.startswith(WIDGET_PREFIXES) and not k.startswith(PROJECT_SKIP):
            try:
                ss[k] = tuple(v) if k.startswith("filt_range_") and isinstance(v, list) else v
            except Exception:  # a key Streamlit won't let us set: leave it at its default
                continue
    ss.dash_items = []
    for item in valid_items(manifest.get("dashboard")):
        if all(c in ss.raw_df.columns for c in item_columns(item)):
            add_to_dashboard(item, toast=False)
    settings = manifest.get("dashboard_settings")
    for k, v in (settings.items() if isinstance(settings, dict) else ()):
        if k in DASH_SETTINGS:
            ss[k] = v
    model = manifest.get("model")
    if isinstance(model, dict) and model.get("target") in ss.raw_df.columns:
        ss.project_retrain = model
    st.toast(f"Opened {name}.", icon=":material/folder_open:")


def retrain_project_model(df, token):
    """The project's model, trained again on the opened data."""
    model = st.session_state.pop("project_retrain", None)
    if model is None:
        return
    try:
        config = {
            "token": token, "target": model["target"], "task": model["task"],
            "features": tuple(c for c in model["features"] if c in df.columns),
            "models": tuple(model["models"]), "test_size": float(model["test_size"]),
            "tune": bool(model["tune"]), "balance": bool(model.get("balance", False)),
        }
    except (KeyError, TypeError, ValueError):
        return
    if not config["features"] or not config["models"]:
        return
    error = run_training(df, config)
    if error:
        st.warning(f"The project's model couldn't be trained again. {error}", icon=":material/warning:")


# ── Sidebar ──────────────────────────────────────────────────────────────────
def sidebar():
    """Data source, cleaning and dataset choice. Returns True when data is loaded."""
    with st.sidebar:
        st.title(":material/precision_manufacturing: The Automator", anchor=False)
        st.caption("Load data, clean it, explore it, and train models on it.")
        theme_switch()

        # the key changes to empty the uploader when data comes from elsewhere
        upload = st.file_uploader(
            "Upload a file", type=sources.UPLOAD_TYPES, key=f"upload_{st.session_state.get('upload_key', 0)}",
            help="CSV or TSV, Excel (every sheet), JSON or JSON lines, Parquet, a ZIP with one of "
            "these in it, or a SQLite database.",
        )
        st.caption("Or load data from")
        source_buttons()
        project_menu()

        source = st.session_state.get("source")
        if upload is not None:
            if source:
                clear_source()
            if not upload_panel(upload):
                return False
        elif source and source["kind"] in REMOTE_KINDS:
            remote_panel(source)
            if st.session_state.get("raw_df") is None:
                return False
        elif source and source["kind"] == "paste":
            if st.session_state.get("file_id", (None,))[0] != "paste":
                use_data(source, sources.normalise(sources.read_pasted(source["text"])), {})
            st.info(f"Using pasted data ({len(st.session_state.raw_df):,} rows).", icon=":material/content_paste:")
            st.button("Close pasted data", on_click=clear_source, icon=":material/close:")
        elif source and source["kind"] == "project":
            if st.session_state.get("raw_df") is None:
                clear_source()
                return False
            st.info(f"Opened project: {source['name']}.", icon=":material/folder_open:")
            st.button("Close project", on_click=clear_source, icon=":material/close:")
        elif source and source["kind"] == "sample":
            if st.session_state.get("file_id") != "sample":
                set_dataset("sample", "Sample sales data", sample_dataset())
            st.info("Using the sample dataset.", icon=":material/science:")
            st.button("Close sample data", on_click=use_sample, args=(False,), icon=":material/close:")
        else:
            clear_dataset()
            return False

        cleaning_panel()
        filter_panel()
        return True


def reset_cleaning():
    st.session_state.cleaned_df = None
    st.session_state.dataset = "Original"


def cleaning_panel():
    raw = st.session_state.raw_df
    cleaned = st.session_state.cleaned_df

    st.divider()
    st.subheader("Cleaning", anchor=False)
    missing = raw.isna().sum()
    n_missing = int(missing.sum())

    if cleaned is not None:
        remaining = int(cleaned.isna().sum().sum())
        st.success(f"{n_missing - remaining:,} missing values filled in.", icon=":material/check_circle:")
        info = st.session_state.get("clean_info", {})
        if info:
            st.caption(f"{info['method']} · {len(info['columns'])} column{'s' * (len(info['columns']) != 1)}")
        dropped = [c for c in raw.columns if c not in cleaned.columns]
        if dropped:
            st.caption(f"Removed (over half empty, or one known value): {', '.join(map(str, dropped))}")
        unfilled = [c for c in info.get("columns", []) if c in cleaned.columns and cleaned[c].isna().any()]
        if unfilled:
            st.warning(f"Couldn't fill: {', '.join(map(str, unfilled))}", icon=":material/warning:")
        st.radio(
            "Analyse",
            ["Original", "Cleaned"],
            key="dataset",
            horizontal=True,
            help="Which version of the data the tabs use.",
        )
        st.button("Change cleaning settings", on_click=reset_cleaning, icon=":material/tune:")
        return

    st.session_state.dataset = "Original"
    if n_missing == 0:
        st.info("No missing values: nothing to clean.", icon=":material/check:")
        return

    with_missing = [c for c in raw.columns if missing[c] > 0]
    st.write(f"**{n_missing:,}** missing values in **{len(with_missing)}** columns.")
    method_label = st.radio(
        "Method",
        list(CLEAN_METHODS),
        key="clean_method",
        horizontal=True,
        help="**Smart fill** predicts each missing value from the other columns with a "
        "machine-learning model. Columns that are over half empty, or have only one known "
        "value, are removed instead.\n\n**Quick fill** uses each column's median (numbers) "
        "or most common value (text). Instant, but ignores how columns relate.",
    )
    # pre-select what can sensibly be filled: not IDs, free text or empty columns
    default = [
        c for c in with_missing
        if missing[c] < len(raw) and not looks_like_id(raw, c) and not looks_like_free_text(raw, c)
    ]
    columns = st.multiselect(
        "Columns to fill",
        with_missing,
        default=default,
        key="clean_cols",
        format_func=lambda c: f"{c} ({missing[c]:,} missing)",
        help="Columns with missing values. IDs, free text (names, comments) and empty "
        "columns aren't selected by default: their values can't be predicted.",
    )
    if st.button(
        "Fill missing values",
        type="primary",
        icon=":material/auto_fix_high:",
        disabled=not columns,
    ):
        method = CLEAN_METHODS[method_label]
        with st.spinner("Filling missing values..."):
            try:
                st.session_state.cleaned_df = clean_data(
                    data_fingerprint(raw), method, tuple(columns), raw
                )
            except Exception as e:
                st.error(f"Cleaning failed: {e}")
                return
        st.session_state.clean_info = {"method": method_label, "columns": list(columns)}
        st.session_state.dataset = "Cleaned"
        st.rerun()


def base_data():
    """The original or cleaned data, before the row filters."""
    if st.session_state.dataset == "Cleaned" and st.session_state.get("cleaned_df") is not None:
        return st.session_state.cleaned_df
    return st.session_state.raw_df


def current_data():
    """The DataFrame the tabs analyse, and a token identifying it for caching."""
    df = base_data()
    specs = st.session_state.get("active_filters") or []
    sig = filters.signature(specs)
    token = (str(st.session_state.file_id), st.session_state.dataset, st.session_state.get("data_version", 0), sig)
    if sig:
        df = filtered_rows(token, _df=df, _specs=specs)
    return df, token


@st.cache_data(show_spinner=False, max_entries=8)
def filtered_rows(token, _df, _specs):
    return filters.apply(_df, _specs)


# ── Row filters ──────────────────────────────────────────────────────────────
# Chosen in the sidebar (keys filt_*), they apply to every tab. The filters
# are rebuilt from the widgets in each run and kept in active_filters.
def filter_panel():
    df = base_data()
    st.divider()
    st.subheader("Filter rows", anchor=False)
    columns = [c for c in df.columns if not df[c].isna().all()]
    chosen = st.multiselect(
        "Filter by", columns, key="filt_columns", placeholder="Choose columns",
        help="Keep only the rows you want: every tab (and the dashboard and model) then uses them.",
    )
    specs = []
    for col in chosen:
        i = list(df.columns).index(col)
        spec = filter_widget(df, col, i)
        if spec is not None and filters.active(spec):
            specs.append(spec)
    st.session_state.active_filters = specs
    if chosen:
        st.button("Clear filters", icon=":material/filter_alt_off:", on_click=clear_filters, key="filters_clear")


@st.cache_data(show_spinner=False, max_entries=256)
def filter_info(token, col, _series):
    """(kind, bounds or choices) of a column's filter: cached, as reading text dates is slow."""
    kind = filters.kind_of(_series)
    if kind in ("range", "dates"):
        return kind, filters.bounds(_series)
    if kind == "values":
        return kind, filters.choices(_series)
    return kind, None


def filter_widget(df, col, i):
    series = df[col]
    token = (str(st.session_state.file_id), st.session_state.dataset, st.session_state.get("data_version", 0))
    kind, info = filter_info(token, col, series)
    label = str(col)
    if kind == "range":
        limits = info
        if limits is None:
            st.caption(f"{label}: only one value")
            return None
        low, high = st.slider(label, limits[0], limits[1], value=limits, key=f"filt_range_{i}")
        if (low, high) == limits:
            return None  # the whole range: no filter
        return {"column": col, "kind": "range", "low": low, "high": high}
    if kind == "dates":
        limits = info
        if limits is None:
            st.caption(f"{label}: only one date")
            return None
        picked = st.date_input(label, value=limits, min_value=limits[0], max_value=limits[1], key=f"filt_dates_{i}")
        if not isinstance(picked, (tuple, list)) or len(picked) != 2 or tuple(picked) == limits:
            return None
        return {"column": col, "kind": "dates", "start": picked[0], "end": picked[1]}
    if kind == "values":
        options = info
        values = st.multiselect(label, options, key=f"filt_values_{i}", placeholder="All values",
                                format_func=str)
        return {"column": col, "kind": "values", "values": values}
    text = st.text_input(label, key=f"filt_text_{i}", placeholder="Contains...")
    return {"column": col, "kind": "contains", "text": text}


def clear_filters():
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("filt_"):
            del st.session_state[key]
    st.session_state.active_filters = []


def filter_note():
    """"Filtered: ..." in words, or "" when no filters are on."""
    specs = st.session_state.get("active_filters") or []
    return "; ".join(filters.describe(spec) for spec in specs)


# ── Pages ────────────────────────────────────────────────────────────────────
def landing_page():
    st.title("The Automator", anchor=False)
    st.markdown("##### Load your data and get statistics, charts and predictive models in seconds, without writing code.")
    st.write("")

    steps = [
        (":material/upload_file:", "1. Load", "Upload a CSV, Excel, JSON or Parquet file, or connect a Google "
         "Sheet, an API or a database."),
        (":material/auto_fix_high:", "2. Clean", "Fill in missing values automatically with a machine-learning imputer."),
        (":material/insights:", "3. Explore", "Browse an overview, 7 kinds of statistics, 26 charts and 14 outlier detection methods."),
        (":material/model_training:", "4. Predict & share", "Train and compare machine-learning models, and "
         "share your findings as an interactive dashboard."),
    ]
    # two pairs, so the steps show 4, 2 + 2 or 1 per row, never 3 + 1; a pair
    # (380px) is always wide enough for its two steps side by side (2 x 180px)
    for n, pair in enumerate(grid(2, 380, "steps")):
        with pair:
            for col, (icon, title, text) in zip(grid(2, 180, f"steps_{n}"), steps[2 * n:2 * n + 2]):
                with col.container(border=True):
                    st.markdown(f"### {icon}")
                    st.markdown(f"**{title}**")
                    st.caption(text)

    st.write("")
    with st.container(key="landing_actions"):
        st.button(
            "Try it with sample data",
            type="primary",
            icon=":material/science:",
            on_click=use_sample,
            args=(True,),
        )
        st.caption("A small made-up sales dataset, with a few missing values to clean.")
        st.write("")
        st.markdown("**Or load your own data from**")
        source_buttons(key_prefix="landing_")
        st.caption("Or upload a file in the sidebar (on a phone, open it with » at the top left): "
                   "CSV, TSV, Excel (any sheet), JSON, Parquet, ZIP or SQLite.")


def overview_tab(df, token):
    summary, totals = column_summary(token, df)
    n_rows, n_cols = df.shape
    n_numeric = int((summary["Type"] == "Number").sum())
    missing_pct = totals["missing_cells"] / max(n_rows * n_cols, 1) * 100

    cols = grid(5, 140, "kpis_overview")
    cols[0].metric("Rows", f"{n_rows:,}", border=True)
    cols[1].metric("Columns", f"{n_cols:,}", border=True)
    cols[2].metric("Numeric columns", f"{n_numeric:,}", border=True)
    cols[3].metric(
        "Missing values",
        f"{totals['missing_cells']:,}",
        help=f"{missing_pct:.1f}% of all cells",
        border=True,
    )
    cols[4].metric("Duplicate rows", f"{totals['duplicate_rows']:,}", border=True)
    if totals["missing_cells"]:
        st.caption(f"{missing_pct:.1f}% of all cells are missing. Fill them in from the sidebar.")

    st.subheader("Columns", anchor=False)
    st.dataframe(
        summary,
        column_config={
            "Missing (%)": st.column_config.ProgressColumn(
                "Missing (%)", format="%.1f%%", min_value=0, max_value=100
            ),
            "Unique values": st.column_config.NumberColumn(format="%d"),
        },
    )

    st.subheader("Data preview", anchor=False)
    if n_rows > PREVIEW_ROWS:
        st.caption(f"First {PREVIEW_ROWS:,} of {n_rows:,} rows.")
    st.dataframe(df.head(PREVIEW_ROWS))


# ── Insights: data quality and findings ─────────────────────────────────────
SEVERITY_BADGES = {"fix": ":orange-badge[Should fix]", "check": ":blue-badge[Worth a look]",
                   "info": ":gray-badge[Good to know]"}
MAX_FINDINGS_SHOWN = 15


@st.cache_data(show_spinner="Checking the data...", max_entries=16)
def quality_report(token, _df):
    return quality.check(_df)


@st.cache_data(show_spinner="Looking for patterns...", max_entries=16)
def find_insights(token, _df):
    return insights.find(_df)


def apply_quality_fixes(fixes):
    """Make raw_df the original data with these (fix, column) applied."""
    base = st.session_state.get("raw_base")
    if base is None:
        base = st.session_state.raw_df
    before = list(st.session_state.raw_df.columns)
    df, applied = quality.replay(base, fixes)
    if applied:
        st.session_state.raw_base = base
        st.session_state.quality_fixes = applied
    else:
        st.session_state.pop("raw_base", None)
        st.session_state.pop("quality_fixes", None)
    st.session_state.raw_df = df
    st.session_state.data_version = st.session_state.get("data_version", 0) + 1
    # the filled-in copy and the model were made from the data before the fix
    had_cleaned = st.session_state.get("cleaned_df") is not None
    reset_cleaning()
    st.session_state.pop("clean_info", None)
    for key in (MODEL_RUN, "mdl_last_prediction"):
        st.session_state.pop(key, None)
    if list(df.columns) != before:
        # a column was removed or put back: choices made for the old columns are reset
        for key in list(st.session_state.keys()):
            if isinstance(key, str) and key.startswith(WIDGET_PREFIXES):
                del st.session_state[key]
    prune_dashboard(df)
    if had_cleaned:
        st.toast("The data changed, so fill in the missing values again if you need to.",
                 icon=":material/info:")


def fix_issues(issues):
    done = list(st.session_state.get("quality_fixes", []))
    apply_quality_fixes(done + [(i.fix, i.column) for i in issues])


def undo_fix(index):
    done = list(st.session_state.get("quality_fixes", []))
    apply_quality_fixes(done[:index] + done[index + 1:])


def describe_fix(fix, column):
    label = {
        "placeholders_to_missing": "Placeholders made empty", "to_number": "Converted to numbers",
        "to_date": "Converted to dates", "trim": "Spaces trimmed", "merge_variants": "Spellings merged",
        "negative_to_missing": "Negative values made empty", "over_120_to_missing": "Ages over 120 made empty",
        "drop_column": "Column removed", "drop_duplicates": "Duplicate rows removed",
    }.get(fix, fix)
    return label if column is None else f"{label}: **{column}**"


def insights_tab(df, token):
    left, right = split("insights")
    with left:
        quality_section()
    with right:
        findings_section(df, token)


def quality_section():
    raw = st.session_state.raw_df
    st.subheader("Data quality", anchor=False)
    st.caption("Problems that can mislead the analysis, with a fix where one is safe. "
               "Fixes change the original data; you can undo them.")
    issues = quality_report((str(st.session_state.file_id), st.session_state.get("data_version", 0)), raw)
    done = st.session_state.get("quality_fixes", [])
    counts = quality.summary(issues)
    if issues:
        st.markdown(" · ".join(f"{SEVERITY_BADGES[s]} **{counts[s]}**" for s in ("fix", "check", "info")))

    to_fix = quality.fixable(issues)
    if len(to_fix) > 1:
        st.button(f"Fix all {len(to_fix)}", type="primary", icon=":material/auto_fix_high:",
                  on_click=fix_issues, args=(to_fix,), key="quality_fix_all",
                  help="Applies every fix marked Should fix.")
    if done:
        with st.expander(f"Applied fixes ({len(done)})", icon=":material/history:"):
            for n, (fix, column) in enumerate(done):
                row = st.columns([4, 1], vertical_alignment="center")
                row[0].markdown(describe_fix(fix, column))
                row[1].button("Undo", key=f"quality_undo_{n}", on_click=undo_fix, args=(n,),
                              icon=":material/undo:")
            st.button("Undo all", key="quality_undo_all", on_click=apply_quality_fixes, args=([],),
                      icon=":material/restart_alt:")
    if not issues:
        st.success("No problems found.", icon=":material/check_circle:")
        return
    for n, issue in enumerate(issues):
        with st.container(border=True):
            st.markdown(f"{SEVERITY_BADGES[issue.severity]} **{issue.title}**")
            st.markdown(issue.detail)
            if issue.examples:
                st.caption("For example: " + ", ".join(f"`{e}`" for e in issue.examples))
            if issue.fix:
                st.button(issue.fix_label or "Fix", key=f"quality_fix_{n}", on_click=fix_issues,
                          args=([issue],), icon=":material/build:")


def findings_section(df, token):
    st.subheader("Findings", anchor=False)
    note = " (the filled-in copy)" if st.session_state.dataset == "Cleaned" else ""
    st.caption(f"Patterns in the data{note}, in plain words. They show what goes together, "
               "not what causes what.")
    found = find_insights(token, df)
    if not found:
        st.info("Nothing stands out. Findings need at least 10 rows and some numeric or "
                "category columns.", icon=":material/search_off:")
        return
    st.markdown("\n".join(f"- {i.text}  \n  _{i.statistic}_" for i in found[:MAX_FINDINGS_SHOWN]))
    if len(found) > MAX_FINDINGS_SHOWN:
        st.caption(f"The {MAX_FINDINGS_SHOWN} strongest of {len(found)} findings.")
    dashboard_button({"kind": "insights", "title": "Key findings", "width": "full"}, "dash_add_insights")
    download_csv(pd.DataFrame([{"Finding": i.text.replace("**", ""), "Evidence": i.statistic} for i in found]),
                 "findings", key="dl_findings", index=False, label="Download findings")


def statistics_tab(df, token):
    c1, c2, c3 = grid(3, 220, "stat_fields")
    stat_type = c1.selectbox("Statistic", list(STAT_TYPES), key="stat_type")
    spec = STAT_TYPES[stat_type]
    metric_names = c2.multiselect(
        "Metrics", list(spec["metrics"]), key=f"stat_metrics_{stat_type}", placeholder="All metrics"
    )
    numeric_only = stat_type in NUMERIC_ONLY_TYPES
    col_options = column_options(df, "numeric") if numeric_only else df.columns.tolist()
    columns = c3.multiselect(
        "Columns",
        col_options,
        key=f"stat_cols_{stat_type}",
        placeholder="All numeric columns" if numeric_only else "All columns",
    )
    st.caption(spec["help"])

    # None = every metric
    metric_cols = None
    if metric_names:
        # metrics can share columns (e.g. Min/Max and Five-Number Summary)
        metric_cols = list(dict.fromkeys(c for name in metric_names for c in spec["metrics"][name]))

    result = compute_stats(token, spec["func"], df)
    name = stat_type.lower().replace(" & ", "_").replace(" ", "_")

    if stat_type == "Multivariate Relationships":
        show_relationships(result, metric_names, metric_cols, columns, name)
    elif stat_type == "Frequency Analysis":
        show_frequencies(result, metric_cols, columns, name)
    else:
        show_table(result, metric_cols, columns, name)
    title = stat_type + (f": {', '.join(metric_names)}" if metric_names else "")
    dashboard_button({"kind": "stat", "stat_type": stat_type, "metrics": tuple(metric_names),
                      "columns": tuple(columns), "title": title, "width": "full"}, key="dash_add_stat")


def pick_metrics(table, metric_cols, keep=()):
    # Keep the requested metric columns (plus any identifying columns)
    if metric_cols is None:
        return table
    return table[[*keep, *(c for c in metric_cols if c in table.columns)]]


def show_table(table, metric_cols, columns, name):
    # tables with one row per dataset column
    if columns:
        table = table.loc[[c for c in columns if c in table.index]]
    table = pick_metrics(table, metric_cols)
    if table.empty:
        st.info("No results for this selection.", icon=":material/info:")
        return
    st.dataframe(rounded(table))
    download_csv(table, name, key=f"dl_{name}")


def show_frequencies(table, metric_cols, columns, name):
    # one row per (column, value)
    if columns:
        table = table[table["Column"].isin(columns)]
    table = pick_metrics(table, metric_cols, keep=("Column", "Value"))
    if table.empty:
        st.info("No values to count for this selection.", icon=":material/info:")
        return
    st.caption(f"{len(table):,} rows")
    st.dataframe(rounded(table, 2), hide_index=True)
    download_csv(table, name, key=f"dl_{name}", index=False)


def show_relationships(result, metric_names, metric_cols, columns, name):
    pairs, crosstabs = result["pairs"], result["crosstabs"]
    if columns:
        pairs = pairs[pairs["Column 1"].isin(columns) | pairs["Column 2"].isin(columns)]
        crosstabs = {k: v for k, v in crosstabs.items() if k[0] in columns or k[1] in columns}

    want_pairs = not metric_names or any(m != "Crosstab" for m in metric_names)
    want_crosstabs = not metric_names or "Crosstab" in metric_names

    if want_pairs:
        st.markdown("**Numeric column pairs**")
        if pairs.empty:
            st.info("Correlation and covariance need at least two numeric columns.", icon=":material/info:")
        else:
            # strongest relationships first
            pairs = pairs.sort_values("Pearson", key=lambda s: s.abs(), ascending=False, na_position="last")
            st.caption("Sorted by the strength of the Pearson correlation; click a header to re-sort.")
            table = pick_metrics(pairs, metric_cols, keep=("Column 1", "Column 2"))
            st.dataframe(
                rounded(table),
                hide_index=True,
                column_config={
                    m: st.column_config.NumberColumn(help="From -1 to 1: strength and direction of the relationship")
                    for m in ("Pearson", "Spearman", "Kendall")
                },
            )
            download_csv(table, name, key=f"dl_{name}", index=False)

    if want_crosstabs:
        st.markdown("**Crosstabs**")
        if not crosstabs:
            st.info(
                "Crosstabs need at least two categorical columns with "
                f"2-{descriptive_stats.CROSSTAB_MAX_CATEGORIES} categories each.",
                icon=":material/info:",
            )
        for i, ((col_a, col_b), table) in enumerate(crosstabs.items()):
            with st.expander(f"{col_a} × {col_b}", expanded=i == 0):
                st.dataframe(table)


def visualize_tab(df, token):
    left, right = split("viz")

    with left:
        category = st.selectbox("Category", list(VIZ_CHARTS), key="viz_category")
        chart = st.selectbox("Chart", list(VIZ_CHARTS[category]), key=f"viz_chart_{category}")
        func_name, inputs, description = VIZ_CHARTS[category][chart]
        st.caption(description)

        chosen = []
        for i, (label, kind) in enumerate(inputs):
            options = column_options(df, kind)
            key = f"viz_{func_name}_{label}"
            if kind == "numeric_multi":
                default = [c for c in options if not looks_like_id(df, c)][:4]
                chosen.append(tuple(st.multiselect(label, options, default=default, key=key)))
            else:
                index = default_index(df, options, i, kind, label)
                chosen.append(st.selectbox(label, options, index=index, key=key))

    with right:
        if any(c is None for c in chosen):
            st.info(f"This dataset has no suitable columns for a {chart.lower()}.", icon=":material/info:")
            return
        singles = [(label, col) for (label, kind), col in zip(inputs, chosen) if kind != "numeric_multi"]
        picked = [col for _, col in singles]
        if len(set(picked)) < len(picked):
            labels = " / ".join(label for label, _ in singles)
            st.info(f"Choose a different column for each of {labels}.", icon=":material/info:")
            return
        kind, output = render_chart(token, func_name, tuple(chosen), current_theme(), df)
        if kind == "error":
            st.warning(f"Couldn't draw this chart: {output}", icon=":material/warning:")
            return
        elif kind == "plotly":
            st.plotly_chart(output, key=f"plotly_{func_name}")
        else:
            st.image(output)
        with st.container(horizontal=True):
            if kind == "image":
                st.download_button(
                    "Download PNG",
                    output,
                    file_name=f"{func_name}.png",
                    mime="image/png",
                    icon=":material/download:",
                    key=f"dl_png_{func_name}",
                )
            dashboard_button({"kind": "chart", "func": func_name, "columns": tuple(chosen),
                              "title": chart_title(chart, chosen)}, key=f"dash_add_{func_name}")


# ── Pivot ────────────────────────────────────────────────────────────────────
PIVOT_CHARTS = ("Auto", "Bar", "Line", "Heatmap")
PIVOT_TABLE_ROWS = 1000


@st.cache_data(show_spinner="Summarising...", max_entries=32)
def pivot_result(token, spec, _df):
    from modules import pivot

    s = dict(spec)
    try:
        return pivot.build(_df, s["rows"], s["values"], s["agg"], split=s.get("split"), period=s.get("period"),
                           show=s.get("show", "Values"), totals=s.get("totals", True)), None
    except pivot.PivotError as e:
        return None, str(e)


def pivot_spec(item):
    """The settings of a pivot dashboard item, as a hashable tuple."""
    p = dict(item.get("params") or ())
    return (("rows", tuple(p.get("rows") or ())), ("values", tuple(p.get("values") or ())),
            ("agg", p.get("agg", "Sum")), ("split", p.get("split")), ("period", p.get("period")),
            ("show", p.get("show", "Values")), ("totals", bool(p.get("totals", True))),
            ("chart", p.get("chart", "Auto")))


def default_group(df):
    """A column worth grouping by: a date, else a category with a handful of values."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) and df[col].notna().any():
            return col
    few = [c for c in df.columns if not looks_like_id(df, c) and 2 <= df[c].nunique() <= MAX_CATEGORICAL_NUMERIC_VALUES
           and not pd.api.types.is_float_dtype(df[c])]
    text = [c for c in few if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])]
    return (text or few or list(df.columns))[0]


def default_measure(df, rows):
    """A numeric column worth summing or averaging: many distinct values, not an ID."""
    for col in column_options(df, "numeric"):
        if col not in rows and not looks_like_id(df, col) and df[col].nunique() > MAX_CATEGORICAL_NUMERIC_VALUES:
            return col
    return None


def pivot_settings(df):
    from modules import pivot

    columns = list(df.columns)
    rows = st.multiselect("Group by", columns, default=[default_group(df)], key="pvt_rows",
                          help="One row per value (or combination of values) of these columns.")
    period = None
    if any(pd.api.types.is_datetime64_any_dtype(df[c]) for c in rows):
        date_col = next(c for c in rows if pd.api.types.is_datetime64_any_dtype(df[c]))
        suggested = pivot.suggest_period(df[date_col])
        period = st.segmented_control("Dates by", list(pivot.PERIODS), default=suggested, key="pvt_period") \
            or suggested
    values = st.multiselect(
        "Values", [pivot.ROW_COUNT] + [c for c in columns if c not in rows],
        default=[default_measure(df, rows) or pivot.ROW_COUNT], key="pvt_values",
        help=f"The columns to summarise. **{pivot.ROW_COUNT}** counts the rows in each group.",
    )
    only_count = values in ([], [pivot.ROW_COUNT])
    agg = st.selectbox("Summary", list(pivot.AGGREGATIONS), key="pvt_agg", disabled=only_count,
                       help="How the values of each group are combined. Sum, Average and Median need numbers.")
    split_options = [None] + [c for c in columns if c not in rows and df[c].nunique() <= 200]
    split = st.selectbox("Split into columns by", split_options, key="pvt_split",
                         format_func=lambda c: "Nothing" if c is None else str(c),
                         help="Turn the values of this column into columns (a cross-tab). Needs one value.")
    show = st.radio("Show", pivot.SHOW, horizontal=True, key="pvt_show",
                    help="Shares need Sum, Count or Number of rows; **% of row** also needs a split.")
    chart = st.segmented_control("Chart", PIVOT_CHARTS, default="Auto", key="pvt_chart") or "Auto"
    totals = st.toggle("Total row", value=True, key="pvt_totals")
    return (("rows", tuple(rows)), ("values", tuple(values)), ("agg", "Count" if only_count else agg),
            ("split", split), ("period", period), ("show", show), ("totals", totals), ("chart", chart))


def pivot_headline(result, spec):
    """One sentence about the biggest and smallest group."""
    from modules import pivot

    table = pivot.without_total(result)
    if result.split is not None or len(table) < 2 or result.by_time:
        return ""
    value = result.values[0]
    numbers = pd.to_numeric(table[value], errors="coerce")
    if numbers.isna().all():
        return ""
    top, bottom = numbers.idxmax(), numbers.idxmin()
    name = lambda i: " · ".join(str(table.loc[i, c]) for c in result.rows)  # noqa: E731
    pct = spec["show"] != "Values"
    fmt = (lambda v: f"{v:.1f}%") if pct else forecaster._fmt
    text = f"**{name(top)}** has the highest {value.lower() if pct else value} ({fmt(numbers[top])})"
    text += f" and **{name(bottom)}** the lowest ({fmt(numbers[bottom])})"
    if not pct and numbers[bottom] > 0 and numbers[top] / numbers[bottom] >= 1.5:
        text += f": {numbers[top] / numbers[bottom]:.1f} times as much"
    return text + "."


def pivot_figure(result, spec, theme):
    from modules import pivot

    table = pivot.without_total(result)
    return vizualize(theme).pivot_chart(table, result.rows, result.values, spec["chart"], result.by_time,
                                        percent=spec["show"] != "Values")


def pivot_tab(df, token):
    left, right = split("pivot")
    with left:
        spec_tuple = pivot_settings(df)
    spec = dict(spec_tuple)
    with right:
        if not spec["rows"]:
            st.info("Choose at least one column to group by.", icon=":material/arrow_back:")
            return
        result, error = pivot_result(token, spec_tuple, df)
        if error:
            st.info(f"Can't summarise this way: {error}", icon=":material/info:")
            return
        headline = pivot_headline(result, spec)
        if headline:
            st.markdown(headline)
        for note in result.notes:
            st.caption(note)
        table = result.table
        fmt = "%.1f%%" if spec["show"] != "Values" else None
        config = {c: st.column_config.NumberColumn(format=fmt or "localized") for c in result.values}
        shown = table.head(PIVOT_TABLE_ROWS)
        st.dataframe(shown, hide_index=True, column_config=config, height=min(38 + 35 * len(shown), 420))
        if len(table) > PIVOT_TABLE_ROWS:
            st.caption(f"First {PIVOT_TABLE_ROWS:,} of {len(table):,} rows shown; the download has them all.")
        if len(pivot_without_total(result)) >= 1:
            st.plotly_chart(pivot_figure(result, spec, current_theme()), key="pivot_chart")
        title = pivot_title(spec)
        with st.container(horizontal=True):
            download_csv(table, f"pivot_{safe_name('_'.join(map(str, spec['rows'])))}", key="dl_pivot",
                         index=False, label="Download table")
            dashboard_button(pivot_item(spec_tuple, title), key="dash_add_pivot")


def pivot_without_total(result):
    from modules import pivot

    return pivot.without_total(result)


def pivot_title(spec):
    values = [v for v in spec["values"]] or ["Number of rows"]
    what = ", ".join(map(str, values)) if values != ["Number of rows"] else "Rows"
    agg = "" if values == ["Number of rows"] else f"{spec['agg']} of "
    title = f"{agg}{what} by {', '.join(map(str, spec['rows']))}"
    if spec.get("split") is not None:
        title += f" and {spec['split']}"
    return title


def pivot_item(spec_tuple, title):
    from modules import pivot

    spec = dict(spec_tuple)
    used = [*spec["rows"], *(v for v in spec["values"] if v != pivot.ROW_COUNT)]
    if spec["split"] is not None:
        used.append(spec["split"])
    return {"kind": "pivot", "title": title, "columns": tuple(used), "params": spec_tuple, "width": "full"}


def pivot_blocks(card, item, df, token, theme):
    from modules.dashboard import Block

    spec_tuple = pivot_spec(item)
    result, error = pivot_result(token, spec_tuple, df)
    if error:
        card.skipped = f"Can't summarise this way: {error}"
        return
    spec = dict(spec_tuple)
    if len(pivot_without_total(result)):
        card.blocks.append(Block("plotly", pivot_figure(result, spec, theme)))
    caption = pivot_headline(result, spec).replace("**", "")
    card.blocks.append(Block("table", result.table.head(DASH_PIVOT_ROWS), caption=caption))


# ── Forecast ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, max_entries=16)
def forecast_dates(token, _df):
    return forecaster.date_columns(_df)


@st.cache_data(show_spinner=False, max_entries=32)
def forecast_periods(token, col, _df):
    dates = forecaster.as_dates(_df, col)
    return forecaster.periods_for(dates), forecaster.suggest_period(dates)


@st.cache_data(show_spinner="Forecasting...", max_entries=16)
def forecast_result(token, spec, _df):
    s = dict(spec)
    try:
        history, notes = forecaster.series(_df, s["date"], s["value"], s["how"], s["period"])
        name = "Rows" if s["value"] == forecaster.ROW_COUNT else str(s["value"])
        result = forecaster.forecast(history, s["period"], s["horizon"], name)
    except forecaster.ForecastError as e:
        return None, str(e)
    result.notes = notes
    return result, None


def forecast_spec(item):
    p = dict(item.get("params") or ())
    return (("date", p.get("date")), ("value", p.get("value", forecaster.ROW_COUNT)), ("how", p.get("how", "Sum")),
            ("period", p.get("period", "Month")), ("horizon", int(p.get("horizon", 12))))


def period_label(dates, period):
    dates = pd.Series(pd.to_datetime(dates))
    if period == "Quarter":
        return (dates.dt.year.astype(str) + " Q" + dates.dt.quarter.astype(str)).tolist()
    return dates.dt.strftime({"Year": "%Y", "Month": "%Y-%m"}.get(period, "%Y-%m-%d")).tolist()


def forecast_settings(df, token):
    dates = forecast_dates(token, df)
    if not dates:
        st.info("No date column found. Forecasts need a column of dates (or years). If your dates are "
                "split over several columns, or written in an unusual way, combine or convert them first.",
                icon=":material/event_busy:")
        return None
    date_col = st.selectbox("Date column", dates, key="fc_date")
    measures = [c for c in column_options(df, "numeric") if not looks_like_id(df, c) and c != date_col]
    default = forecaster.default_value(df, measures)
    options = [forecaster.ROW_COUNT] + measures
    value = st.selectbox("What to forecast", options, index=options.index(default) if default in options else 0,
                         key="fc_value", help=f"**{forecaster.ROW_COUNT}** forecasts how many rows (orders, "
                         "visits...) each period will have.")
    counting = value == forecaster.ROW_COUNT
    hows = ["Sum", "Average"]
    how = st.radio("Per period", hows, index=hows.index(forecaster.default_how(value)), horizontal=True,
                   key=f"fc_how_{options.index(value)}", disabled=counting,
                   help="**Sum** for amounts that add up (sales, units); **Average** for levels (prices, "
                   "temperatures).")
    allowed, suggested = forecast_periods(token, date_col, df)
    i = list(df.columns).index(date_col)
    period = st.segmented_control("Period", allowed, default=suggested, key=f"fc_period_{i}") or suggested
    horizon = st.slider(f"{period}s ahead", 1, forecaster.MAX_HORIZON[period],
                        forecaster.DEFAULT_HORIZON[period], key=f"fc_horizon_{period}")
    return (("date", date_col), ("value", value), ("how", "Sum" if counting else how), ("period", period),
            ("horizon", horizon))


def forecast_table(result):
    table = result.forecast.copy()
    table.insert(0, result.period, period_label(table.pop("Date"), result.period))
    return table.rename(columns={"Low": "Low (80% range)", "High": "High (80% range)"})


def forecast_figure(result, theme):
    return vizualize(theme).forecast_chart(result.history, result.forecast, result.value_name, result.test,
                                           show_last=max(48, 4 * len(result.forecast)))


def forecast_tab(df, token):
    left, right = split("forecast")
    with left:
        spec_tuple = forecast_settings(df, token)
        if spec_tuple:
            st.caption("Five simple methods are tested on the most recent periods, and the one that predicted "
                       "them best makes the forecast. It continues the patterns in the data; it can't know "
                       "about events that haven't happened before.")
    if spec_tuple is None:
        return
    spec = dict(spec_tuple)
    with right:
        result, error = forecast_result(token, spec_tuple, df)
        if error:
            st.info(f"Can't forecast this: {error}", icon=":material/info:")
            return
        st.markdown(forecaster.summary(result, spec["how"]))
        unit = result.period.lower()
        future, recent = result.forecast["Forecast"], result.history.iloc[-len(result.forecast):]
        cols = grid(3, 140, "kpis_forecast")
        cols[0].metric(f"Next {unit}", forecaster._fmt(future.iloc[0]), border=True)
        if spec["how"] == "Sum":
            change = (future.sum() - recent.sum()) / abs(recent.sum()) * 100 if recent.sum() else None
            cols[1].metric(f"Next {len(future)} {unit}s", forecaster._fmt(future.sum()),
                           f"{round(change) + 0:+d}% vs the last {len(recent)}" if change is not None else None, border=True)
        else:
            change = (future.mean() - recent.mean()) / abs(recent.mean()) * 100 if recent.mean() else None
            cols[1].metric(f"Average, next {len(future)} {unit}s", forecaster._fmt(future.mean()),
                           f"{round(change) + 0:+d}% vs the last {len(recent)}" if change is not None else None, border=True)
        best = result.errors.iloc[0]
        cols[2].metric("Typical error", f"{best['Error %']:.0f}%" if pd.notna(best["Error %"]) else "n/a",
                       help=f"How far off {result.method.lower()} was, on average, on the last "
                       f"{len(result.test)} {unit}s (which it didn't see).", border=True)
        st.plotly_chart(forecast_figure(result, current_theme()), key="forecast_chart")
        for note in result.notes:
            st.caption(note)
        with st.expander("How the method was chosen", icon=":material/rule:"):
            st.caption(f"Each method forecast the last {len(result.test)} {unit}s from the data before them. "
                       "The smallest average error wins.")
            st.dataframe(result.errors, hide_index=True, column_config={
                "Average error": st.column_config.NumberColumn(format="localized"),
                "Error %": st.column_config.NumberColumn(format="%.1f%%")})
        table = forecast_table(result)
        with st.expander("Forecast table", icon=":material/table:"):
            st.dataframe(table, hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="localized") for c in table.columns[1:]})
        title = f"Forecast of {result.value_name}" + (" (average)" if spec["how"] == "Average" else "")
        used = [spec["date"]] + ([] if spec["value"] == forecaster.ROW_COUNT else [spec["value"]])
        with st.container(horizontal=True):
            download_csv(table, f"forecast_{safe_name(result.value_name)}", key="dl_forecast", index=False,
                         label="Download forecast")
            dashboard_button({"kind": "forecast", "title": title, "columns": tuple(used), "params": spec_tuple,
                              "width": "full"}, key="dash_add_forecast")


def forecast_blocks(card, item, df, token, theme):
    from modules.dashboard import Block

    spec_tuple = forecast_spec(item)
    result, error = forecast_result(token, spec_tuple, df)
    if error:
        card.skipped = f"Can't forecast this: {error}"
        return
    card.blocks.append(Block("text", forecaster.summary(result, dict(spec_tuple)["how"])))
    card.blocks.append(Block("plotly", forecast_figure(result, theme)))
    card.blocks.append(Block("table", forecast_table(result)))


OUTLIER_FAMILIES = {
    "Per column": "per_column",
    "Across columns": "multi_column",
}
# rows shown in the table of outlier rows
MAX_OUTLIER_ROWS_SHOWN = 1000


def outlier_param_widget(method, name, spec):
    label, default, low, high, step, help_text = spec
    key = f"out_{method}_{name}"
    if name == "metric":
        return st.selectbox(label, KNN_METRICS, key=key, help=help_text)
    if isinstance(default, int):
        return st.number_input(label, int(low), int(high), int(default), int(step), key=key, help=help_text)
    return st.slider(label, float(low), float(high), float(default), float(step), key=key, help=help_text)


def outliers_tab(df, token):
    numeric = column_options(df, "numeric")
    if not numeric:
        st.info("Outlier detection needs at least one numeric column.", icon=":material/info:")
        return

    left, right = split("outliers")
    with left:
        family_label = st.radio(
            "Approach",
            list(OUTLIER_FAMILIES),
            key="out_family",
            horizontal=True,
            help="Per column: each value is compared with the rest of its column. "
            "Across columns: each row is compared with the other rows using all the chosen "
            "columns together, so it also finds unusual combinations of ordinary values.",
        )
        family = OUTLIER_FAMILIES[family_label]
        methods = [m for m, spec in OUTLIER_METHODS.items() if spec["family"] == family]
        method = st.selectbox("Method", methods, key=f"out_method_{family}")
        spec = OUTLIER_METHODS[method]
        st.caption(spec["help"])

        default_cols = [c for c in numeric if not looks_like_id(df, c)][:8] or numeric[:8]
        columns = st.multiselect("Columns", numeric, default=default_cols, key=f"out_cols_{family}")
        params = {name: outlier_param_widget(method, name, p) for name, p in spec["params"].items()}

    with right:
        if not columns:
            st.info("Choose at least one numeric column.", icon=":material/info:")
            return
        status, result = detect_outliers(token, method, tuple(columns), tuple(sorted(params.items())), df)
        if status == "error":
            st.warning(f"Couldn't run {method}: {result}", icon=":material/warning:")
            return
        show_outlier_result(df, result, family)
        if family == "multi_column" and len(result.columns) >= 2:
            chart_columns = (st.session_state.get("out_chart_x"), st.session_state.get("out_chart_y"))
        else:
            chart_columns = (None, st.session_state.get("out_chart_col"))
        dashboard_button({"kind": "outliers", "method": method, "columns": tuple(columns),
                          "params": tuple(sorted(params.items())), "chart_columns": chart_columns,
                          "title": f"Outliers: {method}", "width": "full"}, key="dash_add_outliers")


def unused_name(name, existing):
    """name, or name with a suffix if the data already has a column called that."""
    existing = set(map(str, existing))
    candidate, n = name, 2
    while candidate in existing:
        candidate, n = f"{name} ({n})", n + 1
    return candidate


def show_outlier_result(df, result, family):
    is_outlier = result.is_outlier
    n_checked = int(result.evaluated.sum())
    n_out = int(is_outlier.sum())

    c1, c2, c3 = grid(3, 140, "kpis_outliers")
    c1.metric("Rows checked", f"{n_checked:,}", border=True)
    c2.metric("Outlier rows", f"{n_out:,}", border=True)
    c3.metric("Share of rows", f"{n_out / max(n_checked, 1):.1%}", border=True)
    st.caption(f"Threshold: {result.threshold}.")
    skipped = len(df) - n_checked
    if skipped:
        st.caption(
            f"{skipped:,} rows have missing values in "
            f"{'the chosen columns' if family == 'multi_column' else 'every chosen column'} "
            "and weren't checked. Fill in missing values from the sidebar to include them."
        )

    if family == "per_column" and len(result.columns) > 1:
        st.markdown("**Outliers per column**")
        st.dataframe(
            result.summary(),
            column_config={
                "Outliers (%)": st.column_config.ProgressColumn(
                    "Outliers (%)", format="%.1f%%", min_value=0, max_value=100
                )
            },
        )

    # chart: a column against the row number (per column), or two of the
    # chosen columns against each other (across columns)
    cols = result.columns
    if family == "multi_column" and len(cols) >= 2:
        cx, cy = grid(2, 160, "outlier_axes")
        x_col = cx.selectbox("Chart X", cols, index=0, key="out_chart_x")
        y_col = cy.selectbox("Chart Y", cols, index=1, key="out_chart_y")
    else:
        x_col = None
        y_col = st.selectbox("Chart column", cols, key="out_chart_col")
    chart_outliers = is_outlier if family == "multi_column" else result.flags[y_col]
    st.plotly_chart(
        vizualize(current_theme()).outlier_overview(df, chart_outliers, x_col, y_col),
        key="outlier_chart",
    )

    if n_out == 0:
        st.success("No outliers found with these settings.", icon=":material/check_circle:")
        return

    st.markdown("**Outlier rows**")
    table = df[is_outlier].copy()
    score_col = unused_name("Outlier score", table.columns)
    table.insert(0, score_col, result.score[is_outlier].round(4))
    if family == "per_column":
        flagged = result.flags[is_outlier]
        names = np.array([str(c) for c in flagged.columns], dtype=object)
        table.insert(1, unused_name("Flagged in", table.columns),
                     [", ".join(names[row]) for row in flagged.to_numpy(dtype=bool)])
    table = table.sort_values(score_col, ascending=False)
    if len(table) > MAX_OUTLIER_ROWS_SHOWN:
        st.caption(f"The {MAX_OUTLIER_ROWS_SHOWN:,} highest-scoring of {len(table):,} outlier rows.")
    st.dataframe(table.head(MAX_OUTLIER_ROWS_SHOWN))

    d1, d2 = grid(2, 220, "outlier_downloads")
    download_csv(table, "outlier_rows", key="dl_outliers", index=False,
                 label="Download outlier rows", container=d1)
    download_csv(df[~is_outlier], "data_without_outliers", key="dl_without_outliers", index=False,
                 label="Download data without outliers", container=d2)


# ── Model tab ────────────────────────────────────────────────────────────────
TASK_LABELS = {
    "classification": "Classification",
    "regression": "Regression",
}
DIAGNOSIS_STYLE = {
    "good": (st.success, ":material/check_circle:"),
    "overfit": (st.warning, ":material/warning:"),
    "underfit": (st.warning, ":material/warning:"),
    "no_signal": (st.error, ":material/error:"),
}
MODEL_RUN = "mdl_run"  # session key of the last training run


def model_settings(df, token):
    """The settings column. Returns the training config, or None until a target is chosen."""
    target = st.selectbox(
        "Column to predict",
        df.columns.tolist(),
        index=None,
        key="mdl_target",
        placeholder="Choose the target column",
        help="The model learns to predict this column from the other columns.",
    )
    if target is None:
        suggestions = target_suggestions(token, df)
        if suggestions:
            st.caption("Suggested:")
            with st.container(horizontal=True, gap="small"):
                for col, reason in suggestions:
                    st.button(str(col), key=f"suggest_target_{col}", help=f"{col}: {reason}.",
                              on_click=st.session_state.__setitem__, args=("mdl_target", col))
        return None
    plan, detected = feature_plan(token, target, df)

    numeric_target = detected == "regression" or modeltrainer.as_number(df[target]).notna().mean() > 0.95
    tasks = list(TASK_LABELS) if numeric_target else ["classification"]
    task = st.radio(
        "Problem type",
        tasks,
        index=tasks.index(detected),
        format_func=TASK_LABELS.get,
        key=f"mdl_task_{target}",
        horizontal=True,
        help="Classification predicts a category (e.g. yes / no, a species). "
        "Regression predicts a number (e.g. a price). Picked automatically from the target's values.",
    )
    n_values = df[target].nunique()
    st.caption(
        f"Predicting which of {n_values:,} values {target} takes." if task == "classification"
        else f"Predicting the value of {target}."
    )

    usable = plan.index.tolist()
    features = st.multiselect(
        "Feature columns",
        usable,
        default=plan.index[plan["Default"]].tolist(),
        key=f"mdl_features_{target}",
        placeholder="Choose the columns to learn from",
        help="The columns the model learns from. ID columns, free text, near-empty columns and "
        "columns that would give the answer away are left out by default.",
    )
    with st.expander("How columns are used"):
        st.dataframe(plan[["Use"]].rename_axis("Column"), height=min(35 * len(plan) + 38, 320))

    model_names = list(modeltrainer.MODELS[task])
    models = st.multiselect(
        "Models to compare",
        model_names,
        default=model_names,
        key=f"mdl_models_{task}",
        help="\n\n".join(f"**{name}**: {spec[2]}" for name, spec in modeltrainer.MODELS[task].items()),
    )
    test_pct = st.slider(
        "Test rows",
        10, 40, 20, 5,
        format="%d%%",
        key="mdl_test_size",
        help="Share of rows held back to test the models on data they haven't seen.",
    )
    tune = st.toggle(
        "Tune the best model",
        key="mdl_tune",
        help="Searches for better settings for the winning model (how deep its trees grow, "
        "how strongly it's regularised...) with cross-validation. Slower.",
    )
    balance = task == "classification" and st.toggle(
        "Balance the classes",
        key=f"mdl_balance_{target}",
        help="Gives rare values of the target more weight while learning, so the model doesn't just "
        "predict the common ones. Useful when one class is much rarer (e.g. fraud, churn). "
        "k-nearest neighbours can't be weighted.",
    )
    return {
        "token": token,
        "target": target,
        "task": task,
        "features": tuple(features),
        "models": tuple(models),
        "test_size": test_pct / 100,
        "tune": tune,
        "balance": bool(balance),
    }


@st.cache_data(show_spinner=False, max_entries=8)
def target_suggestions(token, _df):
    return modeltrainer.suggest_targets(_df)


def auto_setup(df, token):
    """The Auto button: choose the target (if none is chosen) and every
    setting from the data, then train (see model_tab)."""
    target = st.session_state.get("mdl_target")
    picked = None
    if target is None:
        suggestions = target_suggestions(token, df)
        if not suggestions:
            st.session_state.mdl_auto_error = (
                "No column looks like something to predict: every column is an ID, a date, free text, "
                "mostly empty, or has a single value.")
            return
        target, reason = suggestions[0]
        picked = f"**{target}** to predict ({reason}). Choose another in **Column to predict** if you meant another one."
        st.session_state.mdl_target = target
    plan, _ = feature_plan(token, target, df)
    auto = modeltrainer.auto_settings(df, target, plan)
    task = auto["task"]
    st.session_state[f"mdl_task_{target}"] = task
    st.session_state[f"mdl_features_{target}"] = auto["features"]
    st.session_state[f"mdl_models_{task}"] = auto["models"]
    st.session_state.mdl_test_size = round(auto["test_size"] * 100)
    st.session_state.mdl_tune = auto["tune"]
    if task == "classification":
        st.session_state[f"mdl_balance_{target}"] = auto["balance"]
    st.session_state.mdl_auto = {"target": target, "reasons": ([picked] if picked else []) + auto["reasons"]}
    st.session_state.mdl_auto_train = True


def run_training(df, config):
    with st.status("Training models...", expanded=True) as status:
        bar = st.progress(0.0)

        def progress(fraction, message):
            bar.progress(min(fraction, 1.0))
            status.update(label=message)

        try:
            result = modeltrainer.train(
                df, config["target"], list(config["features"]), config["task"], list(config["models"]),
                test_size=config["test_size"], tune=config["tune"], progress=progress,
                balance=config.get("balance", False),
            )
        except modeltrainer.TrainingError as e:
            status.update(label="Couldn't train", state="error")
            st.session_state.pop(MODEL_RUN, None)
            return f"Couldn't train: {e}"
        status.update(label=f"Trained in {result.seconds:.1f} s", state="complete", expanded=False)
    previous = st.session_state.get(MODEL_RUN)
    run_id = previous["id"] + 1 if previous else 1
    st.session_state[MODEL_RUN] = {"id": run_id, "config": config, "result": result,
                                   "auto": st.session_state.pop("mdl_auto", None)}
    return None


def model_tab(df, token):
    left, right = split("model")
    with left:
        with st.container(border=True):
            st.button("Auto: choose and train", type="primary", icon=":material/auto_awesome:", width="stretch",
                      on_click=auto_setup, args=(df, token), key="auto_model_button")
            st.caption("Picks the column to predict (if you haven't), the columns to learn from, the models "
                       "and how to test them for this data, then trains them and keeps the best. You can "
                       "change any setting afterwards.")
        config = model_settings(df, token)
        ready = config is not None and config["features"] and config["models"]
        train_clicked = st.button(
            "Train models",
            icon=":material/model_training:",
            disabled=not ready,
            width="stretch",
        )
        auto_clicked = st.session_state.pop("mdl_auto_train", False)
        if not auto_clicked:
            st.session_state.pop("mdl_auto", None)  # only kept for the run it explains
        train_clicked = (train_clicked or auto_clicked) and ready
        if config is not None and not config["features"]:
            st.caption("Choose at least one feature column.")
        elif config is not None and not config["models"]:
            st.caption("Choose at least one model.")

    with right:
        auto_error = st.session_state.pop("mdl_auto_error", None)
        if auto_error:
            st.error(auto_error, icon=":material/error:")
            return
        error = run_training(df, config) if train_clicked else None
        if error:
            st.error(error, icon=":material/error:")
            return
        run = st.session_state.get(MODEL_RUN)
        if run is None:
            model_intro(config)
            return
        if run["config"]["token"] != token:
            st.info(
                "The data has changed since this model was trained (a new file, an API refresh, "
                "or a switch between original and cleaned data). Train again to use the current data.",
                icon=":material/info:",
            )
        elif config is not None and config != run["config"]:
            st.info("The settings have changed since this model was trained. "
                    "Click **Train models** to update it.", icon=":material/info:")
        if run.get("auto"):
            with st.expander("Why these settings", icon=":material/auto_awesome:", expanded=bool(train_clicked)):
                st.markdown("Auto chose:\n\n" + "\n".join(f"- {line}" for line in run["auto"]["reasons"]))
        # keyed, so the open tab survives reruns (e.g. clicking Predict)
        results, predict = st.tabs(
            [":material/leaderboard: Results", ":material/online_prediction: Predict"],
            key="mdl_view", on_change="rerun",
        )
        if results.open is not False:
            with results:
                show_model_results(run["result"])
        if predict.open is not False:
            with predict:
                prediction_panel(run["result"], run["id"])


def model_intro(config):
    if config is None:
        st.info("Choose the column you want to predict to get started.", icon=":material/arrow_back:")
    st.markdown(
        "**How it works**\n\n"
        "1. Pick the column to predict and the columns to learn from, or click **Auto** to have "
        "them, and the other settings, chosen for you.\n"
        "2. Several models are trained on most of the rows, and tested on the rest, "
        "which they haven't seen.\n"
        "3. The best one is kept: see how accurate it is, which columns matter most, and whether "
        "it overfits.\n"
        "4. Use it to predict new rows, one at a time or a whole CSV, or download it."
    )


def model_metric(column, name, value, baseline, task):
    lower_is_better = name in modeltrainer.LOWER_IS_BETTER
    shown = "–" if not np.isfinite(value) else (f"{value:,.4g}" if lower_is_better else f"{value:.3f}")
    delta = None
    if np.isfinite(value) and np.isfinite(baseline):
        diff = value - baseline
        delta = f"{diff:+,.4g}" if lower_is_better else f"{diff:+.3f}"
    column.metric(
        name, shown, delta=delta, delta_color="inverse" if lower_is_better else "normal",
        help=modeltrainer.METRICS[task][name], border=True,
    )


def show_model_results(result):
    task, main = result.task, result.main_metric
    show, icon = DIAGNOSIS_STYLE[result.diagnosis.status]
    show(
        f"**{result.model_name}{' (tuned)' if result.tuned_params else ''}** is the best model: "
        f"{main} {result.test_score:.3f} on {result.n_test:,} test rows "
        f"(baseline {result.baseline[main]:.3f}).\n\n"
        f"**{result.diagnosis.title}.** {result.diagnosis.advice}",
        icon=icon,
    )

    names = list(modeltrainer.METRICS[task])
    for column, name in zip(grid(len(names), 140, "kpis_model"), names):
        model_metric(column, name, result.metrics[name], result.baseline[name], task)
    st.caption("Scores on the test rows. The small figures show the difference from the baseline "
               "(green is better).")

    details = [f"Trained on {result.n_train:,} rows, tested on {result.n_test:,}."]
    if result.compared_on < result.n_train:
        details.append(f"Models were compared on a sample of {result.compared_on:,} training rows; "
                       f"the best was then trained on all of them.")
    if result.n_dropped:
        details.append(f"{result.n_dropped:,} rows with no {result.target} value were left out.")
    st.caption(" ".join(details))
    for note in result.notes:
        st.caption(note)
    if result.tuned_params:
        st.caption("Tuned settings: " + ", ".join(
            f"{k.removeprefix('model__')} = {v:.4g}" if isinstance(v, float) else f"{k.removeprefix('model__')} = {v}"
            for k, v in result.tuned_params.items()))

    st.markdown("**Model comparison**")
    board = result.leaderboard
    st.dataframe(
        rounded(board, 3),
        hide_index=True,
        column_config={
            main: st.column_config.ProgressColumn(main, format="%.3f", min_value=0, max_value=1),
            "Training time (s)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(f"Scores on the test rows, best first. A big gap between {main} on the test and the "
               "training rows means the model overfits.")

    viz = vizualize(current_theme())
    frame = result.test_frame
    c1, c2 = grid(2, 340, "model_charts")
    if task == "classification":
        c1.plotly_chart(viz.confusion_matrix(frame["Actual"], frame["Predicted"]), key="model_chart_cm")
        if len(result.classes) == 2:
            positive = result.classes[1]
            actual_positive = frame["Actual"].astype(str).to_numpy() == str(positive)
            if 0 < actual_positive.sum() < len(actual_positive):
                c2.plotly_chart(viz.roc_curve(actual_positive, result.test_proba[:, 1], positive), key="model_chart_roc")
        else:
            with c2:
                st.markdown("**Scores per class**")
                st.dataframe(
                    modeltrainer.per_class_scores(result),
                    hide_index=True,
                    column_config={
                        name: st.column_config.NumberColumn(name, format="%.2f")
                        for name in ("Precision", "Recall", "F1")
                    },
                )
                st.caption("Precision: of the rows predicted as a class, the share that are. "
                           "Recall: of the rows in a class, the share found.")
    else:
        c1.plotly_chart(viz.predicted_vs_actual(frame["Actual"], frame["Predicted"]), key="model_chart_pva")
        c2.plotly_chart(viz.residuals(frame["Actual"], frame["Predicted"]), key="model_chart_res")
    st.plotly_chart(viz.feature_importance(result.importance), key="model_chart_imp")
    st.caption("Importance: how much the test score drops when a column's values are shuffled. "
               "Near zero means the model barely uses the column.")

    dashboard_button({"kind": "model", "title": f"Predicting {result.target}", "width": "full"},
                     key="dash_add_model")
    d1, d2 = grid(2, 220, "model_downloads")
    download_csv(frame, "test_predictions", key="dl_test_predictions", index=False,
                 label="Download test predictions", container=d1)
    d2.download_button(
        "Download model",
        lambda: model_bytes(result),
        file_name=f"model_{safe_name(result.target)}.joblib",
        mime="application/octet-stream",
        icon=":material/download:",
        key="dl_model",
        help="The model with its preprocessing, saved with joblib. Serve it as a prediction API "
        "with `python backend/serve_model.py <file>.joblib` (see the README), or load it in "
        "Python with joblib.load() with this app's backend folder on the path.",
    )


def safe_name(name):
    return "".join(ch if ch.isalnum() else "_" for ch in str(name)).strip("_") or "target"


def model_bytes(result):
    import joblib

    buffer = io.BytesIO()
    joblib.dump(
        {"pipeline": result.pipeline, "features": list(result.plan.index), "plan": result.plan,
         "target": result.target, "task": result.task, "classes": result.classes},
        buffer,
    )
    return buffer.getvalue()


def prediction_panel(result, run_id):
    st.markdown("**Predict one row**")
    st.caption("Fill in the feature values. They start at the most typical value of each column.")
    data = st.session_state.raw_df if st.session_state.cleaned_df is None else st.session_state.cleaned_df
    with st.form(f"mdl_form_{run_id}", border=True):
        values = {}
        columns = grid(3, 200, "predict_inputs")
        for i, (col, kind) in enumerate(result.plan["Kind"].items()):
            source = data[col] if col in data.columns else pd.Series(dtype=object)
            key = f"mdl_in_{run_id}_{i}"
            with columns[i % 3]:
                values[col] = feature_input(col, kind, source, key)
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/online_prediction:")
    if submitted:
        # kept, so the answer stays on screen when something else reruns the page
        st.session_state.mdl_last_prediction = (run_id, modeltrainer.predict(result, pd.DataFrame([values])), values)
    last = st.session_state.get("mdl_last_prediction")
    if last is not None and last[0] == run_id:
        out = last[1]
        prediction = out["Prediction"].iloc[0]
        if result.task == "regression":
            st.metric(f"Predicted {result.target}", f"{prediction:,.4g}", border=True)
        else:
            st.metric(f"Predicted {result.target}", str(prediction),
                      help="The class with the highest probability.", border=True)
            probabilities = out.iloc[0][[f"P({c})" for c in result.classes]]
            probabilities.index = [str(c) for c in result.classes]
            st.plotly_chart(vizualize(current_theme()).class_probabilities(probabilities.astype(float)),
                            key="model_chart_proba")
        explain_prediction(result, last[2])

    st.markdown("**Predict a file**")
    upload = st.file_uploader(
        "File with the feature columns", type=PREDICT_TYPES, key=f"predict_upload_{run_id}",
        help="Rows to predict, with the same column names as the training data. "
        "Other columns are kept as they are.",
    )
    if upload is None:
        return
    try:
        new, _ = read_file(upload.file_id, upload.name, (), upload.getvalue())
    except Exception as e:
        st.error(f"Couldn't read this file: {e}", icon=":material/error:")
        return
    missing = modeltrainer.missing_columns(result, new)
    if len(missing) == len(result.plan):
        st.error("None of the feature columns are in this file.", icon=":material/error:")
        return
    if missing:
        st.warning(f"Missing columns, treated as empty: {', '.join(map(str, missing))}. "
                   "Predictions will be less accurate.", icon=":material/warning:")
    predictions = modeltrainer.predict(result, new)
    name = unused_name(f"Predicted {result.target}", new.columns)
    out = new.copy()
    out.insert(0, name, predictions["Prediction"].to_numpy())
    if result.task == "classification":
        out.insert(1, unused_name("Confidence", out.columns), predictions["Confidence"].round(4).to_numpy())
    st.caption(f"{len(out):,} rows predicted." + (f" First {PREVIEW_ROWS:,} shown." if len(out) > PREVIEW_ROWS else ""))
    st.dataframe(out.head(PREVIEW_ROWS), hide_index=True)
    download_csv(out, f"predictions_{safe_name(result.target)}", key="dl_file_predictions", index=False,
                 label="Download predictions")


def plain_number(value, as_percent):
    return f"{value:.0%}" if as_percent else f"{value:,.4g}"


def explain_prediction(result, values):
    """Why the model predicted this: each column's push up or down."""
    try:
        table, base, value, unit = modeltrainer.explain(result, pd.DataFrame([values]))
    except Exception as e:  # an explanation is extra: the prediction is still shown
        st.caption(f"Couldn't explain this prediction: {e}")
        return
    as_percent = result.task == "classification"
    st.markdown("**Why this prediction**")
    moves = []
    for _, row in table.head(3).iterrows():
        if abs(row["Effect"]) < 1e-12:
            continue
        way = "raised" if row["Effect"] > 0 else "lowered"
        size = f"{abs(row['Effect']) * 100:.0f} points" if as_percent else f"{abs(row['Effect']):,.3g}"
        moves.append(f"**{row['Column']}** = {_short_value(row['Value'])} {way} it by {size}")
    start = (f"For a typical row the model gives a {plain_number(base, True)} {unit}; for this row, "
             f"{plain_number(value, True)}." if as_percent else
             f"For a typical row the model predicts **{unit}** = {plain_number(base, False)}; for this row, "
             f"{plain_number(value, False)}.")
    st.markdown(start + (" " + "; ".join(moves) + "." if moves else ""))
    st.plotly_chart(vizualize(current_theme()).prediction_effects(table, as_percent=as_percent),
                    key="model_chart_explain")
    st.caption("Each bar is how much that value moved the prediction away from the typical row "
               "(Shapley values, estimated by swapping the values into typical test rows in random "
               "orders). The bars add up to the difference.")


def _short_value(value, limit=30):
    if isinstance(value, float):
        text = f"{value:,.4g}"
    elif isinstance(value, pd.Timestamp):
        text = value.date().isoformat()
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def feature_input(col, kind, source, key):
    label = str(col)
    if kind == "number":
        numbers = modeltrainer.as_number(source).dropna()
        default = float(numbers.median()) if len(numbers) else 0.0
        whole = len(numbers) and bool(np.all(np.mod(numbers.head(1000), 1) == 0))
        if whole:
            return st.number_input(label, value=int(round(default)), step=1, key=key)
        return st.number_input(label, value=default, format="%.4g", key=key)
    if kind == "date":
        dates = modeltrainer.to_dates(source).dropna()
        default = dates.sort_values().iloc[len(dates) // 2].date() if len(dates) else None
        value = st.date_input(label, value=default, key=key)
        return pd.Timestamp(value) if value is not None else None
    counts = source.dropna().value_counts()
    options = counts.index[:200].tolist()
    if not options:
        return st.text_input(label, key=key)
    return st.selectbox(label, options, index=0, key=key)


# ── Dashboard ────────────────────────────────────────────────────────────────
# The dashboard is a list of items in st.session_state.dash_items: recipes,
# not results ({"kind": "chart", "func": "histo", "columns": ("Revenue",)}...).
# They are drawn with the current data whenever the dashboard is shown or
# exported, so it stays up to date after cleaning, a refresh, or loading a
# newer file with the same columns. Kinds:
#   kpis, columns, sample, text, chart, stat, outliers, model
DASH_KINDS = {
    "kpis": (":material/speed:", "Key figures"),
    "columns": (":material/view_column:", "Column summary"),
    "sample": (":material/table_rows:", "Data sample"),
    "text": (":material/notes:", "Text"),
    "chart": (":material/bar_chart:", "Chart"),
    "stat": (":material/functions:", "Statistics"),
    "outliers": (":material/scatter_plot:", "Outliers"),
    "model": (":material/model_training:", "Model results"),
    "insights": (":material/lightbulb:", "Key findings"),
    "pivot": (":material/pivot_table_chart:", "Pivot table"),
    "forecast": (":material/trending_up:", "Forecast"),
}
DASH_SAMPLE_ROWS = 20
DASH_OUTLIER_ROWS = 20
DASH_MAX_CROSSTABS = 6
DASH_MAX_FINDINGS = 8
DASH_PIVOT_ROWS = 50
LAYOUT_VERSION = 1
# what makes two items the same (title and width are presentation)
DASH_IDENTITY = ("kind", "func", "columns", "stat_type", "metrics", "method", "params", "chart_columns")


def dash_items():
    if "dash_items" not in st.session_state:
        st.session_state.dash_items = []
    return st.session_state.dash_items


def item_identity(item):
    return tuple((k, repr(item.get(k))) for k in DASH_IDENTITY)


def on_dashboard(item):
    if item["kind"] == "text":
        return False
    identity = item_identity(item)
    return any(item_identity(other) == identity for other in dash_items())


def add_to_dashboard(item, toast=True):
    st.session_state.dash_next_id = st.session_state.get("dash_next_id", 0) + 1
    item = {"width": "half", **item, "id": st.session_state.dash_next_id}
    dash_items().append(item)
    if toast:
        st.toast(f"Added to the dashboard: {item['title'] or DASH_KINDS[item['kind']][1]}",
                 icon=":material/dashboard:")


def dashboard_button(item, key, container=st):
    """An "Add to dashboard" button, or a note that the item is already on it."""
    if on_dashboard(item):
        container.button("On the dashboard", icon=":material/check:", key=key, disabled=True,
                         help="Find it in the Dashboard tab.")
    else:
        container.button("Add to dashboard", icon=":material/dashboard_customize:", key=key,
                         on_click=add_to_dashboard, args=(item,),
                         help="Collect charts, tables and results in the Dashboard tab, then download "
                         "them as one interactive HTML file or an Excel workbook.")


def item_columns(item):
    """The data columns an item needs."""
    columns = []
    for col in item.get("columns") or ():
        columns.extend(col if isinstance(col, (tuple, list)) else [col])
    columns.extend(c for c in item.get("chart_columns") or () if c is not None)
    return columns


def prune_dashboard(df):
    """New data: drop items whose columns aren't in it (the rest still apply)."""
    items = dash_items()
    keep = [item for item in items if all(c in df.columns for c in item_columns(item))]
    if len(keep) < len(items):
        st.session_state.dash_pruned = len(items) - len(keep)
    st.session_state.dash_items = keep


def chart_title(chart, columns):
    names = []
    for col in columns:
        names.extend(col if isinstance(col, (tuple, list)) else [col])
    return f"{chart}: {', '.join(map(str, names))}" if names else chart


# ── Drawing items as cards ───────────────────────────────────────────────────
def build_card(item, df, token, theme, run=None):
    """The dashboard.Card for an item, drawn with the current data (run: the
    latest model training run, for model items)."""
    from modules.dashboard import Block, Card

    default_title = "" if item["kind"] == "text" else DASH_KINDS[item["kind"]][1]
    card = Card(title=item.get("title") or default_title, width=item.get("width", "half"))
    missing = [c for c in item_columns(item) if c not in df.columns]
    if missing:
        card.skipped = f"Not in this data: {', '.join(map(str, missing))}."
        return card
    kind = item["kind"]
    if kind == "kpis":
        summary, totals = column_summary(token, df)
        n_rows, n_cols = df.shape
        missing_pct = totals["missing_cells"] / max(n_rows * n_cols, 1) * 100
        card.blocks.append(Block("kpis", [
            ("Rows", f"{n_rows:,}", ""),
            ("Columns", f"{n_cols:,}", ""),
            ("Numeric columns", f"{int((summary['Type'] == 'Number').sum()):,}", ""),
            ("Missing values", f"{totals['missing_cells']:,}", f"{missing_pct:.1f}% of all cells"),
            ("Duplicate rows", f"{totals['duplicate_rows']:,}", ""),
        ]))
    elif kind == "columns":
        summary, _ = column_summary(token, df)
        card.blocks.append(Block("table", summary, index=True))
    elif kind == "sample":
        card.blocks.append(Block("table", df.head(DASH_SAMPLE_ROWS),
                                 caption=f"First {min(DASH_SAMPLE_ROWS, len(df))} of {len(df):,} rows."))
    elif kind == "text":
        card.blocks.append(Block("text", item.get("text", "")))
    elif kind == "chart":
        status, output = render_chart(token, item["func"], tuple(item["columns"]), theme, df)
        if status == "error":
            card.skipped = f"Couldn't draw this chart: {output}"
        else:
            card.blocks.append(Block("plotly" if status == "plotly" else "image", output, caption=item.get("note", "")))
    elif kind == "stat":
        card.blocks.extend(stat_blocks(item, df, token))
        if not card.blocks:
            card.skipped = "No results for this selection."
    elif kind == "outliers":
        outlier_blocks(card, item, df, token, theme)
    elif kind == "model":
        model_blocks(card, token, theme, run)
    elif kind == "pivot":
        pivot_blocks(card, item, df, token, theme)
    elif kind == "forecast":
        forecast_blocks(card, item, df, token, theme)
    elif kind == "insights":
        found = find_insights(token, df)[:DASH_MAX_FINDINGS]
        if found:
            card.blocks.append(Block("text", insights.as_markdown(found)))
        else:
            card.skipped = "No findings for this data."
    return card


def stat_blocks(item, df, token):
    from modules.dashboard import Block

    stat_type = item["stat_type"]
    spec = STAT_TYPES[stat_type]
    metric_names, columns = list(item.get("metrics") or ()), list(item.get("columns") or ())
    metric_cols = list(dict.fromkeys(c for n in metric_names for c in spec["metrics"][n])) if metric_names else None
    result = compute_stats(token, spec["func"], df)
    if stat_type == "Multivariate Relationships":
        blocks = []
        pairs, crosstabs = result["pairs"], result["crosstabs"]
        if columns:
            pairs = pairs[pairs["Column 1"].isin(columns) | pairs["Column 2"].isin(columns)]
            crosstabs = {k: v for k, v in crosstabs.items() if k[0] in columns or k[1] in columns}
        if (not metric_names or any(m != "Crosstab" for m in metric_names)) and not pairs.empty:
            pairs = pairs.sort_values("Pearson", key=lambda s: s.abs(), ascending=False, na_position="last")
            blocks.append(Block("table", rounded(pick_metrics(pairs, metric_cols, keep=("Column 1", "Column 2"))),
                                title="Numeric column pairs", caption="Strongest relationships first."))
        if not metric_names or "Crosstab" in metric_names:
            for (col_a, col_b), table in list(crosstabs.items())[:DASH_MAX_CROSSTABS]:
                blocks.append(Block("table", table, title=f"{col_a} × {col_b}", index=True))
        return blocks
    if stat_type == "Frequency Analysis":
        table = result[result["Column"].isin(columns)] if columns else result
        table = pick_metrics(table, metric_cols, keep=("Column", "Value"))
        return [Block("table", rounded(table, 2))] if not table.empty else []
    table = result.loc[[c for c in columns if c in result.index]] if columns else result
    table = pick_metrics(table, metric_cols)
    return [Block("table", rounded(table), index=True)] if not table.empty else []


def outlier_blocks(card, item, df, token, theme):
    from modules.dashboard import Block

    method, family = item["method"], OUTLIER_METHODS[item["method"]]["family"]
    status, result = detect_outliers(token, method, tuple(item["columns"]), tuple(item["params"]), df)
    if status == "error":
        card.skipped = f"Couldn't run {method}: {result}"
        return
    n_checked, n_out = int(result.evaluated.sum()), int(result.is_outlier.sum())
    card.blocks.append(Block("kpis", [
        ("Rows checked", f"{n_checked:,}", ""),
        ("Outlier rows", f"{n_out:,}", ""),
        ("Share of rows", f"{n_out / max(n_checked, 1):.1%}", ""),
    ], caption=f"{method} on {', '.join(map(str, item['columns']))}. Threshold: {result.threshold}."))
    x_col, y_col = (list(item.get("chart_columns") or ()) + [None, None])[:2]
    if y_col not in result.columns:
        x_col, y_col = (None, result.columns[0]) if family == "per_column" or len(result.columns) < 2 \
            else (result.columns[0], result.columns[1])
    flags = result.is_outlier if family == "multi_column" else result.flags[y_col]
    card.blocks.append(Block("plotly", vizualize(theme).outlier_overview(df, flags, x_col, y_col)))
    if n_out:
        table = df[result.is_outlier].copy()
        score_col = unused_name("Outlier score", table.columns)
        table.insert(0, score_col, result.score[result.is_outlier].round(4))
        table = table.sort_values(score_col, ascending=False).head(DASH_OUTLIER_ROWS)
        card.blocks.append(Block("table", table, title="Most unusual rows",
                                 caption=f"The {len(table):,} highest-scoring of {n_out:,} outlier rows."))


def model_blocks(card, token, theme, run):
    from modules.dashboard import Block

    if run is None:
        card.skipped = "No model trained yet: train one in the Model tab."
        return
    result = run["result"]
    task, main = result.task, result.main_metric
    level = {"good": "ok", "no_signal": "bad"}.get(result.diagnosis.status, "warn")
    text = (f"**{result.model_name}{' (tuned)' if result.tuned_params else ''}** predicts "
            f"**{result.target}** ({TASK_LABELS[task].lower()}): {main} {result.test_score:.3f} on "
            f"{result.n_test:,} test rows (baseline {result.baseline[main]:.3f}).\n\n"
            f"**{result.diagnosis.title}.** {result.diagnosis.advice}")
    card.blocks.append(Block("alert", (level, text)))
    if run["config"]["token"] != token:
        card.blocks.append(Block("note", "Trained on an earlier version of the data."))
    kpis = []
    for name in modeltrainer.METRICS[task]:
        value, base = result.metrics[name], result.baseline[name]
        shown = "–" if not np.isfinite(value) else (
            f"{value:,.4g}" if name in modeltrainer.LOWER_IS_BETTER else f"{value:.3f}")
        kpis.append((name, shown, f"Baseline {base:.3f}" if np.isfinite(base) else ""))
    card.blocks.append(Block("kpis", kpis))
    card.blocks.append(Block("table", rounded(result.leaderboard, 3), title="Model comparison"))
    viz, frame = vizualize(theme), result.test_frame
    if task == "classification":
        card.blocks.append(Block("plotly", viz.confusion_matrix(frame["Actual"], frame["Predicted"])))
        if len(result.classes) == 2:
            positive = result.classes[1]
            actual_positive = frame["Actual"].astype(str).to_numpy() == str(positive)
            if 0 < actual_positive.sum() < len(actual_positive):
                card.blocks.append(Block("plotly", viz.roc_curve(actual_positive, result.test_proba[:, 1], positive)))
    else:
        card.blocks.append(Block("plotly", viz.predicted_vs_actual(frame["Actual"], frame["Predicted"])))
    card.blocks.append(Block("plotly", viz.feature_importance(result.importance),
                             caption="How much the test score drops when a column's values are shuffled."))


# ── Suggested dashboard ──────────────────────────────────────────────────────
def suggested_items(df):
    """A starting dashboard: key figures, a few charts picked from the columns."""
    items = [{"kind": "kpis", "title": "Key figures", "width": "full"},
             {"kind": "insights", "title": "Key findings", "width": "full"}]
    numeric = [c for c in column_options(df, "numeric") if not looks_like_id(df, c)]
    categorical = [c for c in column_options(df, "categorical")
                   if good_default(df, c, "categorical", "") and c not in numeric]
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if dates and numeric:
        items.append({"kind": "chart", "func": "line_chrts", "columns": (dates[0], numeric[0]),
                      "title": f"{numeric[0]} over time", "width": "full"})
    for col in numeric[:2]:
        items.append({"kind": "chart", "func": "histo", "columns": (col,), "title": chart_title("Histogram", [col])})
    for col in categorical[:2]:
        items.append({"kind": "chart", "func": "barchrt", "columns": (col,), "title": chart_title("Bar Chart", [col])})
    if categorical and numeric:
        items.append({"kind": "chart", "func": "barplts_cat", "columns": (categorical[0], numeric[0]),
                      "title": f"Average {numeric[0]} by {categorical[0]}"})
    if len(numeric) >= 3:
        items.append({"kind": "chart", "func": "heatmaps_mul", "columns": (), "title": "Correlation Heatmap"})
    if df.isna().any().any():
        items.append({"kind": "chart", "func": "barplots_na", "columns": (), "title": "Missing Values per Column"})
    items.append({"kind": "columns", "title": "Column summary", "width": "full"})
    # an odd half-width card at the end would leave a gap: widen the last one
    halves = [i for i, item in enumerate(items) if item.get("width", "half") == "half"]
    if len(halves) % 2:
        items[halves[-1]]["width"] = "full"
    return items


def use_suggested(df):
    for item in suggested_items(df):
        if not on_dashboard(item):
            add_to_dashboard(item, toast=False)


# ── Editing the list ─────────────────────────────────────────────────────────
def move_item(index, step):
    items = dash_items()
    j = index + step
    if 0 <= j < len(items):
        items[index], items[j] = items[j], items[index]


def remove_item(index):
    dash_items().pop(index)


def toggle_width(index):
    item = dash_items()[index]
    item["width"] = "half" if item.get("width") == "full" else "full"


def sync_item(item_id, field_name):
    value = st.session_state.get(f"dashw_{field_name}_{item_id}", "")
    for item in dash_items():
        if item["id"] == item_id:
            item[field_name] = value


def clear_dashboard():
    st.session_state.dash_items = []


def item_editor(index, item, count):
    icon, label = DASH_KINDS[item["kind"]]
    with st.container(border=True):
        key = f"dashw_title_{item['id']}"
        if key not in st.session_state:
            st.session_state[key] = item.get("title", "")
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            st.text_input(label, key=key, on_change=sync_item, args=(item["id"], "title"), icon=icon,
                          label_visibility="collapsed", width="stretch",
                          placeholder="Title (optional)" if item["kind"] == "text" else label,
                          help=f"{label}: the card's title")
            full = item.get("width") == "full"
            st.button(":material/width_normal:" if full else ":material/width_full:", key=f"dash_w_{item['id']}",
                      type="tertiary", on_click=toggle_width, args=(index,),
                      help="Make it half width" if full else "Make it full width")
            st.button(":material/arrow_upward:", key=f"dash_up_{item['id']}", type="tertiary",
                      on_click=move_item, args=(index, -1), disabled=index == 0, help="Move up")
            st.button(":material/arrow_downward:", key=f"dash_down_{item['id']}", type="tertiary",
                      on_click=move_item, args=(index, 1), disabled=index == count - 1, help="Move down")
            st.button(":material/delete:", key=f"dash_rm_{item['id']}", type="tertiary",
                      on_click=remove_item, args=(index,), help="Remove")
        if item["kind"] == "text":
            text_key = f"dashw_text_{item['id']}"
            if text_key not in st.session_state:
                st.session_state[text_key] = item.get("text", "")
            st.text_area("Text", key=text_key, on_change=sync_item, args=(item["id"], "text"), height=90,
                         label_visibility="collapsed", placeholder="Notes, findings, a heading... (Markdown)")


def add_menu(df):
    with st.popover("Add", icon=":material/add:", width="stretch"):
        for kind in ("kpis", "insights", "columns", "sample"):
            icon, label = DASH_KINDS[kind]
            item = {"kind": kind, "title": label, "width": "full"}
            st.button(label, icon=icon, key=f"dash_add_{kind}", on_click=add_to_dashboard, args=(item,),
                      disabled=on_dashboard(item), width="stretch")
        st.button("Text or heading", icon=DASH_KINDS["text"][0], key="dash_add_text", width="stretch",
                  on_click=add_to_dashboard, args=({"kind": "text", "title": "", "text": "", "width": "full"},))
        st.button("Suggested charts", icon=":material/auto_awesome:", key="dash_add_suggested", width="stretch",
                  on_click=use_suggested, args=(df,))
        st.caption("Charts, statistics, outliers and model results: use **Add to dashboard** in their tabs.")


# ── Layout files ─────────────────────────────────────────────────────────────
def layout_json():
    import json

    items = [{k: v for k, v in item.items() if k != "id"} for item in dash_items()]
    return json.dumps({"automator_dashboard": LAYOUT_VERSION, "title": st.session_state.get("dash_title", ""),
                       "description": st.session_state.get("dash_description", ""), "items": items},
                      indent=2, default=list)


def valid_items(raw_items):
    """Dashboard items from a file, keeping only well-formed ones."""
    items = []
    for raw in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(raw, dict) or raw.get("kind") not in DASH_KINDS:
            continue
        item = {k: v for k, v in raw.items() if isinstance(k, str) and k != "id"}
        for name in ("columns", "params", "metrics", "chart_columns"):
            if isinstance(item.get(name), list):
                item[name] = tuple(tuple(v) if isinstance(v, list) else v for v in item[name])
        if item["kind"] == "chart" and item.get("func") not in CHART_FUNCS:
            continue
        if item["kind"] == "stat" and item.get("stat_type") not in STAT_TYPES:
            continue
        if item["kind"] == "outliers" and item.get("method") not in OUTLIER_METHODS:
            continue
        items.append(item)
    return items


def load_layout():
    import json

    upload = st.session_state.get("dash_layout_file")
    if upload is None:
        return
    try:
        layout = json.loads(upload.getvalue())
        if not isinstance(layout, dict) or "automator_dashboard" not in layout:
            raise ValueError("this isn't a dashboard layout saved by The Automator.")
        items = valid_items(layout.get("items", []))
    except (ValueError, UnicodeDecodeError) as e:
        st.session_state.dash_layout_error = f"Couldn't load the layout: {e}"
        return
    st.session_state.dash_items = []
    for item in items:
        add_to_dashboard(item, toast=False)
    st.session_state.dash_title = str(layout.get("title", ""))[:200]
    st.session_state.dash_description = str(layout.get("description", ""))[:5000]
    st.session_state.pop("dash_layout_error", None)
    st.toast(f"Layout loaded: {len(items)} items.", icon=":material/dashboard:")


CHART_FUNCS = {spec[0] for charts in VIZ_CHARTS.values() for spec in charts.values()}


# ── The tab ──────────────────────────────────────────────────────────────────
def dashboard_title():
    return (st.session_state.get("dash_title") or "").strip() or str(st.session_state.file_name)


def dashboard_meta(df):
    meta = [f"Data: {st.session_state.file_name}",
            f"{df.shape[0]:,} rows × {df.shape[1]:,} columns",
            f"{st.session_state.dataset.lower()} data"]
    note = filter_note()
    if note:
        meta.append(f"Filtered: {note}")
    return meta


def export_snapshot(df, token):
    """Everything an export needs. Downloads are built when clicked, outside
    this script run (no st.session_state there), so they get a copy."""
    return {
        "df": df, "token": token, "items": [dict(item) for item in dash_items()],
        "run": st.session_state.get(MODEL_RUN), "title": dashboard_title(),
        "description": st.session_state.get("dash_description", ""), "meta": dashboard_meta(df),
        "theme": (st.session_state.get("dash_theme") or "Light").lower(),
        "small": bool(st.session_state.get("dash_small")),
        "include_data": bool(st.session_state.get("dash_include_data")),
        "data_name": str(st.session_state.file_name),
    }


def export_cards(snap, theme):
    return [build_card(item, snap["df"], snap["token"], theme, snap["run"]) for item in snap["items"]]


def export_html(snap):
    from modules import dashboard

    return dashboard.to_html(
        snap["title"], export_cards(snap, snap["theme"]), theme=snap["theme"], description=snap["description"],
        meta=snap["meta"], plotly_js="cdn" if snap["small"] else "inline",
        data=snap["df"] if snap["include_data"] else None, data_name=snap["data_name"],
    ).encode("utf-8")


def export_excel(snap):
    from modules import dashboard

    return dashboard.to_excel(
        snap["title"], export_cards(snap, "light"), description=snap["description"], meta=snap["meta"],
        data=snap["df"] if snap["include_data"] else None,
    )


def dashboard_tab(df, token):
    from modules.dashboard import safe_filename

    items = dash_items()
    if st.session_state.pop("dash_pruned", 0):
        st.info("Some dashboard items were removed: their columns aren't in this data.", icon=":material/info:")
    if st.session_state.get("dash_layout_error"):
        st.error(st.session_state.pop("dash_layout_error"), icon=":material/error:")

    left, right = split("dashboard")
    with left:
        st.text_input("Title", key="dash_title", placeholder=str(st.session_state.file_name))
        st.text_area("Description", key="dash_description", height=80,
                     placeholder="Optional: what the dashboard shows, for the people you share it with. "
                     "Markdown works.")
        st.markdown(f"**Contents** ({len(items)})")
        for index, item in enumerate(items):
            item_editor(index, item, len(items))
        add_menu(df)
        with st.popover("Layout", icon=":material/save:", width="stretch"):
            st.caption("Save the dashboard's contents to reuse them, e.g. with next month's file. "
                       "Items whose columns aren't in the data are left out.")
            st.download_button("Save layout", layout_json(), file_name=f"{safe_filename(dashboard_title())}_layout.json",
                               mime="application/json", icon=":material/download:", key="dash_save_layout",
                               disabled=not items, width="stretch")
            st.file_uploader("Load a layout", type="json", key="dash_layout_file", on_change=load_layout)
        if items:
            st.button("Remove everything", icon=":material/delete_sweep:", type="tertiary", on_click=clear_dashboard)

    with right:
        if not items:
            dashboard_empty(df)
            return
        with st.container(border=True):
            c1, c2 = grid(2, 260, "dash_export", vertical_alignment="bottom")
            if "dash_theme" not in st.session_state:
                st.session_state.dash_theme = current_theme().title()
            c1.segmented_control("Theme", ["Light", "Dark"], key="dash_theme", required=True,
                                 help="Colours of the downloaded dashboard. Printing keeps them.")
            with c2.container(horizontal=True):
                name = safe_filename(dashboard_title())
                snap = export_snapshot(df, token)
                st.download_button("Download HTML", lambda: export_html(snap), file_name=f"{name}.html",
                                   mime="text/html", icon=":material/download:", type="primary", key="dash_dl_html",
                                   help="One file with interactive charts: open it in any browser, email it, or "
                                   "print it to PDF. No internet needed.")
                st.download_button("Excel", lambda: export_excel(snap), file_name=f"{name}.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   icon=":material/table:", key="dash_dl_xlsx",
                                   help="The tables (one sheet each), chart images and key figures.")
            o1, o2 = grid(2, 240, "dash_options")
            o1.toggle("Include the data", key="dash_include_data",
                      help="Adds the data as a CSV download inside the HTML file (up to 20 MB), "
                      "and as a sheet in the Excel workbook.")
            o2.toggle("Smaller file (charts need internet)", key="dash_small",
                      help="Loads the chart library from the web instead of putting it in the file "
                      "(about 4.5 MB smaller).")
        st.caption("Preview: drawn with the current data. Charts and tables update when the data changes.")
        show_dashboard_preview(df, token)


def dashboard_empty(df):
    with st.container(border=True):
        st.markdown("#### :material/dashboard: Build a dashboard to share")
        st.markdown(
            "Collect the charts, statistics, outliers and model results that matter, then download "
            "them as **one interactive HTML file** (open it in any browser, email it, or print it to "
            "PDF) or as an **Excel workbook**.\n\n"
            "- Start with a suggested dashboard, then edit it.\n"
            "- Or click **Add to dashboard** under any chart, table or result in the other tabs.\n"
            "- Save the layout to rebuild the same dashboard from next month's file in one click."
        )
        st.button("Start with a suggested dashboard", type="primary", icon=":material/auto_awesome:",
                  on_click=use_suggested, args=(df,), key="dash_suggest")


def show_dashboard_preview(df, token):
    theme = current_theme()
    run = st.session_state.get(MODEL_RUN)
    cards = [(item, build_card(item, df, token, theme, run)) for item in dash_items()]
    row = []
    for item, card in cards:
        if card.width == "full":
            if row:
                show_card_row(row)
                row = []
            show_card_row([(item, card)])
        else:
            row.append((item, card))
            if len(row) == 2:
                show_card_row(row)
                row = []
    if row:
        show_card_row(row)


def show_card_row(row):
    columns = grid(2, 340, f"dash_row_{row[0][0]['id']}") if row[0][1].width != "full" else [st.container()]
    for column, (item, card) in zip(columns, row):
        with column.container(border=True):
            if card.title:
                st.markdown(f"**{card.title}**")
            if card.skipped:
                st.warning(f"{card.skipped} Left out of the download.", icon=":material/warning:")
                continue
            for j, block in enumerate(card.blocks):
                show_block(block, f"dash_{item['id']}_{j}")


def show_block(block, key):
    if block.title:
        st.markdown(f"**{block.title}**")
    if block.kind == "kpis":
        for column, (label, value, hint) in zip(grid(len(block.content), 140, f"kpis_{key}"), block.content):
            column.metric(label, value, help=hint or None, border=True)
    elif block.kind == "table":
        st.dataframe(block.content, hide_index=not block.index, height=min(38 + 35 * len(block.content), 400))
    elif block.kind == "plotly":
        st.plotly_chart(block.content, key=key)
    elif block.kind == "image":
        st.image(block.content)
    elif block.kind == "text":
        if block.content.strip():
            st.markdown(block.content)
        else:
            st.caption("Empty text: write it in the list on the left.")
    elif block.kind == "note":
        st.caption(block.content)
    elif block.kind == "alert":
        level, text = block.content
        {"ok": st.success, "warn": st.warning, "bad": st.error}[level](text)
    if block.caption:
        st.caption(block.caption)


TABS = {
    ":material/table_view: Overview": overview_tab,
    ":material/lightbulb: Insights": insights_tab,
    ":material/functions: Statistics": statistics_tab,
    ":material/bar_chart: Visualize": visualize_tab,
    ":material/pivot_table_chart: Pivot": pivot_tab,
    ":material/scatter_plot: Outliers": outliers_tab,
    ":material/model_training: Model": model_tab,
    ":material/trending_up: Forecast": forecast_tab,
    ":material/dashboard: Dashboard": dashboard_tab,
}
# keys of the widgets whose choices are kept (download buttons excluded:
# buttons have no state)
WIDGET_PREFIXES = ("stat_", "viz_", "out_", "clean_", "mdl_", "filt_", "pvt_", "fc_")
# dashboard settings: kept across tab switches and when new data is loaded
DASH_SETTINGS = ("dash_title", "dash_description", "dash_theme", "dash_include_data", "dash_small")


def keep_widget_state():
    # Streamlit forgets a widget's value when the widget isn't drawn in a run,
    # which happens to every widget in a closed tab. Re-saving the values at
    # the start of each run keeps the user's choices when they switch tabs.
    # (This is why .streamlit/config.toml turns off the log message about
    # widgets that have both a default and a session-state value.)
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (key.startswith(WIDGET_PREFIXES) or key in DASH_SETTINGS):
            st.session_state[key] = st.session_state[key]


# imported in the background once the first page is shown (see LazyModule)
PREWARM_DELAY = 2  # seconds
PREWARM_MODULES = ("modules.DataViz", "modules.modeltrainer", "scipy.stats", "scipy.spatial", "modules.imputer")


@st.cache_resource(show_spinner=False)
def prewarm():
    """Import the slow libraries in a background thread, once per server, so
    the first chart, model or smart fill doesn't wait for them."""
    import importlib
    import threading

    def run():
        # wait until this page has been sent: imports hold Python's lock (GIL)
        # and would slow down drawing it
        time.sleep(PREWARM_DELAY)
        for name in PREWARM_MODULES:
            try:
                importlib.import_module(name)
            except Exception:  # the import is retried, and reported, when it's used
                pass

    threading.Thread(target=run, name="prewarm", daemon=True).start()
    return True


def main():
    st.set_page_config(
        page_title="The Automator",
        page_icon=":material/precision_manufacturing:",
        layout="wide",
    )
    keep_widget_state()
    inject_layout_css()
    if not sidebar():
        landing_page()
        prewarm()
        return

    df, token = current_data()
    st.title(st.session_state.file_name, anchor=False)
    note = filter_note()
    if note:
        total = len(base_data())
        st.caption(f"{df.shape[0]:,} of {total:,} rows × {df.shape[1]:,} columns · "
                   f"{st.session_state.dataset.lower()} data · :material/filter_alt: {note}")
    else:
        st.caption(f"{df.shape[0]:,} rows × {df.shape[1]:,} columns · {st.session_state.dataset.lower()} data")
    if df.shape[1] == 0:
        st.warning("This data has no columns left.", icon=":material/warning:")
        prewarm()
        return
    if df.empty and filter_note():
        st.warning("No rows match the filters. Change or clear them in the sidebar.", icon=":material/filter_alt_off:")
        st.button("Clear filters", icon=":material/filter_alt_off:", on_click=clear_filters, key="filters_clear_main")
        prewarm()
        return
    retrain_project_model(df, token)

    # Only the open tab's code runs (on_change="rerun"), so a click in one
    # tab doesn't recompute the other three.
    tabs = st.tabs(list(TABS), key="tab", on_change="rerun")
    for tab, render in zip(tabs, TABS.values()):
        if tab.open is not False:
            with tab:
                render(df, token)
    prewarm()


if __name__ == "__main__":
    main()
