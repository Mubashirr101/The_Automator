# Types of data viz
#
# Every chart method takes the DataFrame plus the names of the columns to plot
# and returns a figure (a matplotlib Figure, or a plotly Figure for the
# interactive charts) instead of calling plt.show(), so the caller decides how
# to display it (e.g. st.pyplot / st.plotly_chart in Streamlit).
#
# Charts are drawn on their own Figure objects rather than pyplot's global
# "current figure", so concurrent users of the app don't draw on each other's
# charts. Large or high-cardinality data is trimmed (top categories, sampled
# rows) so charts stay readable and fast.
import contextlib
import threading
import warnings

import matplotlib

matplotlib.use("Agg")  # no GUI windows: figures are only rendered to images

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns
import missingno as msno
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from cycler import cycler

# Chart colours for the app's light and dark themes (match .streamlit/config.toml).
# Data colours have at least 3:1 contrast with their background (WCAG 2.1
# non-text contrast), so points, lines and bars stay visible in both themes.
THEMES = {
    "light": {
        "primary": "#4F46E5",
        "muted": "#818CF8",  # secondary data (fills, "normal" points)
        "accent": "#EA580C",  # highlights (outliers, thresholds)
        "green": "#059669",
        "palette": ["#4F46E5", "#EA580C", "#059669", "#CA8A04", "#DB2777", "#0891B2"],
        "background": "#FFFFFF",
        "text": "#1F2937",
        "subtle": "#4B5563",  # tick labels
        "grid": "#E5E7EB",
        "missingno": (0.25, 0.25, 0.25),
        "heat": "#4F46E5",  # top of the confusion-matrix scale (white text stays readable)
    },
    "dark": {
        "primary": "#818CF8",
        "muted": "#6366F1",
        "accent": "#FB923C",
        "green": "#34D399",
        "palette": ["#818CF8", "#FB923C", "#34D399", "#FACC15", "#F472B6", "#22D3EE"],
        "background": "#0E1117",
        "text": "#E5E7EB",
        "subtle": "#9CA3AF",
        "grid": "#2A2F3D",
        "missingno": (0.65, 0.70, 0.98),
        "heat": "#4F46E5",
    },
}


def _theme_rc(colors):
    """matplotlib settings for one theme, on top of seaborn's whitegrid look."""
    rc = dict(sns.axes_style("whitegrid"))
    line = colors["text"]
    rc.update(
        {
            "figure.facecolor": colors["background"],
            "axes.facecolor": colors["background"],
            "savefig.facecolor": colors["background"],
            "axes.edgecolor": colors["grid"],
            "grid.color": colors["grid"],
            "text.color": colors["text"],
            "axes.labelcolor": colors["text"],
            "axes.titlecolor": colors["text"],
            "xtick.color": colors["subtle"],
            "ytick.color": colors["subtle"],
            "xtick.labelcolor": colors["subtle"],
            "ytick.labelcolor": colors["subtle"],
            "legend.facecolor": colors["background"],
            "legend.edgecolor": colors["grid"],
            "legend.labelcolor": colors["text"],
            "patch.edgecolor": colors["background"],
            "axes.prop_cycle": cycler(color=colors["palette"]),
            "boxplot.boxprops.color": line,
            "boxplot.whiskerprops.color": line,
            "boxplot.capprops.color": line,
            "boxplot.flierprops.markeredgecolor": line,
            "boxplot.medianprops.color": colors["accent"],
        }
    )
    return rc


_THEME_RC = {name: _theme_rc(colors) for name, colors in THEMES.items()}
# matplotlib's settings are global, so charts are drawn one at a time (the
# server runs each user's session in its own thread)
_RENDER_LOCK = threading.RLock()
sns.set_theme(style="whitegrid", palette=THEMES["light"]["palette"])


def _short(value, limit=24):
    """A cell value for a chart label."""
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    elif isinstance(value, float):
        text = f"{value:.4g}"
    elif isinstance(value, pd.Timestamp):
        text = value.strftime("%Y-%m-%d") if value == value.normalize() else str(value)
    else:
        text = str(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


class vizualize:
    # categories shown in bar/pie/count charts; the rest are grouped as "Other"
    TOP_CATEGORIES = 20
    PIE_CATEGORIES = 10
    # rows sampled for plots that get slow or unreadable with many points
    MAX_POINTS = 5000
    PAIRPLOT_POINTS = 2000
    # limit for the number of distinct values on each heatmap axis
    MAX_HEATMAP_SIZE = 100
    # text x-axis values allowed in line/area charts (each one becomes a tick)
    MAX_TEXT_AXIS_VALUES = 100
    # correlation heatmap: at most this many columns, with values written in up to MAX_CORR_ANNOTATED
    MAX_CORR_COLUMNS = 30
    MAX_CORR_ANNOTATED = 15

    def __init__(self, theme="light"):
        self.theme = theme if theme in THEMES else "light"
        self.c = THEMES[self.theme]

    @contextlib.contextmanager
    def themed(self):
        """Draw (and save) matplotlib charts inside this block to use the theme."""
        with _RENDER_LOCK, matplotlib.rc_context(_THEME_RC[self.theme]):
            yield

    # helpers #
    @staticmethod
    def _figure(width=8, height=6):
        fig = Figure(figsize=(width, height))
        return fig, fig.subplots()

    @staticmethod
    def _numeric(df, col):
        values = df[col].dropna()
        if values.empty:
            raise ValueError(f"'{col}' has no values to plot")
        return values

    def _top_counts(self, series, top_n):
        # value counts of the top_n categories, the rest summed up as "Other"
        counts = series.value_counts()
        if len(counts) > top_n:
            other = counts.iloc[top_n:].sum()
            counts = counts.iloc[:top_n]
            counts.index = counts.index.astype(str)
            counts["Other"] = other
        return counts

    def _sample(self, df, n):
        return df.sample(n, random_state=0) if len(df) > n else df

    @staticmethod
    def _as_time_axis(series):
        # Text columns that hold dates are converted so they plot in time order
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            return series
        with warnings.catch_warnings():
            # pandas warns when it can't infer one date format for the column
            warnings.simplefilter("ignore", UserWarning)
            # try a sample first: parsing a whole column of non-dates is slow
            sample = series.dropna().head(200)
            if pd.to_datetime(sample, errors="coerce").notna().mean() < 0.9:
                return series
            parsed = pd.to_datetime(series, errors="coerce")
        return parsed if parsed.notna().mean() >= 0.9 else series

    # Overview #
    def histo(self, df, col):
        # histograms
        fig, ax = self._figure()
        ax.hist(self._numeric(df, col), bins="auto", alpha=0.85, color=self.c["primary"], edgecolor=self.c["background"])
        ax.set_xlabel(col)
        ax.set_ylabel("frequency")
        ax.set_title(f"Histogram of {col}")
        return fig

    def boxplt(self, df, col):
        # box plot
        fig, ax = self._figure()
        ax.boxplot(self._numeric(df, col))
        ax.set_xticks([1], [col])
        ax.set_ylabel("values")
        ax.set_title(f"Boxplot of {col}")
        return fig

    def barchrt(self, df, col):
        # bar charts
        fig, ax = self._figure(10, 6)
        self._top_counts(df[col], self.TOP_CATEGORIES).plot(kind="bar", ax=ax)
        ax.set_xlabel(col)
        ax.set_ylabel("frequency")
        ax.set_title(f"Bar chart of {col}")
        fig.tight_layout()
        return fig

    def piechrt(self, df, col):
        # Pie charts
        fig, ax = self._figure(8, 8)
        self._top_counts(df[col], self.PIE_CATEGORIES).plot(
            kind="pie", ax=ax, autopct="%1.1f%%"
        )
        ax.set_ylabel("")
        ax.set_title(f"Pie chart of {col}")
        return fig

    # Data Distribution #
    def densityplots(self, df, col):
        # density plots
        values = self._numeric(df, col)
        if values.nunique() < 2:
            raise ValueError(f"'{col}' has a single value, so it has no density curve")
        fig, ax = self._figure()
        values.plot.density(ax=ax, color=self.c["primary"])
        ax.set_xlabel(col)
        ax.set_ylabel("density")
        ax.set_title(f"Density plot of {col}")
        return fig

    def violinplots(self, df, col):
        # violin plots
        fig, ax = self._figure()
        ax.violinplot(self._numeric(df, col))
        ax.set_xticks([1], [col])
        ax.set_ylabel("values")
        ax.set_title(f"Violin plot of {col}")
        return fig

    def ridgeplots(self, df, col):
        # ridge plots
        # for categorical data features
        raise NotImplementedError("Ridge plots are not implemented yet")

    # missing data vizualizations #
    def heatmaps_na(self, df):
        # heatmap of how missing values in different columns go together
        # (only columns that have some, but not only, missing values)
        missing = df.isna()
        partly_missing = missing.columns[missing.any() & ~missing.all()]
        if len(partly_missing) < 2:
            raise ValueError("Needs at least two columns with missing values")
        fig, ax = self._figure(10, 8)
        sns.heatmap(
            missing[partly_missing].corr(), annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax
        )
        ax.set_title("Correlation of missing data between columns")
        fig.tight_layout()
        return fig

    def missingness_matrix(self, df):
        # missingness matrix
        fig, ax = self._figure(12, 6)
        msno.matrix(df, ax=ax, sparkline=False, fontsize=9, color=self.c["missingno"])
        ax.set_title("Missingness Matrix")
        fig.tight_layout()
        return fig

    def barplots_na(self, df):
        # barplots for na counts
        fig, ax = self._figure(10, 6)
        df.isna().sum().plot(kind="bar", color=self.c["primary"], edgecolor=self.c["background"], ax=ax)
        ax.set_title("Missing Values per column")
        ax.set_xlabel("columns")
        ax.set_ylabel("missing values count")
        fig.tight_layout()
        return fig

    # vizualization for relationships #
    def scatterplt(self, df, col1, col2):
        # scatter plots
        data = self._sample(df[[col1, col2]].dropna(), self.MAX_POINTS)
        fig, ax = self._figure()
        ax.scatter(data[col1], data[col2], alpha=0.6)
        ax.set_xlabel(col1)
        ax.set_ylabel(col2)
        ax.set_title(f"Scatter plot of {col1} vs {col2}")
        return fig

    def bubblechrts(self, df, col1, col2, col3):
        # bubble charts (interactive, plotly); bubble size can't be negative
        data = self._sample(df[[col1, col2, col3]].dropna(), self.MAX_POINTS)
        if (data[col3] < 0).any():
            raise ValueError(f"Bubble size column '{col3}' has negative values")
        return px.scatter(
            data, x=col1, y=col2, size=col3, title=f"{col1} vs {col2}, sized by {col3}"
        )

    def pairplots(self, df, cols):
        # pair plots of the chosen numeric columns (sampled)
        if len(cols) < 2:
            raise ValueError("Choose at least two columns for a pair plot")
        data = self._sample(df[list(cols)].dropna(), self.PAIRPLOT_POINTS)
        grid = sns.pairplot(data)
        grid.figure.suptitle("Pair plot", y=1.02)
        return grid.figure

    # categorical data relationship vizualization #
    def barplts_cat(self, df, col1, col2):
        # Bar Plot: mean of a numeric column per category (top categories only)
        top = df[col1].value_counts().index[: self.TOP_CATEGORIES]
        data = df[df[col1].isin(top)]
        fig, ax = self._figure(10, 6)
        sns.barplot(
            data=data, x=col1, y=col2, order=top, errorbar=None, hue=col1,
            palette="viridis", legend=False, ax=ax,
        )
        ax.set_xlabel(col1)
        ax.set_ylabel(f"mean {col2}")
        ax.set_title(f"Bar plot of {col2} by {col1}")
        ax.tick_params(axis="x", labelrotation=45)
        fig.tight_layout()
        return fig

    def cnt_plts(self, df, col):
        # Count Plot: Frequency distribution of categorical variables
        fig, ax = self._figure(10, 6)
        order = df[col].value_counts().index[: self.TOP_CATEGORIES]
        sns.countplot(data=df, x=col, order=order, ax=ax)
        ax.set_xlabel(col)
        ax.set_ylabel("count")
        ax.set_title(f"Count plot of {col}")
        ax.tick_params(axis="x", labelrotation=45)
        fig.tight_layout()
        return fig

    def stacked_brplts(self, df, col1, col2):
        # Stacked Bar Chart: how the categories of col2 split up each category of col1
        top1 = df[col1].value_counts().index[: self.TOP_CATEGORIES]
        top2 = df[col2].value_counts().index[: self.TOP_CATEGORIES]
        data = df[df[col1].isin(top1) & df[col2].isin(top2)]
        stacked_data = data.groupby([col1, col2]).size().unstack(fill_value=0)
        fig, ax = self._figure(10, 7)
        stacked_data.plot(kind="bar", stacked=True, colormap="tab20", ax=ax)
        ax.set_title(f"{col1} split by {col2}", fontsize=16)
        ax.set_xlabel(col1, fontsize=12)
        ax.set_ylabel("count", fontsize=12)
        ax.legend(title=col2)
        fig.tight_layout()
        return fig

    # multivariate distribution vizualization #
    def heatmaps_mul(self, df):
        # correlation heatmap of the numeric columns
        corr = df.corr(numeric_only=True)
        if corr.shape[0] < 2:
            raise ValueError("Needs at least two numeric columns")
        title = "Correlation Heatmap"
        if corr.shape[0] > self.MAX_CORR_COLUMNS:
            # too many to read (and slow to draw): the columns with the strongest relationships
            strength = corr.abs().where(~np.eye(len(corr), dtype=bool)).max().fillna(0)
            keep = strength.sort_values(ascending=False).index[: self.MAX_CORR_COLUMNS]
            keep = [c for c in corr.index if c in set(keep)]
            corr = corr.loc[keep, keep]
            title += f" (the {self.MAX_CORR_COLUMNS} most correlated columns)"
        fig, ax = self._figure(10, 8)
        annotate = corr.shape[0] <= self.MAX_CORR_ANNOTATED
        sns.heatmap(corr, annot=annotate, fmt=".2f", cmap="YlGnBu", ax=ax, vmin=-1, vmax=1)
        ax.set_title(title)
        fig.tight_layout()
        return fig

    def facetgrids(self, df, facet_col, x_col, y_col):
        # facet grids: one scatter plot of x vs y per category of facet_col
        top = df[facet_col].value_counts().index[:6]
        data = self._sample(df[df[facet_col].isin(top)], self.MAX_POINTS)
        grids = sns.FacetGrid(data, col=facet_col, col_order=top, col_wrap=3, height=3.5)
        grids.map(plt.scatter, x_col, y_col, edgecolor=self.c["background"], alpha=0.7)
        grids.figure.suptitle(f"{x_col} vs {y_col} by {facet_col}", y=1.02)
        return grids.figure

    def plots_3d(self, df, col1, col2, col3):
        # 3d scatter (interactive, plotly)
        data = self._sample(df[[col1, col2, col3]].dropna(), self.MAX_POINTS)
        return px.scatter_3d(
            data, x=col1, y=col2, z=col3, title=f"3d Plot : {col1} vs. {col2} vs {col3}"
        )

    # time series vizualization #
    def _time_series(self, df, col1, col2):
        # sorted by time; when several rows share a time value, their mean is
        # plotted (returns the data and the y-axis label)
        data = df[[col1, col2]].dropna().copy()
        data[col1] = self._as_time_axis(data[col1])
        x = data[col1]
        if not (pd.api.types.is_numeric_dtype(x) or pd.api.types.is_datetime64_any_dtype(x)):
            if x.nunique() > self.MAX_TEXT_AXIS_VALUES:
                raise ValueError(
                    f"'{col1}' isn't a date or numeric column and has {x.nunique():,} different "
                    "values: choose a date, time or numeric column for the x axis"
                )
        if data[col1].duplicated().any():
            data = data.groupby(col1, as_index=False)[col2].mean()
            return data, f"mean {col2}"
        return data.sort_values(col1), col2

    def line_chrts(self, df, col1, col2):
        # line charts
        data, y_label = self._time_series(df, col1, col2)
        fig, ax = self._figure(10, 6)
        ax.plot(data[col1], data[col2], marker="o", markersize=3, linestyle="-", color=self.c["primary"])
        ax.set_title(f"{y_label} vs {col1}", fontsize=16)
        ax.set_xlabel(col1, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.grid()
        if pd.api.types.is_datetime64_any_dtype(data[col1]):
            fig.autofmt_xdate()
        return fig

    def area_chrts(self, df, col1, col2):
        # area charts
        data, y_label = self._time_series(df, col1, col2)
        fig, ax = self._figure(10, 6)
        ax.fill_between(data[col1], data[col2], color=self.c["muted"], alpha=0.4)
        ax.plot(data[col1], data[col2], color=self.c["primary"])
        ax.set_title(f"{y_label} vs {col1}", fontsize=16)
        ax.set_xlabel(col1, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.grid()
        if pd.api.types.is_datetime64_any_dtype(data[col1]):
            fig.autofmt_xdate()
        return fig

    def heatmps_ts(self, df, col1, col2, col3):
        # heatmap of the mean of col3 for each (col1, col2) combination,
        # e.g. year x month
        # checked before pivoting: a pivot of two high-cardinality columns
        # (e.g. ids x names) would need rows x rows cells of memory
        n_rows, n_cols = df[col1].nunique(), df[col2].nunique()
        if max(n_rows, n_cols) > self.MAX_HEATMAP_SIZE:
            raise ValueError(
                f"Too many distinct values for a heatmap (limit {self.MAX_HEATMAP_SIZE} "
                f"per axis): '{col1}' has {n_rows}, '{col2}' has {n_cols}"
            )
        cols_pivot = df.pivot_table(index=col1, columns=col2, values=col3, aggfunc="mean")
        fig, ax = self._figure(12, 8)
        sns.heatmap(cols_pivot, cmap="YlGnBu", annot=False, ax=ax)
        ax.set_xlabel(col2, fontsize=12)
        ax.set_ylabel(col1, fontsize=12)
        ax.set_title(f"Mean {col3} HeatMap ({col1} vs {col2})", fontsize=16)
        fig.tight_layout()
        return fig

    def lag_plots(self, df, col1):
        # lag plots
        fig, ax = self._figure(6, 6)
        pd.plotting.lag_plot(self._numeric(df, col1), lag=1, ax=ax)
        ax.set_title(f"Lag Plot: {col1}", fontsize=16)
        ax.set_xlabel(f"{col1} (t)", fontsize=12)
        ax.set_ylabel(f"{col1} (t+1)", fontsize=12)
        ax.grid()
        return fig

    # outlier vizualization #
    def outlier_boxplots(self, df, col1):
        # boxplots
        fig, ax = self._figure()
        sns.boxplot(x=self._numeric(df, col1), color=self.c["muted"], ax=ax)
        ax.set_title(f"Boxplot of {col1}", fontsize=16)
        ax.set_xlabel(col1, fontsize=12)
        return fig

    def outlier_scatterplots(self, df, col1):
        # scatter plot with mean +/- 2 standard deviation thresholds
        values = self._numeric(df, col1)
        fig, ax = self._figure()
        ax.scatter(values.index, values, color=self.c["primary"], alpha=0.7, s=10)
        ax.axhline(values.mean() + 2 * values.std(), color=self.c["accent"], linestyle="--", label="Upper Threshold")
        ax.axhline(values.mean() - 2 * values.std(), color=self.c["accent"], linestyle="--", label="Lower Threshold")
        ax.set_title("Scatter Plot with Threshold", fontsize=16)
        ax.set_xlabel("Index", fontsize=12)
        ax.set_ylabel(col1, fontsize=12)
        ax.legend()
        return fig

    def outlier_zscore_viz(self, df, col1):
        col = df[col1]
        std = col.std()
        if pd.isna(std) or std == 0:
            raise ValueError(f"Can't compute z-scores: {col1} has no variation")
        z_scores = ((col - col.mean()) / std).dropna()
        fig, ax = self._figure()
        ax.hist(z_scores, bins=30, color=self.c["muted"], edgecolor=self.c["background"])
        ax.axvline(2, color=self.c["accent"], linestyle="--", label="Outlier Threshold")
        ax.axvline(-2, color=self.c["accent"], linestyle="--")
        ax.set_title(f"Z-Score Histogram of {col1}", fontsize=16)
        ax.set_xlabel("Z-Score", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.legend()
        return fig

    def outlier_iqrplots(self, df, col1):
        # IQR vizualization
        values = self._numeric(df, col1)
        Q1 = values.quantile(0.25)
        Q3 = values.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        fig, ax = self._figure()
        ax.scatter(values.index, values, color=self.c["primary"], alpha=0.7, s=10)
        ax.axhline(upper_bound, color=self.c["accent"], linestyle="--", label="Upper Bound")
        ax.axhline(lower_bound, color=self.c["green"], linestyle="--", label="Lower Bound")
        ax.set_title("IQR Method for Outlier Detection", fontsize=16)
        ax.set_xlabel("Index", fontsize=12)
        ax.set_ylabel(col1, fontsize=12)
        ax.legend()
        return fig

    def outlier_overview(self, df, is_outlier, x_col=None, y_col=None):
        """Interactive scatter with outliers highlighted.

        y_col against x_col, or against the row number when x_col is None.
        Normal rows are sampled on large data; outliers are kept (up to
        MAX_POINTS) so they all stay visible.
        """
        x_label = str(x_col) if x_col is not None else "Row number"
        # fixed internal column names, so any column name in the data
        # (even "Status", or x == y) can't collide
        data = pd.DataFrame(
            {
                "_x": df[x_col].to_numpy() if x_col is not None else np.arange(len(df)),
                "_y": df[y_col].to_numpy(),
                "_status": np.where(is_outlier.to_numpy(), "Outlier", "Normal"),
            }
        ).replace([np.inf, -np.inf], np.nan).dropna()
        outliers = self._sample(data[data["_status"] == "Outlier"], self.MAX_POINTS)
        normal = self._sample(data[data["_status"] == "Normal"], self.MAX_POINTS)
        fig = px.scatter(
            pd.concat([normal, outliers]),
            x="_x",
            y="_y",
            color="_status",
            color_discrete_map={"Normal": self.c["muted"], "Outlier": self.c["accent"]},
            category_orders={"_status": ["Normal", "Outlier"]},
            labels={"_x": x_label, "_y": str(y_col), "_status": "Status"},
            title=f"{y_col} vs {x_label}",
        )
        fig.update_traces(marker={"size": 6, "opacity": 0.8})
        return fig

    # ── Model evaluation charts (interactive) ──────────────────────────────
    MAX_MATRIX_CLASSES = 20

    def confusion_matrix(self, actual, predicted):
        """Rows: actual class, columns: predicted class. Cells show the count
        and the share of the actual class (so rare classes are readable)."""
        actual = pd.Series(actual, dtype=object).astype(str).to_numpy()
        predicted = pd.Series(predicted, dtype=object).astype(str).to_numpy()
        top = pd.Series(actual).value_counts().index[: self.MAX_MATRIX_CLASSES].tolist()
        table = pd.crosstab(pd.Series(actual, name="Actual"), pd.Series(predicted, name="Predicted"))
        table = table.reindex(index=top, columns=top, fill_value=0)
        share = table.div(table.sum(axis=1).replace(0, 1), axis=0)
        text = [[f"{n:,}<br>{p:.0%}" for n, p in zip(r_n, r_p)] for r_n, r_p in zip(table.values, share.values)]
        fig = px.imshow(
            share,
            color_continuous_scale=[[0, self.c["background"]], [1, self.c["heat"]]],
            zmin=0,
            zmax=1,
            labels={"x": "Predicted", "y": "Actual", "color": "Share of actual"},
            title="Confusion matrix" + (f" (top {len(top)} classes)" if len(top) < len(set(actual)) else ""),
            aspect="auto",
        )
        fig.update_traces(text=text, texttemplate="%{text}", hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{text}<extra></extra>")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(side="bottom", type="category")
        fig.update_yaxes(type="category")
        return fig

    def roc_curve(self, actual_is_positive, scores, positive_label):
        from sklearn.metrics import roc_auc_score, roc_curve

        fpr, tpr, _ = roc_curve(actual_is_positive, scores)
        auc = roc_auc_score(actual_is_positive, scores)
        fig = px.area(
            x=fpr,
            y=tpr,
            labels={"x": "False positive rate", "y": "True positive rate"},
            title=f"ROC curve for {positive_label} (AUC {auc:.3f})",
            color_discrete_sequence=[self.c["primary"]],
        )
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": self.c["subtle"]})
        fig.update_yaxes(range=[0, 1.02])
        fig.update_xaxes(range=[0, 1])
        return fig

    def predicted_vs_actual(self, actual, predicted):
        data = self._sample(pd.DataFrame({"Actual": actual, "Predicted": predicted}).dropna(), self.MAX_POINTS)
        fig = px.scatter(
            data, x="Actual", y="Predicted", title="Predicted vs actual",
            color_discrete_sequence=[self.c["primary"]], opacity=0.6,
        )
        low = float(min(data["Actual"].min(), data["Predicted"].min()))
        high = float(max(data["Actual"].max(), data["Predicted"].max()))
        fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line={"dash": "dash", "color": self.c["accent"]})
        fig.update_traces(marker={"size": 6})
        return fig

    def residuals(self, actual, predicted):
        errors = pd.Series(np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float), name="Error")
        # a few huge errors would squash the rest into one bar: show the middle 99%
        low, high = errors.quantile([0.005, 0.995])
        if high > low:
            errors = errors[errors.between(low, high)]
        fig = px.histogram(
            errors, x="Error", nbins=50, title="Prediction errors (predicted − actual, middle 99%)",
            color_discrete_sequence=[self.c["primary"]],
        )
        fig.add_vline(x=0, line_dash="dash", line_color=self.c["accent"])
        fig.update_layout(showlegend=False, yaxis_title="Rows", bargap=0.05)
        return fig

    def feature_importance(self, importance, top=15):
        data = importance.head(top).iloc[::-1]
        fig = px.bar(
            data, x="Importance", y="Column", orientation="h", error_x="Spread",
            title="Which columns matter most",
            color_discrete_sequence=[self.c["primary"]],
        )
        fig.update_layout(yaxis_title=None, xaxis_title="Drop in score when the column is shuffled",
                          height=max(300, 28 * len(data) + 120))
        return fig

    def prediction_effects(self, table, as_percent=False, top=12):
        """Horizontal bars of how much each column moved one prediction
        (modeltrainer.explain): up in the primary colour, down in the accent."""
        data = table.head(top).iloc[::-1]
        labels = [f"{col} = {_short(value)}" for col, value in zip(data["Column"], data["Value"])]
        effects = data["Effect"].to_numpy(dtype=float)
        shown = [f"{v:+.1%}" if as_percent else f"{v:+,.3g}" for v in effects]
        fig = px.bar(
            x=effects, y=labels, orientation="h", text=shown,
            color=np.where(effects >= 0, "Raises it", "Lowers it"),
            color_discrete_map={"Raises it": self.c["primary"], "Lowers it": self.c["accent"]},
            labels={"x": "Change in the prediction", "y": "", "color": ""},
        )
        fig.update_traces(textposition="outside", cliponaxis=False, textfont_size=12)
        fig.update_layout(height=max(280, 30 * len(data) + 140), margin={"t": 30, "r": 40, "b": 90},
                          legend={"orientation": "h", "xref": "container", "yref": "container", "x": 0.02, "y": 0.01,
                                  "yanchor": "bottom"},
                          uniformtext_mode=False)
        # room for the labels outside the bars on both sides
        low, high = min(effects.min(), 0.0), max(effects.max(), 0.0)
        pad = (high - low or 1.0) * 0.22
        fig.update_xaxes(range=[low - (pad if low < 0 else pad / 10), high + (pad if high > 0 else pad / 10)])
        if as_percent:
            fig.update_xaxes(tickformat="+.0%")
        fig.update_yaxes(type="category")
        return fig

    PIVOT_BARS = 40  # bars (groups) drawn in a pivot bar chart; heatmaps take up to MAX_HEATMAP_SIZE rows

    def pivot_chart(self, table, rows, values, chart="Bar", by_time=False, percent=False):
        """A chart of a pivot table (modules.pivot, without its Total row):
        rows are the grouping columns, values the summary columns."""
        data = table.copy()
        if len(rows) > 1:  # one axis label per group, e.g. "First · male"
            label = " · ".join(map(str, rows))
            data[label] = data[rows].astype(str).agg(" · ".join, axis=1)
        else:
            label = rows[0]
            data[label] = data[label].astype(str)
        value_title = "Share (%)" if percent else ("Value" if len(values) > 1 else str(values[0]))
        long = data.melt(id_vars=[label], value_vars=values, var_name="\0series", value_name="\0value")
        names = {"\0value": value_title, "\0series": ""}
        palette = self.c["palette"]
        if chart == "Heatmap":
            shown = data.head(self.MAX_HEATMAP_SIZE)
            z = shown[values].to_numpy(dtype=float)
            fig = px.imshow(z, x=[str(v) for v in values], y=shown[label].tolist(), aspect="auto",
                            color_continuous_scale=[[0, self.c["background"]], [1, self.c["heat"]]],
                            labels={"color": value_title}, text_auto=".3~s")
            fig.update_layout(height=max(320, 26 * len(shown) + 120), margin={"t": 30})
            fig.update_yaxes(type="category", autorange="reversed")
            fig.update_xaxes(type="category", side="top")
            return fig
        if chart == "Line" or (chart == "Auto" and by_time):
            fig = px.line(long, x=label, y="\0value", color="\0series" if len(values) > 1 else None,
                          markers=len(data) <= 60, color_discrete_sequence=palette, labels=names)
        else:
            if not by_time:
                keep = data[label].head(self.PIVOT_BARS)
                long = long[long[label].isin(set(keep))]
            fig = px.bar(long, x=label, y="\0value", color="\0series" if len(values) > 1 else None,
                         barmode="group", color_discrete_sequence=palette, labels=names)
        fig.update_xaxes(type="category", title=None if len(rows) > 1 else str(rows[0]))
        if percent:
            fig.update_yaxes(ticksuffix="%")
        fig.update_layout(height=440, margin={"t": 70}, legend={"title": None, "orientation": "h", "yanchor": "bottom",
                                                               "y": 1.02, "x": 0})
        return fig

    def forecast_chart(self, history, forecast, value_name, test=None, show_last=None):
        """History (a Series by date), the forecast (Date, Forecast, Low, High)
        with its 80% range, and optionally the held-back test predictions."""
        if show_last and len(history) > show_last:
            history = history.iloc[-show_last:]
        fig = go.Figure()
        dates = list(forecast["Date"])
        fig.add_trace(go.Scatter(
            x=dates + dates[::-1], y=list(forecast["High"]) + list(forecast["Low"])[::-1],
            fill="toself", fillcolor=_rgba(self.c["accent"], 0.18), line={"width": 0},
            hoverinfo="skip", name="80% range",
        ))
        fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines", name="Actual",
                                 line={"color": self.c["primary"], "width": 2}))
        if test is not None and len(test):
            fig.add_trace(go.Scatter(x=test["Date"], y=test["Predicted"], mode="lines", name="Check on past data",
                                     line={"color": self.c["subtle"], "width": 1.5, "dash": "dot"}))
        # join the forecast to the last actual value so the line is continuous
        fig.add_trace(go.Scatter(x=[history.index[-1]] + dates, y=[history.iloc[-1]] + list(forecast["Forecast"]),
                                 mode="lines+markers" if len(dates) <= 40 else "lines", name="Forecast",
                                 line={"color": self.c["accent"], "width": 2.5, "dash": "dash"},
                                 marker={"size": 5}))
        fig.update_layout(height=440, margin={"t": 70}, hovermode="x unified", yaxis_title=str(value_name),
                          legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0})
        return fig

    def class_probabilities(self, probabilities):
        """Horizontal bars of a prediction's probability per class (a Series)."""
        data = probabilities.sort_values(ascending=False).head(10).iloc[::-1]
        fig = px.bar(
            x=data.values, y=[str(i) for i in data.index], orientation="h",
            labels={"x": "Probability", "y": "Class"},
            color_discrete_sequence=[self.c["primary"]], text=[f"{v:.0%}" for v in data.values],
        )
        fig.update_layout(xaxis_range=[0, 1.05], height=max(200, 32 * len(data) + 80), margin={"t": 20})
        fig.update_yaxes(type="category")
        return fig

    # geographic data vizualization #
    def choropleth_mps(
        self, df, map_geometrics, data_label, geometrics_label, plottedfeature
    ):
        # choropleth maps (needs a GeoDataFrame of map shapes: geopandas, which
        # is not installed yet, so this isn't offered in the app)
        geo_df = map_geometrics.merge(
            df, left_on=geometrics_label, right_on=data_label, how="left"
        )
        fig, ax = self._figure(10, 6)
        geo_df.plot(column=plottedfeature, cmap="OrRd", legend=True, ax=ax)
        ax.set_title(f"Choropleth Map: {plottedfeature} by {data_label}", fontsize=16)
        return fig

    # Not implemented yet #
    def bubble_mps(self, *args):
        # bubble maps
        raise NotImplementedError

    def heatmaps_mps(self, *args):
        # heatmaps on maps
        raise NotImplementedError

    # advanced data viz
    def prll_coord_plts(self, *args):
        # parallel coordinate plots
        raise NotImplementedError

    def rad_chrts(self, *args):
        # radial charts (spider/radar charts)
        raise NotImplementedError

    def word_cnts(self, *args):
        # word counts
        raise NotImplementedError

    def sankey_diagrams(self, *args):
        # sankey diagrams
        raise NotImplementedError

    # Machine Learning data viz
    def feat_imp_plts(self, *args):
        # feature imp plots
        raise NotImplementedError

    def resid_plts(self, *args):
        # residual plots
        raise NotImplementedError

    def roc_curves(self, *args):
        # ROC curve
        raise NotImplementedError

    def conf_mat(self, *args):
        # Conf Matrix
        raise NotImplementedError
