# streamlit ui homepage
import io

import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from modules.EDA import clean, descriptive_stats
from modules.DataViz import vizualize


@st.cache_data(show_spinner="Reading CSV...")
def load_csv(file_bytes):
    # Cached on the file's contents, so reruns don't re-parse the upload
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner="Cleaning data...")
def clean_data(df):
    # NaNImputer trains a model per column, so only ever run it once per dataset
    return clean(df.copy())


# For each type in the Data Description tab: the descriptive_stats method that
# computes it, and which result columns each metric option shows.
STAT_TYPES = {
    "Central Tendency": {
        "func": "central_tendency",
        "metrics": {"Mean": ["Mean"], "Median": ["Median"], "Mode": ["Mode"]},
    },
    "Variability": {
        "func": "variability",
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
        "metrics": {
            "Min/Max": ["min", "max"],
            "Five-Number Summary": ["min", "25%", "50%", "75%", "max"],
        },
    },
    "Multivariate Relationships": {
        "func": "relationships_mvar",
        "metrics": {
            "Correlation Coefficient": ["Pearson", "Spearman", "Kendall"],
            "Covariance": ["Covariance"],
            "Crosstab": [],
        },
    },
    "Frequency Analysis": {
        "func": "freq_analysis",
        "metrics": {
            "Counts": ["Count"],
            "Proportions": ["Proportion (%)"],
            "Cumulative Frequency": ["Cumulative Count"],
        },
    },
    "Dataset Description": {
        "func": "dataset_desc",
        "metrics": {
            "Dimensions": [],
            "Datatypes": ["Datatype"],
            "Missing Values": ["Missing Values"],
            "Unique Values": ["Unique Values"],
            "Duplicate Values": ["Duplicate Values"],
        },
    },
}
# types whose results only cover numeric columns
NUMERIC_ONLY_TYPES = {"Variability", "Data Distribution", "Shape & Spread"}

# Charts in the Data Vizualization tab: category -> chart -> (vizualize method,
# column inputs). Each input is (label, kind), where kind is "numeric",
# "categorical", "any" or "numeric_multi" (several numeric columns).
# The method is called as method(df, *chosen_columns).
VIZ_CHARTS = {
    "Overview": {
        "Histogram": ("histo", [("Column", "numeric")]),
        "Box Plot": ("boxplt", [("Column", "numeric")]),
        "Bar Chart": ("barchrt", [("Column", "categorical")]),
        "Pie Chart": ("piechrt", [("Column", "categorical")]),
    },
    "Distribution": {
        "Density Plot": ("densityplots", [("Column", "numeric")]),
        "Violin Plot": ("violinplots", [("Column", "numeric")]),
    },
    "Missing Data": {
        "Missing Values per Column": ("barplots_na", []),
        "Missingness Matrix": ("missingness_matrix", []),
        "Missing Data Correlation": ("heatmaps_na", []),
    },
    "Relationships": {
        "Scatter Plot": ("scatterplt", [("X", "numeric"), ("Y", "numeric")]),
        "Bubble Chart": (
            "bubblechrts",
            [("X", "numeric"), ("Y", "numeric"), ("Bubble size", "numeric")],
        ),
        "Pair Plot": ("pairplots", [("Columns", "numeric_multi")]),
    },
    "Categorical": {
        "Count Plot": ("cnt_plts", [("Column", "categorical")]),
        "Mean by Category": (
            "barplts_cat",
            [("Category", "categorical"), ("Value", "numeric")],
        ),
        "Stacked Bar Chart": (
            "stacked_brplts",
            [("Category", "categorical"), ("Split by", "categorical")],
        ),
    },
    "Multivariate": {
        "Correlation Heatmap": ("heatmaps_mul", []),
        "Facet Grid": (
            "facetgrids",
            [("Facet by", "categorical"), ("X", "numeric"), ("Y", "numeric")],
        ),
        "3D Scatter": ("plots_3d", [("X", "numeric"), ("Y", "numeric"), ("Z", "numeric")]),
    },
    "Time Series": {
        "Line Chart": ("line_chrts", [("Time / X", "any"), ("Value", "numeric")]),
        "Area Chart": ("area_chrts", [("Time / X", "any"), ("Value", "numeric")]),
        "Heatmap": (
            "heatmps_ts",
            [("Rows", "any"), ("Columns", "any"), ("Value", "numeric")],
        ),
        "Lag Plot": ("lag_plots", [("Column", "numeric")]),
    },
    "Outliers": {
        "Box Plot": ("outlier_boxplots", [("Column", "numeric")]),
        "Scatter with ±2σ Thresholds": ("outlier_scatterplots", [("Column", "numeric")]),
        "Z-Score Histogram": ("outlier_zscore_viz", [("Column", "numeric")]),
        "IQR Bounds": ("outlier_iqrplots", [("Column", "numeric")]),
    },
}
# numeric columns with at most this many distinct values also count as categorical
MAX_CATEGORICAL_NUMERIC_VALUES = 20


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


class AutomatorApp:
    def __init__(self):
        # Title of the app with logo (in future)
        st.title("The Automator")

        # CSV file input
        csv_file = st.file_uploader(label="Upload the CSV file: ", type="csv")

        if csv_file is None:
            # Forget the previous dataset when the file is removed
            for key in ("file_id", "uncleaned_df", "cleaned_df"):
                st.session_state.pop(key, None)
            st.warning("Please upload a CSV file to proceed.")
            return

        # Streamlit reruns this script on every interaction, so the data lives
        # in session_state; it is reset only when a different file is uploaded.
        file_id = getattr(csv_file, "file_id", None) or (csv_file.name, csv_file.size)
        if st.session_state.get("file_id") != file_id:
            st.session_state.file_id = file_id
            st.session_state.uncleaned_df = load_csv(csv_file.getvalue())
            st.session_state.cleaned_df = None

        self.uncleaned_df = st.session_state.uncleaned_df

        with st.expander("View Data"):
            st.dataframe(self.uncleaned_df)

        # button for cleaning the data
        if st.button("Clean"):
            st.session_state.cleaned_df = clean_data(self.uncleaned_df)

        self.cleaned_df = st.session_state.cleaned_df
        if self.cleaned_df is not None:
            with st.expander("View Cleaned Data"):
                st.dataframe(self.cleaned_df)

        # Multiple Tabs for Data Analysis
        tab1, tab2 = st.tabs(["Data Description", "Data Vizualization"])

        with tab1:
            self.data_description(self.cleaned_df, self.uncleaned_df)

        with tab2:
            self.data_visualization(self.cleaned_df, self.uncleaned_df)

    def data_description(self, cleaned_df, unclean_df):

        # adding modules for different stat metrics
        st.subheader("Data Description")
        # creating an instance for the desc module
        d_stats = descriptive_stats()

        # Selection panels
        with st.container(key="desc_stat_selection_panel", border=True):
            col1, col2 = st.columns(2)
            ds_type_opt = col1.selectbox("Type", list(STAT_TYPES))
            metrics = STAT_TYPES[ds_type_opt]["metrics"]
            ds_metric = col1.selectbox("Metric", ["All", *metrics])

            dataset_choice = col2.segmented_control(
                "Dataset", options=("Cleaned", "Uncleaned")
            )
            source = {"Cleaned": cleaned_df, "Uncleaned": unclean_df}.get(dataset_choice)

            ds_cols_options = []
            if source is not None:
                if ds_type_opt in NUMERIC_ONLY_TYPES:
                    ds_cols_options = source.select_dtypes(include="number").columns.tolist()
                else:
                    ds_cols_options = source.columns.tolist()
                ds_cols_options.insert(0, "All")
            ds_cols = col2.selectbox("Columns", ds_cols_options)

            ds_submit = st.button("Submit")

        if dataset_choice == "Cleaned" and cleaned_df is None:
            st.info("Press 'Clean' above to generate the cleaned dataset.")

        if ds_submit:
            if dataset_choice is None:
                st.warning("Choose a dataset (Cleaned or Uncleaned) first.")
                return
            if dataset_choice == "Cleaned" and cleaned_df is None:
                st.warning("The data hasn't been cleaned yet. Press 'Clean' first.")
                return

            df = source
            column = ds_cols or "All"
            # None = show every metric
            metric_cols = None if ds_metric == "All" else metrics[ds_metric]

            st.caption(f"{ds_type_opt} · {ds_metric} · {dataset_choice} data · {column}")
            stat_func = getattr(d_stats, STAT_TYPES[ds_type_opt]["func"])

            if ds_type_opt == "Multivariate Relationships":
                self.show_relationships(stat_func(df), ds_metric, metric_cols, column)
            elif ds_type_opt == "Frequency Analysis":
                self.show_frequencies(stat_func(df), metric_cols, column)
            elif ds_type_opt == "Dataset Description":
                if ds_metric in ("All", "Dimensions"):
                    st.dataframe(d_stats.dimensions(df), hide_index=True)
                if ds_metric != "Dimensions":
                    self.show_table(stat_func(df), metric_cols, column)
            else:
                self.show_table(stat_func(df), metric_cols, column)

    @staticmethod
    def pick_metrics(table, metric_cols, keep=()):
        # Keep the requested metric columns (plus any identifying columns)
        if metric_cols is None:
            return table
        return table[[*keep, *(c for c in metric_cols if c in table.columns)]]

    def show_table(self, table, metric_cols, column):
        # tables with one row per dataset column
        if column != "All":
            if column not in table.index:
                st.info(f"No results for '{column}' (it may not be numeric).")
                return
            table = table.loc[[column]]
        table = self.pick_metrics(table, metric_cols)
        if table.empty:
            st.info("No results for this selection.")
            return
        st.dataframe(table)

    def show_frequencies(self, table, metric_cols, column):
        # one row per (column, value)
        if column != "All":
            table = table[table["Column"] == column]
        table = self.pick_metrics(table, metric_cols, keep=("Column", "Value"))
        if table.empty:
            st.info("No values to count for this selection.")
            return
        st.dataframe(table, hide_index=True)

    def show_relationships(self, result, ds_metric, metric_cols, column):
        pairs, crosstabs = result["pairs"], result["crosstabs"]
        if column != "All":
            pairs = pairs[(pairs["Column 1"] == column) | (pairs["Column 2"] == column)]
            crosstabs = {k: v for k, v in crosstabs.items() if column in k}

        if ds_metric != "Crosstab":
            if pairs.empty:
                st.info("Correlation and covariance need at least two numeric columns.")
            else:
                st.dataframe(
                    self.pick_metrics(pairs, metric_cols, keep=("Column 1", "Column 2")),
                    hide_index=True,
                )

        if ds_metric in ("All", "Crosstab"):
            if not crosstabs:
                limit = descriptive_stats.CROSSTAB_MAX_CATEGORIES
                if column != "All":
                    st.info(
                        f"No crosstabs for '{column}': crosstabs only use categorical "
                        f"columns with 2-{limit} categories."
                    )
                else:
                    st.info(
                        "Crosstabs need at least two categorical columns with "
                        f"2-{limit} categories each."
                    )
            for (col_a, col_b), table in crosstabs.items():
                st.caption(f"Crosstab: {col_a} × {col_b}")
                st.dataframe(table)


    def data_visualization(self, cleaned_df, unclean_df):
        st.subheader("Data Vizualization")

        with st.container(key="viz_selection_panel", border=True):
            col1, col2 = st.columns(2)
            category = col1.selectbox("Category", list(VIZ_CHARTS), key="viz_category")
            chart = col1.selectbox("Chart", list(VIZ_CHARTS[category]), key="viz_chart")
            func_name, inputs = VIZ_CHARTS[category][chart]

            dataset_choice = col2.segmented_control(
                "Dataset", options=("Cleaned", "Uncleaned"), default="Uncleaned", key="viz_dataset"
            )
            source = {"Cleaned": cleaned_df, "Uncleaned": unclean_df}.get(dataset_choice)

            chosen = []
            if source is not None:
                for i, (label, kind) in enumerate(inputs):
                    options = column_options(source, kind)
                    key = f"viz_{func_name}_{label}"
                    if kind == "numeric_multi":
                        chosen.append(
                            col2.multiselect(label, options, default=options[:4], key=key)
                        )
                    else:
                        # different default column for each input (X, Y, Z...)
                        index = i if i < len(options) else 0
                        chosen.append(
                            col2.selectbox(label, options, index=index if options else None, key=key)
                        )
            plot = st.button("Plot", key="viz_plot")

        if dataset_choice == "Cleaned" and cleaned_df is None:
            st.info("Press 'Clean' above to generate the cleaned dataset.")
            return
        if source is None:
            st.info("Choose a dataset to plot.")
            return
        if any(c is None for c in chosen):
            st.info(f"This dataset has no suitable columns for a {chart}.")
            return

        # The chart is kept in session_state so it stays on screen across reruns,
        # and is shown only while the selection it was made for is unchanged.
        selection = (
            st.session_state.get("file_id"),
            dataset_choice,
            func_name,
            tuple(tuple(c) if isinstance(c, list) else c for c in chosen),
        )
        if plot:
            st.session_state.viz_result = self.make_chart(source, func_name, chosen, selection)

        result = st.session_state.get("viz_result")
        if result is None or result["selection"] != selection:
            return
        if result["error"]:
            st.error(f"Couldn't draw this chart: {result['error']}")
        elif result["kind"] == "plotly":
            st.plotly_chart(result["chart"])
        else:
            st.image(result["chart"])

    @staticmethod
    def make_chart(df, func_name, chosen, selection):
        result = {"selection": selection, "kind": None, "chart": None, "error": None}
        try:
            with st.spinner("Drawing chart..."):
                fig = getattr(vizualize(), func_name)(df, *chosen)
        except Exception as e:  # show the problem instead of crashing the app
            result["error"] = str(e) or type(e).__name__
            return result

        if hasattr(fig, "savefig"):
            # matplotlib: render once to PNG and free the figure
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            result.update(kind="image", chart=buf.getvalue())
        else:
            result.update(kind="plotly", chart=fig)
        return result


if __name__ == "__main__":
    AutomatorApp()
