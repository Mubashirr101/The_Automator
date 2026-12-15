from itertools import combinations

from verstack import NaNImputer
import pandas as pd


class descriptive_stats:
    # |excess kurtosis| below this counts as normal-tailed (mesokurtic)
    KURTOSIS_TOLERANCE = 0.5
    # crosstabs are only built for categorical columns with at most this many categories
    CROSSTAB_MAX_CATEGORIES = 20

    def __init__(self):
        pass

    def central_tendency(self, df):
        # Measures of Central Tendency (per column): MEAN,MEDIAN,MODE
        ct_stats = {"mean": {}, "median": {}, "mode": {}}
        # 10% -> high cardinality threshold for mode
        mode_threshold = 0.1 * len(df)
        for col in df.columns:
            # mean and median
            if pd.api.types.is_numeric_dtype(df[col]):
                ct_stats["mean"][col] = df[col].mean()
                ct_stats["median"][col] = df[col].median()
            else:
                ct_stats["mean"][col] = "Non-Numeric"
                ct_stats["median"][col] = "Non-Numeric"

            # mode
            if df[col].nunique() > mode_threshold:
                ct_stats["mode"][col] = "No Mode - High Cardinality"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                ct_stats["mode"][
                    col
                ] = f"Earliest: {df[col].min()}, Latest: {df[col].max()}"
            elif df[col].nunique() == len(df[col]):
                ct_stats["mode"][col] = "No Mode - Unique Values"
            else:
                ct_stats["mode"][col] = df[col].mode().tolist()
        return ct_stats

    def variability(self, df):
        # Measures of Variablility (Dispersion): Range,Variance,SD,IQR,MAD,CV
        # Range
        var_stats = {
            "Range": {},
            "Variance": {},
            "Standard Deviation": {},
            "Inter Quartile Range": {},
            "Mean Absolute Deviation": {},
            "Coefficient of Variance": {},
        }
        for i in df.select_dtypes(include="number").columns:
            var_stats["Range"][i] = df[i].max() - df[i].min()  # range
            var_stats["Variance"][i] = df[i].var()  # variance
            var_stats["Standard Deviation"][i] = df[i].std()  # SD
            var_stats["Inter Quartile Range"][i] = df[i].quantile(0.75) - df[
                i
            ].quantile(
                0.25
            )  # IQR
            var_stats["Mean Absolute Deviation"][i] = abs(
                df[i] - df[i].mean()
            ).mean()  # MAD
            var_stats["Coefficient of Variance"][i] = df[i].std() / df[i].mean()  # CV

        return var_stats

    def distribution(self, df):
        # Measures of Distribution :
        # Skewness & Kurtosis
        distr_metric = {
            "Skewness": {},
            "Kurtosis": {},
            "Positive/Negative Skewness": {},
            "Heavy/Light Tail": {},
            "Quantiles": {},
            "Deciles": {},
        }
        for i in df.select_dtypes(include="number").columns:
            if df[i].nunique() <= 1:
                # pandas reports 0 for a constant column, but the shape is undefined
                distr_metric["Skewness"][i] = float("nan")
                distr_metric["Kurtosis"][i] = float("nan")
            else:
                distr_metric["Skewness"][i] = df[i].skew()
                distr_metric["Kurtosis"][i] = df[i].kurtosis()
            distr_metric["Quantiles"][i] = df[i].quantile([0.25, 0.5, 0.75]).tolist()
            distr_metric["Deciles"][i] = (
                df[i]
                .quantile([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
                .tolist()
            )

        # check for positively/negatively/zero skewed
        for i, skew in distr_metric["Skewness"].items():
            if pd.isna(skew):
                # constant column or too few values
                distr_metric["Positive/Negative Skewness"][i] = "Undefined"
            elif skew > 0:
                distr_metric["Positive/Negative Skewness"][i] = "Positive"
            elif skew < 0:
                distr_metric["Positive/Negative Skewness"][i] = "Negative"
            else:
                distr_metric["Positive/Negative Skewness"][i] = "Zero"

        # Heavy/Light tails classification
        # pandas' kurtosis() is *excess* kurtosis (Fisher): a normal distribution
        # scores 0, not 3. Values within the tolerance count as normal-tailed.
        tol = self.KURTOSIS_TOLERANCE
        for i, kurt in distr_metric["Kurtosis"].items():
            if pd.isna(kurt):
                distr_metric["Heavy/Light Tail"][i] = "Undefined"
            elif kurt > tol:
                distr_metric["Heavy/Light Tail"][i] = "Heavy Tailed (Leptokurtic)"
            elif kurt < -tol:
                distr_metric["Heavy/Light Tail"][i] = "Light Tailed (Platykurtic)"
            else:
                distr_metric["Heavy/Light Tail"][i] = "Normal Tailed (Mesokurtic)"

        return distr_metric

    def shapeNspread(self, df):
        # Measures of shape & spread: Min/Max,5-numsum(min,q1,median,q3,max)
        shapenspread = df.describe()
        return shapenspread

    def relationships_mvar(self, df):
        # Measures of Relationship : Corr Coeff, CoV,CrossTab
        # Correlation Coefficient (Pearson,Spearman,Kendall) & Covariance for numeric
        # columns; Cross Tabulation for low-cardinality categorical columns only.
        relationships = {"Correlation_coeff": {}, "Covariance": {}, "Crosstab": {}}

        # Compute each matrix once instead of once per column pair
        num = df.select_dtypes(include="number")
        if num.shape[1] >= 2:
            pearson = num.corr(method="pearson")
            spearman = num.corr(method="spearman")
            kendall = num.corr(method="kendall")
            cov = num.cov()
            # each unordered pair once: (a, b) but not also (b, a)
            for col1, col2 in combinations(num.columns, 2):
                relationships["Correlation_coeff"][(col1, col2)] = {
                    "Pearson": pearson.loc[col1, col2],
                    "Spearman": spearman.loc[col1, col2],
                    "Kendall": kendall.loc[col1, col2],
                }
                relationships["Covariance"][(col1, col2)] = cov.loc[col1, col2]

        # Crosstabs of continuous columns are as big as rows x rows, so only
        # categorical columns with a small number of categories are used
        cat_cols = [
            col
            for col in df.select_dtypes(exclude="number").columns
            if 1 < df[col].nunique() <= self.CROSSTAB_MAX_CATEGORIES
        ]
        for col1, col2 in combinations(cat_cols, 2):
            relationships["Crosstab"][(col1, col2)] = pd.crosstab(df[col1], df[col2])

        return relationships

    def freq_analysis(self, df):
        # Frequency Analysis: Counts,Proportions/percentages,CF
        freq_stats = {"Counts": {}, "proportions": {}, "cumulative_freq": {}}

        # Counts: Frequency of each category/value data | hehe meoww! :3
        # Proportions/percentages : The relative freq of categorical data
        for col in df.select_dtypes(exclude="number").columns:
            freq_stats["Counts"][col] = df[col].value_counts().to_dict()
            freq_stats["proportions"][col] = (
                df[col].value_counts(normalize=True) * 100
            ).to_dict()

        # Cumulative Frequency
        for col in df.select_dtypes(include="number").columns:
            sorted_data = df[col].value_counts().sort_index()
            freq_stats["cumulative_freq"][col] = sorted_data.cumsum().to_dict()

        return freq_stats

    def dataset_desc(self, df):
        ds_desc = {
            "dimensions": {},
            "datatypes": {},
            "missing_values": {},
            "unique_values": {},
            "duplicate_values": {},
        }
        # Dimensions

        ds_desc["dimensions"]["Rows"] = df.shape[0]
        ds_desc["dimensions"]["Cols"] = df.shape[1]

        # Datatypes, Missing Values,Unique Values & Duplicate Values
        for col in df.columns:
            ds_desc["datatypes"][col] = df[col].dtype
            ds_desc["missing_values"][col] = df[col].isna().sum()
            ds_desc["unique_values"][col] = df[col].nunique()
            ds_desc["duplicate_values"][col] = df[col].duplicated().sum()

        return ds_desc


def summarize(df, output_format="html"):
    if output_format == "html":
        return df.describe().to_html(classes="table table-striped")
    elif output_format == "text":
        return df.describe()


def clean(df, strategy="NaNImputer"):
    imputer = NaNImputer()
    df_imputed = imputer.impute(df)
    print(f"Message from EDA.clean: Data is cleaned using '{strategy}'.")
    return df_imputed
